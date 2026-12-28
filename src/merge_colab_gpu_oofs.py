"""Merge authentic Colab Pro GPU OOFs with local Track B into the Master 4-Track Stack
and refresh dashboard/public/data/diagnostics.json with full GPU+CPU telemetry.
"""

from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import softmax
from sklearn.metrics import balanced_accuracy_score, log_loss

from src.config import (
    ARTIFACTS_DIR,
    DATA_DIR,
    N_FOLDS,
    NUM_CLASSES,
    OFFICIAL_MODELS,
)
from src.postprocess import (
    apply_damped_sinkhorn,
    evaluate_nested_postprocessing,
    fit_temperature,
    probs_to_logits,
)
from src.stylometry import StylometryExtractor
from src.train_track_b import compute_detailed_metrics, export_workbench_payload


def merge_and_export() -> dict:
    train = pd.read_csv(DATA_DIR / "train.csv").merge(
        pd.read_parquet(ARTIFACTS_DIR / "folds.parquet")[["id", "target", "fold"]],
        on="id",
        how="inner",
    )
    y = train["target"].to_numpy()
    folds = train["fold"].to_numpy()
    texts = train["text"].astype(str).tolist()
    word_counts = train["text"].str.split().str.len().to_numpy()

    # Load Track B submodel OOFs
    tb_sub = np.load(ARTIFACTS_DIR / "track_b_submodel_oofs.npz")
    tb_stack = pd.read_parquet(ARTIFACTS_DIR / "track_b_oof.parquet").set_index("id").loc[
        train["id"]
    ][[f"prob_{m}" for m in OFFICIAL_MODELS]].to_numpy()

    # Load authentic Colab GPU OOFs
    gpu_dir = ARTIFACTS_DIR / "colab_gpu"
    gpu_tracks = {
        "M2_TrackD_MultiObserver_LogProbs": np.load(gpu_dir / "oof_track_d_logprobs.npy").astype(np.float64),
        "M2_TrackC_BGE_Large_LEACE": np.load(gpu_dir / "oof_track_c_bge_large_en_v1_5.npy").astype(np.float64),
        "M2_TrackA_ModernBERT_Large": np.load(gpu_dir / "oof_track_a_ModernBERT_large.npy").astype(np.float64),
        "M2_TrackC_Qwen2.5_3B_LEACE": np.load(gpu_dir / "oof_track_c_Qwen2_5_3B_Instruct.npy").astype(np.float64),
    }

    # Stack all 4 orthogonal tracks via Nested-OOF Temperature-Calibrated Logit-Simplex Ensemble
    stack_inputs = {
        "TrackB_Stylometry_MultiView": tb_stack,
        **gpu_tracks,
    }
    keys = list(stack_inputs.keys())
    master_oof = np.zeros((len(train), NUM_CLASSES), dtype=np.float64)
    fold_weights = []

    for f in range(N_FOLDS):
        tr, va = (folds != f), (folds == f)
        cal_tr, cal_va = [], []
        for k in keys:
            z = probs_to_logits(stack_inputs[k])
            t = fit_temperature(z[tr], y[tr])
            cal_tr.append(z[tr] / t)
            cal_va.append(z[va] / t)

        def obj(raw_w: np.ndarray) -> float:
            w = softmax(raw_w)
            p = softmax(sum(wi * z for wi, z in zip(w, cal_tr)), axis=1)
            return float(log_loss(y[tr], np.clip(p, 1e-7, 1 - 1e-7), labels=np.arange(NUM_CLASSES)))

        w = softmax(minimize(obj, np.zeros(len(keys)), method="BFGS").x)
        fold_weights.append(w)
        master_oof[va] = softmax(sum(wi * z for wi, z in zip(w, cal_va)), axis=1)

    mean_weights = {k: round(float(v), 3) for k, v in zip(keys, np.mean(fold_weights, axis=0))}
    postproc = evaluate_nested_postprocessing(master_oof, y, folds, l2_reg=0.025)

    # Full progression table (CPU Track B -> GPU Tracks C/D/A -> Master 4-Track Stack)
    progression = [
        ("M1a_Stylometry_GBDT", tb_sub["M1a_Stylometry_GBDT"].astype(np.float64)),
        ("M1b_Skeleton_TFIDF_LogReg", tb_sub["M1b_Skeleton_TFIDF_LogReg"].astype(np.float64)),
        ("M1c_MultiView_TFIDF_LogReg", tb_sub["M1c_MultiView_TFIDF_LogReg"].astype(np.float64)),
        ("M1_TrackB_CPU_Stack", tb_stack),
        ("M2_TrackD_MultiObserver_LogProbs", gpu_tracks["M2_TrackD_MultiObserver_LogProbs"]),
        ("M2_TrackC_BGE_Large_LEACE", gpu_tracks["M2_TrackC_BGE_Large_LEACE"]),
        ("M2_TrackA_ModernBERT_Large", gpu_tracks["M2_TrackA_ModernBERT_Large"]),
        ("M2_TrackC_Qwen2.5_3B_LEACE", gpu_tracks["M2_TrackC_Qwen2.5_3B_LEACE"]),
        ("M2_Master_4Track_GPU_CPU_Stack", master_oof),
    ]

    ablation_records = [
        compute_detailed_metrics(y, probs, word_counts, name)
        for name, probs in progression
    ]

    # Re-extract stylometry for radar profiles and refresh Workbench payload
    sty = StylometryExtractor().fit(texts)
    X_sty = sty.transform(texts)
    wb_path = export_workbench_payload(
        train=train,
        X_sty=X_sty,
        sty_names=sty.get_feature_names_out(),
        ablation_records=ablation_records,
        best_probs=master_oof,
        postproc_report=postproc,
        model_oofs=stack_inputs,
    )

    # Save master OOF & metrics
    out_df = pd.DataFrame(master_oof, columns=[f"prob_{m}" for m in OFFICIAL_MODELS])
    out_df.insert(0, "fold", folds)
    out_df.insert(0, "model", train["model"].values)
    out_df.insert(0, "prompt_id", train["prompt_id"].values)
    out_df.insert(0, "id", train["id"].values)
    out_df.to_parquet(ARTIFACTS_DIR / "master_4track_phase2_oof.parquet", index=False)

    summary = {
        "learned_simplex_weights": mean_weights,
        "master_bacc": round(float(balanced_accuracy_score(y, master_oof.argmax(1))), 5),
        "master_logloss": round(float(log_loss(y, np.clip(master_oof, 1e-7, 1 - 1e-7), labels=np.arange(NUM_CLASSES))), 5),
        "postprocessing": postproc,
        "ablation": [
            {k: v for k, v in r.items() if k != "confusion_matrix_family_order"}
            for r in ablation_records
        ],
        "workbench_path": str(wb_path),
    }
    (ARTIFACTS_DIR / "master_4track_phase2_metrics.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    return summary


if __name__ == "__main__":
    res = merge_and_export()
    print(json.dumps({
        "master_bacc": res["master_bacc"],
        "master_logloss": res["master_logloss"],
        "learned_simplex_weights": res["learned_simplex_weights"],
        "sinkhorn_uniform_oof": res["postprocessing"]["sinkhorn_uniform_oof"],
        "sinkhorn_skewed_stress": res["postprocessing"]["sinkhorn_skewed_stress"],
        "workbench_path": res["workbench_path"],
    }, indent=2))
