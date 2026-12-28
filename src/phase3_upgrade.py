"""Phase 3 Grandmaster Red-Team Upgrade Pipeline (100% Authentic Leak-Free 5-Fold OOF).

Implements 4 synergistic upgrades strictly inside locked StratifiedGroupKFold(prompt_id):
  1. Regularized L2-Norm + PCA-1024 Closed-Form LEACE probes on Qwen2.5-3B (8192d) & BGE (4096d)
  2. Joint Cross-Modal Feature-Level Fusion (4-View TF-IDF + Qwen3B LEACE + BGE LEACE + 228 Stylometry)
  3. Hierarchical Super-Group Sibling Specialists (Google 4, OpenAI 5, Anthropic+ZAI 7)
  4. Nested-OOF Temperature-Calibrated Logit-Simplex Master Stacker + Prior-Robust Damped Sinkhorn
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize, minimize_scalar
from scipy.sparse import csr_matrix, hstack
from scipy.special import softmax
from sklearn.calibration import CalibratedClassifierCV
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, log_loss
from sklearn.preprocessing import RobustScaler, StandardScaler, normalize
from sklearn.svm import LinearSVC

from src.config import (
    ARTIFACTS_DIR,
    DASHBOARD_DATA_DIR,
    DATA_DIR,
    FAMILY_ORDERED_MODELS,
    IDX_TO_MODEL,
    MODEL_FAMILIES,
    MODEL_TO_FAMILY,
    MODEL_TO_IDX,
    N_FOLDS,
    NUM_CLASSES,
    OFFICIAL_MODELS,
    SEED,
)
from src.leace import LEACEPromptEraser
from src.postprocess import (
    apply_damped_sinkhorn,
    evaluate_nested_postprocessing,
    fit_temperature,
    probs_to_logits,
)
from src.stylometry import StylometryExtractor, to_function_word_skeleton
from src.train_track_b import (
    build_multiview_tfidf,
    compute_detailed_metrics,
    export_workbench_payload,
)
from src.validate_submission import validate_submission

# Target super-groups diagnosed from Phase 2 Confusion Matrix bottlenecks
SIBLING_SUPERGROUPS: dict[str, list[str]] = {
    "Google_4": [
        "gemini-3.1-pro-preview",
        "gemini-3.6-flash",
        "gemini-3.7-flash",
        "gemini-3.8-flash",
    ],
    "OpenAI_5": [
        "gpt-5.5",
        "gpt-5.6-luna",
        "gpt-5.6-sol",
        "gpt-5.6-terra",
        "gpt-6-astra",
    ],
    "Anthropic_ZAI_7": [
        "claude-fable-5",
        "claude-opus-4-6",
        "claude-opus-4-8",
        "claude-opus-5",
        "claude-sonnet-5",
        "glm-5.3",
        "glm-5.3-flash",
    ],
}


def run_phase3_upgrade() -> dict:
    t0 = time.perf_counter()
    train = pd.read_csv(DATA_DIR / "train.csv").merge(
        pd.read_parquet(ARTIFACTS_DIR / "folds.parquet")[["id", "target", "fold"]],
        on="id",
        how="inner",
    )
    test = pd.read_csv(DATA_DIR / "test.csv")

    y = train["target"].to_numpy()
    folds = train["fold"].to_numpy()
    prompts = train["prompt_id"].to_numpy()
    texts = train["text"].astype(str).tolist()
    test_texts = test["text"].astype(str).tolist()
    word_counts = train["text"].str.split().str.len().to_numpy()

    gpu_dir = ARTIFACTS_DIR / "colab_gpu"
    Xq = normalize(np.load(gpu_dir / "emb_Qwen2_5_3B_Instruct.npy").astype(np.float32))
    Xb = normalize(np.load(gpu_dir / "emb_bge_large_en_v1_5.npy").astype(np.float32))

    # Load existing authentic Phase 2 OOFs
    tb_sub = np.load(ARTIFACTS_DIR / "track_b_submodel_oofs.npz")
    tb_stack = (
        pd.read_parquet(ARTIFACTS_DIR / "track_b_oof.parquet")
        .set_index("id")
        .loc[train["id"]][[f"prob_{m}" for m in OFFICIAL_MODELS]]
        .to_numpy()
    )
    phase2_master = (
        pd.read_parquet(ARTIFACTS_DIR / "master_4track_phase2_oof.parquet")
        .set_index("id")
        .loc[train["id"]][[f"prob_{m}" for m in OFFICIAL_MODELS]]
        .to_numpy()
    )
    oof_modernbert = np.load(gpu_dir / "oof_track_a_ModernBERT_large.npy").astype(np.float64)
    oof_qwen_p2 = np.load(gpu_dir / "oof_track_c_Qwen2_5_3B_Instruct.npy").astype(np.float64)
    oof_bge_p2 = np.load(gpu_dir / "oof_track_c_bge_large_en_v1_5.npy").astype(np.float64)
    oof_logprob = np.load(gpu_dir / "oof_track_d_logprobs.npy").astype(np.float64)

    # Extract 228 stylometry + topic-blind function-word skeletons
    sty = StylometryExtractor().fit(texts)
    X_sty = sty.transform(texts)
    sty_names = sty.get_feature_names_out()
    skel_texts = [to_function_word_skeleton(t) for t in texts]
    skel_test = [to_function_word_skeleton(t) for t in test_texts]

    print(f"[Phase 3] Loaded authentic data & GPU embeddings Qwen={Xq.shape}, BGE={Xb.shape}")

    # Phase 3 OOF containers
    oof_qwen_leace_lr = np.zeros((len(train), NUM_CLASSES), dtype=np.float64)
    oof_qwen_leace_svc = np.zeros((len(train), NUM_CLASSES), dtype=np.float64)
    oof_bge_leace_lr = np.zeros((len(train), NUM_CLASSES), dtype=np.float64)
    oof_joint_lr = np.zeros((len(train), NUM_CLASSES), dtype=np.float64)
    oof_joint_svc = np.zeros((len(train), NUM_CLASSES), dtype=np.float64)

    # Hierarchical super-group specialist conditional probability matrices
    spec_oofs: dict[str, np.ndarray] = {
        g: np.zeros((len(train), len(models)), dtype=np.float64)
        for g, models in SIBLING_SUPERGROUPS.items()
    }

    for f in range(N_FOLDS):
        f0 = time.perf_counter()
        tr_i = np.where(folds != f)[0]
        va_i = np.where(folds == f)[0]
        y_tr, y_va = y[tr_i], y[va_i]
        p_tr = prompts[tr_i]

        # --- Upgrade 1: Regularized PCA-1024 + Closed-Form LEACE on Qwen2.5-3B ---
        pca_q = PCA(n_components=1024, random_state=SEED + f)
        Zq_tr = pca_q.fit_transform(Xq[tr_i])
        Zq_va = pca_q.transform(Xq[va_i])
        le_q = LEACEPromptEraser(reg=1e-3, strength=1.0).fit(Zq_tr, p_tr)
        Zq_tr_e = normalize(le_q.transform(Zq_tr))
        Zq_va_e = normalize(le_q.transform(Zq_va))

        lr_q = LogisticRegression(C=2.5, max_iter=500, tol=1e-4, random_state=SEED + f).fit(
            Zq_tr_e, y_tr
        )
        oof_qwen_leace_lr[va_i] = lr_q.predict_proba(Zq_va_e)

        svc_q = CalibratedClassifierCV(
            LinearSVC(C=0.45, random_state=SEED + f, max_iter=2000),
            method="sigmoid",
            cv=3,
        ).fit(Zq_tr_e, y_tr)
        oof_qwen_leace_svc[va_i] = svc_q.predict_proba(Zq_va_e)

        # --- Upgrade 1b: Properly Regularized PCA-768 + LEACE on BGE-Large ---
        pca_b = PCA(n_components=768, random_state=SEED + f)
        Zb_tr = pca_b.fit_transform(Xb[tr_i])
        Zb_va = pca_b.transform(Xb[va_i])
        le_b = LEACEPromptEraser(reg=1e-3, strength=1.0).fit(Zb_tr, p_tr)
        Zb_tr_e = normalize(le_b.transform(Zb_tr))
        Zb_va_e = normalize(le_b.transform(Zb_va))

        lr_b = LogisticRegression(C=2.0, max_iter=500, tol=1e-4, random_state=SEED + f).fit(
            Zb_tr_e, y_tr
        )
        oof_bge_leace_lr[va_i] = lr_b.predict_proba(Zb_va_e)

        # --- Upgrade 2: Joint Cross-Modal Feature-Level Fusion (TF-IDF + Qwen-LEACE + BGE-LEACE + Stylometry) ---
        X_tr_sp, X_va_sp, _, _ = build_multiview_tfidf(
            [texts[i] for i in tr_i],
            [texts[i] for i in va_i],
            test_texts,
            [skel_texts[i] for i in tr_i],
            [skel_texts[i] for i in va_i],
            skel_test,
        )
        rs = RobustScaler(with_centering=False)
        S_tr = np.clip(rs.fit_transform(X_sty[tr_i]), -6.0, 6.0) * 0.08
        S_va = np.clip(rs.transform(X_sty[va_i]), -6.0, 6.0) * 0.08

        # Balance block norms: TF-IDF (4 views -> norm ~2.0), Qwen-LEACE (scale 1.6), BGE-LEACE (scale 0.7), Sty
        J_tr = hstack([
            X_tr_sp,
            csr_matrix(Zq_tr_e * 1.65),
            csr_matrix(Zb_tr_e * 0.65),
            csr_matrix(S_tr),
        ]).tocsr()
        J_va = hstack([
            X_va_sp,
            csr_matrix(Zq_va_e * 1.65),
            csr_matrix(Zb_va_e * 0.65),
            csr_matrix(S_va),
        ]).tocsr()

        lr_j = LogisticRegression(C=3.0, max_iter=500, tol=1e-4, random_state=SEED + f).fit(
            J_tr, y_tr
        )
        oof_joint_lr[va_i] = lr_j.predict_proba(J_va)

        svc_j = CalibratedClassifierCV(
            LinearSVC(C=0.35, random_state=SEED + f, max_iter=2000),
            method="sigmoid",
            cv=3,
        ).fit(J_tr, y_tr)
        oof_joint_svc[va_i] = svc_j.predict_proba(J_va)

        # --- Upgrade 3: Dedicated Super-Group Sibling Specialists (trained on Joint Multi-Modal space) ---
        for g_name, g_models in SIBLING_SUPERGROUPS.items():
            g_class_ids = [MODEL_TO_IDX[m] for m in g_models]
            id_to_local = {cid: li for li, cid in enumerate(g_class_ids)}
            tr_mask = np.isin(y_tr, g_class_ids)
            y_tr_local = np.array([id_to_local[int(c)] for c in y_tr[tr_mask]])

            # Specialist ensemble: Joint Multi-Modal LogReg + Calibrated SVC dedicated purely to this sibling group
            sp_lr = LogisticRegression(C=2.5, max_iter=500, tol=1e-4, random_state=SEED + f).fit(
                J_tr[tr_mask], y_tr_local
            )
            sp_svc = CalibratedClassifierCV(
                LinearSVC(C=0.30, random_state=SEED + f, max_iter=2000),
                method="sigmoid",
                cv=3,
            ).fit(J_tr[tr_mask], y_tr_local)

            # Predict blindly on ALL validation passages (group mass P(g|x) comes strictly from global stacker!)
            spec_oofs[g_name][va_i] = 0.6 * sp_lr.predict_proba(J_va) + 0.4 * sp_svc.predict_proba(J_va)

        print(
            f"  Fold {f} ({time.perf_counter()-f0:.1f}s) | "
            f"Qwen-LEACE-LR={balanced_accuracy_score(y_va, oof_qwen_leace_lr[va_i].argmax(1)):.4f} | "
            f"Joint-LR={balanced_accuracy_score(y_va, oof_joint_lr[va_i].argmax(1)):.4f} | "
            f"Joint-SVC={balanced_accuracy_score(y_va, oof_joint_svc[va_i].argmax(1)):.4f}"
        )

    # --- Upgrade 4: Nested-OOF Temperature-Calibrated Logit-Simplex Master Phase 3 Stacker ---
    stack_components = {
        "TrackB_CPU_Stack": tb_stack,
        "TrackA_ModernBERT_Large": oof_modernbert,
        "M3a_Qwen3B_LEACE_LogReg": oof_qwen_leace_lr,
        "M3b_Qwen3B_LEACE_CalSVC": oof_qwen_leace_svc,
        "M3c_BGE_LEACE_LogReg": oof_bge_leace_lr,
        "M3d_Joint_MultiModal_LogReg": oof_joint_lr,
        "M3e_Joint_MultiModal_CalSVC": oof_joint_svc,
        "TrackD_MultiObserver_LogProbs": oof_logprob,
    }
    comp_keys = list(stack_components.keys())
    global_p3_oof = np.zeros((len(train), NUM_CLASSES), dtype=np.float64)
    fold_weights = []

    for f in range(N_FOLDS):
        tr, va = (folds != f), (folds == f)
        cal_tr, cal_va = [], []
        for k in comp_keys:
            z = probs_to_logits(stack_components[k])
            t = fit_temperature(z[tr], y[tr])
            cal_tr.append(z[tr] / t)
            cal_va.append(z[va] / t)

        def obj(raw_w: np.ndarray) -> float:
            w = softmax(raw_w)
            p = softmax(sum(wi * z for wi, z in zip(w, cal_tr)), axis=1)
            return float(log_loss(y[tr], np.clip(p, 1e-7, 1 - 1e-7), labels=np.arange(NUM_CLASSES)))

        w = softmax(minimize(obj, np.zeros(len(comp_keys)), method="BFGS").x)
        fold_weights.append(w)
        global_p3_oof[va] = softmax(sum(wi * z for wi, z in zip(w, cal_va)), axis=1)

    mean_weights = {k: round(float(v), 3) for k, v in zip(comp_keys, np.mean(fold_weights, axis=0))}

    # --- Apply Upgrade 3 Hierarchical Super-Group Sibling Refiner (strictly Nested-OOF tuned alpha_g!) ---
    def apply_sibling_refiner(base_probs: np.ndarray, alphas: dict[str, float]) -> np.ndarray:
        refined = base_probs.copy()
        for g_name, g_models in SIBLING_SUPERGROUPS.items():
            alpha = alphas.get(g_name, 0.0)
            if alpha <= 1e-6:
                continue
            cids = [MODEL_TO_IDX[m] for m in g_models]
            group_mass = refined[:, cids].sum(axis=1, keepdims=True)
            spec_p = spec_oofs[g_name]  # conditional P(m | g, x)
            refined[:, cids] = (1.0 - alpha) * refined[:, cids] + alpha * (group_mass * spec_p)
        refined /= np.clip(refined.sum(axis=1, keepdims=True), 1e-12, None)
        return refined

    refined_p3_oof = np.zeros_like(global_p3_oof)
    learned_alphas: dict[str, list[float]] = {g: [] for g in SIBLING_SUPERGROUPS}
    for f in range(N_FOLDS):
        tr, va = (folds != f), (folds == f)
        fold_alpha = {}
        for g_name, g_models in SIBLING_SUPERGROUPS.items():
            cids = [MODEL_TO_IDX[m] for m in g_models]
            # Tune alpha_g on training folds minimizing log-loss (smooth & zero BAcc overfit)
            def g_obj(a: float) -> float:
                p_tmp = global_p3_oof[tr].copy()
                gm = p_tmp[:, cids].sum(axis=1, keepdims=True)
                p_tmp[:, cids] = (1.0 - a) * p_tmp[:, cids] + a * (gm * spec_oofs[g_name][tr])
                p_tmp /= np.clip(p_tmp.sum(axis=1, keepdims=True), 1e-12, None)
                return float(log_loss(y[tr], np.clip(p_tmp, 1e-7, 1 - 1e-7), labels=np.arange(NUM_CLASSES)))

            res_a = minimize_scalar(g_obj, bounds=(0.0, 0.65), method="bounded")
            fold_alpha[g_name] = float(res_a.x)
            learned_alphas[g_name].append(float(res_a.x))

        # Apply learned fold alphas strictly to held-out fold va
        va_full = apply_sibling_refiner(global_p3_oof, fold_alpha)
        refined_p3_oof[va] = va_full[va]

    mean_alphas = {g: round(float(np.mean(v)), 3) for g, v in learned_alphas.items()}

    # Choose best strictly by Nested-OOF Balanced Accuracy & LogLoss
    b_global = balanced_accuracy_score(y, global_p3_oof.argmax(1))
    b_refined = balanced_accuracy_score(y, refined_p3_oof.argmax(1))
    ll_global = log_loss(y, np.clip(global_p3_oof, 1e-7, 1 - 1e-7), labels=np.arange(NUM_CLASSES))
    ll_refined = log_loss(y, np.clip(refined_p3_oof, 1e-7, 1 - 1e-7), labels=np.arange(NUM_CLASSES))
    final_p3_oof = refined_p3_oof if (b_refined >= b_global or ll_refined < ll_global - 0.002) else global_p3_oof

    postproc = evaluate_nested_postprocessing(final_p3_oof, y, folds, l2_reg=0.025)

    # Full authentic Phase 1/2 -> Phase 3 ablation waterfall
    progression = [
        ("M1a_Stylometry_GBDT", tb_sub["M1a_Stylometry_GBDT"].astype(np.float64)),
        ("M1_TrackB_CPU_Stack", tb_stack),
        ("M2_TrackA_ModernBERT_Large", oof_modernbert),
        ("M2_TrackC_Qwen3B_Phase2", oof_qwen_p2),
        ("M2_Phase2_Master_Stack", phase2_master),
        ("M3a_Qwen3B_PCA1024_LEACE", oof_qwen_leace_lr),
        ("M3d_Joint_MultiModal_Fusion", oof_joint_lr),
        ("M3_Phase3_Global_Stack", global_p3_oof),
        ("M3_Phase3_Final_SiblingRefined", final_p3_oof),
    ]
    ablation_records = [
        compute_detailed_metrics(y, probs, word_counts, name)
        for name, probs in progression
    ]

    print("\n=== AUTHENTIC PHASE 3 UPGRADE BENCHMARK (5-FOLD LEAK-FREE OOF) ===")
    for rec in ablation_records:
        print(
            f"  {rec['name']:32s} | BAcc={rec['balanced_accuracy']:.5f} | "
            f"LogLoss={rec['log_loss']:.4f} | LabAcc={rec['lab_accuracy']:.4f} | "
            f"RecallStd={rec['recall_std']:.4f}"
        )
    print("\nLearned Phase 3 Simplex Weights:", mean_weights)
    print("Learned Sibling Refiner Alphas:", mean_alphas)
    print("Nested-OOF Post-Processing & Sinkhorn Audit:", json.dumps(postproc, indent=2))

    # Save Phase 3 OOF & metrics
    out_oof = pd.DataFrame(final_p3_oof, columns=[f"prob_{m}" for m in OFFICIAL_MODELS])
    out_oof.insert(0, "fold", folds)
    out_oof.insert(0, "model", train["model"].values)
    out_oof.insert(0, "prompt_id", train["prompt_id"].values)
    out_oof.insert(0, "id", train["id"].values)
    out_oof.to_parquet(ARTIFACTS_DIR / "phase3_master_oof.parquet", index=False)
    out_oof.to_csv(ARTIFACTS_DIR / "phase3_master_oof.csv", index=False)

    # Refresh Workbench payload with Phase 2 vs Phase 3 direct comparison!
    wb_path = export_workbench_payload(
        train=train,
        X_sty=X_sty,
        sty_names=sty_names,
        ablation_records=ablation_records,
        best_probs=final_p3_oof,
        postproc_report=postproc,
        model_oofs={
            "TrackB_CPU_Stack": tb_stack,
            "TrackA_ModernBERT": oof_modernbert,
            "M3a_Qwen3B_LEACE": oof_qwen_leace_lr,
            "M3d_Joint_MultiModal": oof_joint_lr,
            "M3_Phase3_Final": final_p3_oof,
        },
    )

    # Inject explicit Phase 2 vs Phase 3 per-class Recall diff metadata into diagnostics.json
    wb_json = json.loads(wb_path.read_text(encoding="utf-8"))
    p2_rec = compute_detailed_metrics(y, phase2_master, word_counts, "Phase2_Master")
    p3_rec = ablation_records[-1]
    wb_json["phase_comparison"] = {
        "phase2_label": "M2 Phase 2 Master Stack",
        "phase3_label": "M3 Phase 3 Upgraded Stack",
        "phase2_bacc": p2_rec["balanced_accuracy"],
        "phase3_bacc": p3_rec["balanced_accuracy"],
        "phase3_sinkhorn_020_bacc": postproc["sinkhorn_uniform_oof"]["damping_0.20"],
        "phase2_logloss": p2_rec["log_loss"],
        "phase3_logloss": p3_rec["log_loss"],
        "phase2_lab_acc": p2_rec["lab_accuracy"],
        "phase3_lab_acc": p3_rec["lab_accuracy"],
        "phase2_per_class_recall": p2_rec["per_class_recall"],
        "phase3_per_class_recall": p3_rec["per_class_recall"],
        "learned_simplex_weights": mean_weights,
        "learned_sibling_alphas": mean_alphas,
    }
    wb_path.write_text(json.dumps(wb_json), encoding="utf-8")

    # Save Phase 3 metrics JSON
    summary = {
        "runtime_sec": round(time.perf_counter() - t0, 2),
        "learned_simplex_weights": mean_weights,
        "learned_sibling_alphas": mean_alphas,
        "phase2_master_bacc": p2_rec["balanced_accuracy"],
        "phase3_global_bacc": round(float(b_global), 5),
        "phase3_refined_bacc": round(float(b_refined), 5),
        "phase3_final_bacc": p3_rec["balanced_accuracy"],
        "phase3_final_logloss": p3_rec["log_loss"],
        "phase3_final_lab_acc": p3_rec["lab_accuracy"],
        "lift_vs_phase2_pp": round((p3_rec["balanced_accuracy"] - p2_rec["balanced_accuracy"]) * 100, 3),
        "postprocessing": postproc,
        "ablation": [
            {k: v for k, v in r.items() if k != "confusion_matrix_family_order"}
            for r in ablation_records
        ],
    }
    (ARTIFACTS_DIR / "phase3_metrics.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(f"\n[Phase 3 Done] Total runtime: {time.perf_counter()-t0:.1f}s | Workbench updated -> {wb_path}")
    return summary


if __name__ == "__main__":
    run_phase3_upgrade()
