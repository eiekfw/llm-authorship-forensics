"""End-to-end leak-free 5-fold Track B + Sparse-LEACE + Level-2 Stacker pipeline.

Trains strictly inside locked StratifiedGroupKFold(prompt_id) splits, validates
submission.parquet against sample_submission.parquet, and exports authentic OOF
telemetry for the interactive Forensic Diagnostics Workbench.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.sparse import csr_matrix, hstack
from scipy.special import softmax
from sklearn.calibration import CalibratedClassifierCV
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix, log_loss
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import RobustScaler, StandardScaler
from sklearn.svm import LinearSVC

from sklearn.ensemble import HistGradientBoostingClassifier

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
from src.eda_and_splits import build_locked_splits
from src.leace import LEACEPromptEraser
from src.postprocess import (
    apply_damped_sinkhorn,
    evaluate_nested_postprocessing,
    fit_logit_bias_coordinate_ascent,
    fit_temperature,
    probs_to_logits,
)
from src.stylometry import StylometryExtractor, to_function_word_skeleton
from src.validate_submission import validate_submission


def compute_detailed_metrics(
    y_true: np.ndarray,
    probs: np.ndarray,
    word_counts: np.ndarray,
    name: str,
) -> dict:
    """Compute Balanced Accuracy, per-class recall, lab accuracy, and length-bucket metrics."""
    preds = np.argmax(probs, axis=1)
    bacc = float(balanced_accuracy_score(y_true, preds))
    ll = float(log_loss(y_true, np.clip(probs, 1e-7, 1 - 1e-7), labels=np.arange(NUM_CLASSES)))

    per_class_recall = {}
    for idx, model in IDX_TO_MODEL.items():
        mask = y_true == idx
        rec = float(np.mean(preds[mask] == idx)) if mask.any() else 0.0
        per_class_recall[model] = round(rec, 4)

    rec_vals = list(per_class_recall.values())
    sorted_rec = sorted(per_class_recall.items(), key=lambda kv: kv[1])

    # Lab-level accuracy (6 labs)
    true_labs = np.array([MODEL_TO_FAMILY[IDX_TO_MODEL[i]] for i in y_true])
    pred_labs = np.array([MODEL_TO_FAMILY[IDX_TO_MODEL[i]] for i in preds])
    lab_acc = float(np.mean(true_labs == pred_labs))

    # Intra-family conditional accuracy (given lab is right, did it pick the right sibling?)
    intra_family = {}
    for fam, fam_models in MODEL_FAMILIES.items():
        if len(fam_models) < 2:
            continue
        fam_mask = true_labs == fam
        both_fam = fam_mask & (pred_labs == fam)
        cond_acc = float(np.mean(preds[both_fam] == y_true[both_fam])) if both_fam.any() else 0.0
        fam_recall = float(np.mean(pred_labs[fam_mask] == fam)) if fam_mask.any() else 0.0
        intra_family[fam] = {
            "lab_recall": round(fam_recall, 4),
            "sibling_cond_acc": round(cond_acc, 4),
        }

    # Length-stratified balanced accuracy
    buckets = {
        "short_lt_90w": word_counts < 90,
        "mid_90_160w": (word_counts >= 90) & (word_counts <= 160),
        "long_gt_160w": word_counts > 160,
    }
    length_bacc = {}
    for bname, bmask in buckets.items():
        if bmask.sum() > 20:
            length_bacc[bname] = round(
                float(balanced_accuracy_score(y_true[bmask], preds[bmask])), 4
            )

    # Family-ordered 18x18 confusion matrix
    fam_order_idx = [MODEL_TO_IDX[m] for m in FAMILY_ORDERED_MODELS]
    cm = confusion_matrix(y_true, preds, labels=fam_order_idx)

    return {
        "name": name,
        "balanced_accuracy": round(bacc, 5),
        "log_loss": round(ll, 5),
        "lab_accuracy": round(lab_acc, 5),
        "recall_std": round(float(np.std(rec_vals)), 4),
        "worst_3_classes": [{"model": m, "recall": r} for m, r in sorted_rec[:3]],
        "best_3_classes": [{"model": m, "recall": r} for m, r in sorted_rec[-3:][::-1]],
        "per_class_recall": per_class_recall,
        "intra_family": intra_family,
        "length_bacc": length_bacc,
        "confusion_matrix_family_order": cm.tolist(),
    }


def _fit_gbdt(X_tr: np.ndarray, y_tr: np.ndarray, X_va: np.ndarray, y_va: np.ndarray, seed: int):
    model = HistGradientBoostingClassifier(
        max_iter=120,
        learning_rate=0.07,
        max_depth=5,
        max_leaf_nodes=15,
        max_bins=128,
        min_samples_leaf=25,
        l2_regularization=5.0,
        early_stopping=True,
        n_iter_no_change=15,
        validation_fraction=0.12,
        random_state=seed,
    )
    model.fit(X_tr, y_tr)
    return model


def build_multiview_tfidf(
    tr_texts: list[str],
    va_texts: list[str],
    te_texts: list[str],
    tr_skel: list[str],
    va_skel: list[str],
    te_skel: list[str],
):
    """Fit 4 complementary sparse TF-IDF views strictly on training folds."""
    # 1. Raw case- & Unicode-sensitive char n-grams (captures curly quotes, em-dashes, punctuation!)
    vec_char_raw = TfidfVectorizer(
        analyzer="char",
        ngram_range=(2, 4),
        lowercase=False,
        sublinear_tf=True,
        min_df=5,
        max_df=0.98,
        max_features=35000,
    )
    # 2. Word-boundary char n-grams (captures morphological prefixes/suffixes & hyphenation)
    vec_char_wb = TfidfVectorizer(
        analyzer="char_wb",
        ngram_range=(3, 5),
        lowercase=True,
        sublinear_tf=True,
        min_df=5,
        max_df=0.98,
        max_features=30000,
    )
    # 3. Word n-grams preserving punctuation tokens via custom regex
    vec_word = TfidfVectorizer(
        analyzer="word",
        token_pattern=r"(?u) \u2014 |\u2014|\u2013|[A-Za-z]+(?:['\u2019][A-Za-z]+)*|[\"\u201c\u201d\u2018\u2019;:,!?()]",
        ngram_range=(1, 2),
        lowercase=False,
        sublinear_tf=True,
        min_df=5,
        max_df=0.98,
        max_features=25000,
    )
    # 4. Content-masked function-word & punctuation skeleton n-grams (topic-blind!)
    vec_skel = TfidfVectorizer(
        analyzer="word",
        token_pattern=r"\S+",
        ngram_range=(1, 3),
        lowercase=False,
        sublinear_tf=True,
        min_df=5,
        max_df=0.98,
        max_features=25000,
    )

    X_tr = hstack([
        vec_char_raw.fit_transform(tr_texts),
        vec_char_wb.fit_transform(tr_texts),
        vec_word.fit_transform(tr_texts),
        vec_skel.fit_transform(tr_skel),
    ]).tocsr()
    X_va = hstack([
        vec_char_raw.transform(va_texts),
        vec_char_wb.transform(va_texts),
        vec_word.transform(va_texts),
        vec_skel.transform(va_skel),
    ]).tocsr()
    X_te = hstack([
        vec_char_raw.transform(te_texts),
        vec_char_wb.transform(te_texts),
        vec_word.transform(te_texts),
        vec_skel.transform(te_skel),
    ]).tocsr()
    return X_tr, X_va, X_te, vec_skel


def export_workbench_payload(
    train: pd.DataFrame,
    X_sty: np.ndarray,
    sty_names: list[str],
    ablation_records: list[dict],
    best_probs: np.ndarray,
    postproc_report: dict,
    model_oofs: dict[str, np.ndarray],
) -> Path:
    """Export 100% authentic OOF telemetry & passage forensics for the React Workbench."""
    DASHBOARD_DATA_DIR.mkdir(parents=True, exist_ok=True)
    y_true = train["target"].to_numpy()
    preds = np.argmax(best_probs, axis=1)

    # 1. Normalized 18-model stylometric radar fingerprint (z-scored across 18 models)
    radar_keys = [
        ("em_total_100w", "Em-Dash Density"),
        ("em_spaced_100w", "Spaced Em-Dash"),
        ("curly_total_100w", "Curly Quotes"),
        ("straight_total_100w", "Straight Quotes"),
        ("semicolon_100w", "Semicolons"),
        ("colon_100w", "Colons"),
        ("sent_w_mean", "Sentence Length"),
        ("sent_w_cv", "Burstiness (CV)"),
        ("mattr_35", "Lexical Diversity"),
        ("dm_total_100w", "Discourse Markers"),
    ]
    sty_df = pd.DataFrame(X_sty, columns=sty_names)
    sty_df["model"] = train["model"].values
    model_means = sty_df.groupby("model")[[k for k, _ in radar_keys]].mean()
    # Min-max scale to [0, 100] across the 18 models for clean radar comparison
    norm_means = (model_means - model_means.min()) / (model_means.max() - model_means.min() + 1e-9) * 100.0

    radar_profiles = []
    for m in FAMILY_ORDERED_MODELS:
        radar_profiles.append(
            {
                "model": m,
                "family": MODEL_TO_FAMILY[m],
                "raw": {k: round(float(model_means.loc[m, k]), 3) for k, _ in radar_keys},
                "norm": {k: round(float(norm_means.loc[m, k]), 1) for k, _ in radar_keys},
            }
        )

    # 2. Top confused pairs + real OOF misclassified passages (for direct-manipulation inspection)
    fam_idx = [MODEL_TO_IDX[m] for m in FAMILY_ORDERED_MODELS]
    cm = confusion_matrix(y_true, preds, labels=fam_idx)
    confused_pairs = []
    for i, m_true in enumerate(FAMILY_ORDERED_MODELS):
        for j, m_pred in enumerate(FAMILY_ORDERED_MODELS):
            if i == j or cm[i, j] == 0:
                continue
            confused_pairs.append(
                {
                    "true_model": m_true,
                    "pred_model": m_pred,
                    "true_family": MODEL_TO_FAMILY[m_true],
                    "pred_family": MODEL_TO_FAMILY[m_pred],
                    "same_family": MODEL_TO_FAMILY[m_true] == MODEL_TO_FAMILY[m_pred],
                    "count": int(cm[i, j]),
                }
            )
    confused_pairs.sort(key=lambda d: d["count"], reverse=True)

    # Collect up to 6 misclassified examples per (true_model, pred_model) pair for interactive drilldown
    error_examples: dict[str, list[dict]] = {}
    for row_i in range(len(train)):
        if preds[row_i] == y_true[row_i]:
            continue
        tm = IDX_TO_MODEL[int(y_true[row_i])]
        pm = IDX_TO_MODEL[int(preds[row_i])]
        key = f"{tm}__{pm}"
        bucket = error_examples.setdefault(key, [])
        if len(bucket) < 6:
            p_row = best_probs[row_i]
            top3_idx = np.argsort(p_row)[::-1][:3]
            bucket.append(
                {
                    "id": str(train["id"].iloc[row_i]),
                    "prompt_id": str(train["prompt_id"].iloc[row_i]),
                    "fold": int(train["fold"].iloc[row_i]),
                    "true_model": tm,
                    "pred_model": pm,
                    "true_prob": round(float(p_row[y_true[row_i]]), 4),
                    "pred_prob": round(float(p_row[preds[row_i]]), 4),
                    "top3": [
                        {"model": IDX_TO_MODEL[int(ci)], "prob": round(float(p_row[ci]), 4)}
                        for ci in top3_idx
                    ],
                    "word_count": int(len(str(train["text"].iloc[row_i]).split())),
                    "text": str(train["text"].iloc[row_i]),
                }
            )

    # 3. Compact OOF probability payload (family-ordered columns, 4-decimal float) for live browser
    #    threshold / logit-bias / Sinkhorn counterfactual simulation!
    fam_order_probs = best_probs[:, fam_idx]
    fam_order_true = np.array([FAMILY_ORDERED_MODELS.index(IDX_TO_MODEL[int(t)]) for t in y_true])

    payload = {
        "meta": {
            "competition": "Name That LLM (Kaggle 2027)",
            "n_samples": int(len(train)),
            "n_prompts": int(train["prompt_id"].nunique()),
            "n_folds": N_FOLDS,
            "cv_strategy": "5-Fold StratifiedGroupKFold (grouped by prompt_id)",
            "data_source": "Authentic Official Kaggle train.csv OOF Predictions",
            "models_family_order": FAMILY_ORDERED_MODELS,
            "model_families": MODEL_FAMILIES,
            "model_to_family": MODEL_TO_FAMILY,
        },
        "ablation_history": ablation_records,
        "postprocessing": postproc_report,
        "radar_axes": [{"key": k, "label": lbl} for k, lbl in radar_keys],
        "radar_profiles": radar_profiles,
        "top_confused_pairs": confused_pairs[:25],
        "error_examples": error_examples,
        "live_oof_sim": {
            "y_true": fam_order_true.tolist(),
            "folds": train["fold"].astype(int).tolist(),
            "probs": np.round(fam_order_probs, 4).tolist(),
            "optimal_bias_family_order": [
                postproc_report["mean_logit_bias"][MODEL_TO_IDX[m]]
                for m in FAMILY_ORDERED_MODELS
            ],
            "optimal_temperature": postproc_report["mean_temperature"],
        },
        "submodel_correlation": {
            "names": list(model_oofs.keys()),
            "agreement_matrix": [
                [
                    round(
                        float(
                            np.mean(
                                np.argmax(model_oofs[a], axis=1)
                                == np.argmax(model_oofs[b], axis=1)
                            )
                        ),
                        4,
                    )
                    for b in model_oofs.keys()
                ]
                for a in model_oofs.keys()
            ],
        },
    }

    out_path = DASHBOARD_DATA_DIR / "diagnostics.json"
    out_path.write_text(json.dumps(payload), encoding="utf-8")
    return out_path


def run_track_b_pipeline(reuse_gbdt_cache: bool = False) -> None:
    t0 = time.perf_counter()
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

    folds_path = ARTIFACTS_DIR / "folds.parquet"
    if not folds_path.exists():
        build_locked_splits()

    train = pd.read_csv(DATA_DIR / "train.csv")
    folds_df = pd.read_parquet(folds_path)
    train = train.merge(folds_df[["id", "target", "fold"]], on="id", how="inner")
    test = pd.read_csv(DATA_DIR / "test.csv")

    y = train["target"].to_numpy()
    folds = train["fold"].to_numpy()
    prompts = train["prompt_id"].to_numpy()
    texts = train["text"].astype(str).tolist()
    test_texts = test["text"].astype(str).tolist()
    word_counts = train["text"].str.split().str.len().to_numpy()

    print(f"[Track B] Loaded train={len(train)}, test={len(test)}, reuse_gbdt_cache={reuse_gbdt_cache}")

    # Step 1: Extract deterministic passage-level stylometry & content-masked skeleton
    t_feat = time.perf_counter()
    sty = StylometryExtractor().fit(texts)
    X_sty = sty.transform(texts)
    X_sty_test = sty.transform(test_texts)
    sty_names = sty.get_feature_names_out()
    skel_texts = [to_function_word_skeleton(t) for t in texts]
    skel_test = [to_function_word_skeleton(t) for t in test_texts]
    print(f"[Track B] Extracted {X_sty.shape[1]} stylometry features + skeletons in {time.perf_counter() - t_feat:.1f}s")

    # OOF & Test prediction containers
    model_names = [
        "M1a_Stylometry_GBDT",
        "M1b_Skeleton_TFIDF_LogReg",
        "M1c_MultiView_TFIDF_LogReg",
        "M1d_MultiView_TFIDF_CalSVC",
        "M1e_SVD_NoLEACE_LogReg",
        "M1f_SVD_LEACE_LogReg",
        "M1g_Hybrid_Sty_Sparse_GBDT",
    ]
    oofs = {m: np.zeros((len(train), NUM_CLASSES), dtype=np.float64) for m in model_names}
    tests = {m: np.zeros((len(test), NUM_CLASSES), dtype=np.float64) for m in model_names}

    cache_oof_path = ARTIFACTS_DIR / "track_b_submodel_oofs.npz"
    cache_test_path = ARTIFACTS_DIR / "track_b_submodel_tests.npz"
    use_cache = reuse_gbdt_cache and cache_oof_path.exists() and cache_test_path.exists()
    if use_cache:
        c_oof = np.load(cache_oof_path)
        c_tst = np.load(cache_test_path)
        for ck in ("M1a_Stylometry_GBDT", "M1d_MultiView_TFIDF_CalSVC", "M1g_Hybrid_Sty_Sparse_GBDT"):
            if ck in c_oof and ck in c_tst:
                oofs[ck] = c_oof[ck].astype(np.float64)
                tests[ck] = c_tst[ck].astype(np.float64)
        print("[Track B] Reused locked 5-fold cached OOFs for GBDT & CalSVC submodels.")

    for fold in range(N_FOLDS):
        f_start = time.perf_counter()
        tr_idx = np.where(folds != fold)[0]
        va_idx = np.where(folds == fold)[0]

        y_tr, y_va = y[tr_idx], y[va_idx]
        p_tr = prompts[tr_idx]

        # 1. M1a: Pure Stylometry GBDT
        if not use_cache:
            gbdt_sty = _fit_gbdt(X_sty[tr_idx], y_tr, X_sty[va_idx], y_va, seed=SEED + fold)
            oofs["M1a_Stylometry_GBDT"][va_idx] = gbdt_sty.predict_proba(X_sty[va_idx])
            tests["M1a_Stylometry_GBDT"] += gbdt_sty.predict_proba(X_sty_test) / N_FOLDS

        # 2. Multi-View TF-IDF (fit strictly on training fold!)
        tr_t = [texts[i] for i in tr_idx]
        va_t = [texts[i] for i in va_idx]
        tr_sk = [skel_texts[i] for i in tr_idx]
        va_sk = [skel_texts[i] for i in va_idx]
        X_tr_sp, X_va_sp, X_te_sp, vec_skel = build_multiview_tfidf(
            tr_t, va_t, test_texts, tr_sk, va_sk, skel_test
        )

        # M1b: Content-Masked Function-Word Skeleton Only (tol=1e-4 ensures full L-BFGS convergence!)
        X_tr_sk = vec_skel.transform(tr_sk)
        X_va_sk = vec_skel.transform(va_sk)
        X_te_sk = vec_skel.transform(skel_test)
        lr_skel = LogisticRegression(C=3.0, max_iter=500, tol=1e-4, random_state=SEED + fold)
        lr_skel.fit(X_tr_sk, y_tr)
        oofs["M1b_Skeleton_TFIDF_LogReg"][va_idx] = lr_skel.predict_proba(X_va_sk)
        tests["M1b_Skeleton_TFIDF_LogReg"] += lr_skel.predict_proba(X_te_sk) / N_FOLDS

        # Combine scaled stylometry with sparse multi-view TF-IDF for linear models
        scaler_sp = RobustScaler(with_centering=False)
        X_sty_tr_sc = np.clip(scaler_sp.fit_transform(X_sty[tr_idx]), -6.0, 6.0) * 0.08
        X_sty_va_sc = np.clip(scaler_sp.transform(X_sty[va_idx]), -6.0, 6.0) * 0.08
        X_sty_te_sc = np.clip(scaler_sp.transform(X_sty_test), -6.0, 6.0) * 0.08

        X_tr_comb = hstack([X_tr_sp, csr_matrix(X_sty_tr_sc)]).tocsr()
        X_va_comb = hstack([X_va_sp, csr_matrix(X_sty_va_sc)]).tocsr()
        X_te_comb = hstack([X_te_sp, csr_matrix(X_sty_te_sc)]).tocsr()

        # M1c: Multi-View Sparse + Stylometry Multinomial Logistic Regression
        lr_mv = LogisticRegression(C=5.0, max_iter=500, tol=1e-4, random_state=SEED + fold)
        lr_mv.fit(X_tr_comb, y_tr)
        oofs["M1c_MultiView_TFIDF_LogReg"][va_idx] = lr_mv.predict_proba(X_va_comb)
        tests["M1c_MultiView_TFIDF_LogReg"] += lr_mv.predict_proba(X_te_comb) / N_FOLDS

        # M1d: Multi-View Sparse + Stylometry Calibrated LinearSVC (Hinge margin inductive bias)
        if not use_cache:
            svc = CalibratedClassifierCV(
                LinearSVC(C=0.45, random_state=SEED + fold, max_iter=1500),
                method="sigmoid",
                cv=3,
            )
            svc.fit(X_tr_comb, y_tr)
            oofs["M1d_MultiView_TFIDF_CalSVC"][va_idx] = svc.predict_proba(X_va_comb)
            tests["M1d_MultiView_TFIDF_CalSVC"] += svc.predict_proba(X_te_comb) / N_FOLDS

        # M1e vs M1f: Controlled LEACE Prompt-Concept Erasure ONLY on SVD(TF-IDF), preserving Stylometry intact!
        svd = TruncatedSVD(n_components=128, n_iter=4, random_state=SEED + fold)
        sc_svd = StandardScaler()
        Z_tr = sc_svd.fit_transform(svd.fit_transform(X_tr_sp))
        Z_va = sc_svd.transform(svd.transform(X_va_sp))
        Z_te = sc_svd.transform(svd.transform(X_te_sp))

        sc_sty = StandardScaler()
        S_tr_d = sc_sty.fit_transform(X_sty[tr_idx])
        S_va_d = sc_sty.transform(X_sty[va_idx])
        S_te_d = sc_sty.transform(X_sty_test)

        # Without LEACE
        D_tr_raw = np.hstack([Z_tr, S_tr_d])
        D_va_raw = np.hstack([Z_va, S_va_d])
        D_te_raw = np.hstack([Z_te, S_te_d])
        lr_noleace = LogisticRegression(C=0.2, max_iter=500, tol=1e-4, random_state=SEED + fold)
        lr_noleace.fit(D_tr_raw, y_tr)
        oofs["M1e_SVD_NoLEACE_LogReg"][va_idx] = lr_noleace.predict_proba(D_va_raw)
        tests["M1e_SVD_NoLEACE_LogReg"] += lr_noleace.predict_proba(D_te_raw) / N_FOLDS

        # With Closed-Form LEACE on SVD topic subspace ONLY (damped strength=0.65 preserves rare style SVD axes)
        leace = LEACEPromptEraser(reg=5e-2, strength=0.65).fit(Z_tr, p_tr)
        D_tr_leace = np.hstack([leace.transform(Z_tr), S_tr_d])
        D_va_leace = np.hstack([leace.transform(Z_va), S_va_d])
        D_te_leace = np.hstack([leace.transform(Z_te), S_te_d])

        lr_leace = LogisticRegression(C=0.2, max_iter=500, tol=1e-4, random_state=SEED + fold)
        lr_leace.fit(D_tr_leace, y_tr)
        oofs["M1f_SVD_LEACE_LogReg"][va_idx] = lr_leace.predict_proba(D_va_leace)
        tests["M1f_SVD_LEACE_LogReg"] += lr_leace.predict_proba(D_te_leace) / N_FOLDS

        # M1g: Hybrid Stylometry + LEACE-scrubbed SVD Top-64 GBDT
        if not use_cache:
            H_tr = np.hstack([X_sty[tr_idx], D_tr_leace[:, :64]])
            H_va = np.hstack([X_sty[va_idx], D_va_leace[:, :64]])
            H_te = np.hstack([X_sty_test, D_te_leace[:, :64]])
            gbdt_hyb = _fit_gbdt(H_tr, y_tr, H_va, y_va, seed=SEED + 100 + fold)
            oofs["M1g_Hybrid_Sty_Sparse_GBDT"][va_idx] = gbdt_hyb.predict_proba(H_va)
            tests["M1g_Hybrid_Sty_Sparse_GBDT"] += gbdt_hyb.predict_proba(H_te) / N_FOLDS

        print(
            f"  Fold {fold} done in {time.perf_counter() - f_start:.1f}s | "
            f"Skel={balanced_accuracy_score(y_va, oofs['M1b_Skeleton_TFIDF_LogReg'][va_idx].argmax(1)):.4f} | "
            f"MV-LR={balanced_accuracy_score(y_va, oofs['M1c_MultiView_TFIDF_LogReg'][va_idx].argmax(1)):.4f} | "
            f"NoLEACE={balanced_accuracy_score(y_va, oofs['M1e_SVD_NoLEACE_LogReg'][va_idx].argmax(1)):.4f} -> "
            f"LEACE={balanced_accuracy_score(y_va, oofs['M1f_SVD_LEACE_LogReg'][va_idx].argmax(1)):.4f}"
        )

    # Level-2 Nested-OOF Calibrated Logit-Space Simplex Meta-Ensemble (low-variance, zero overfit!)
    meta_keys = [
        "M1a_Stylometry_GBDT",
        "M1b_Skeleton_TFIDF_LogReg",
        "M1c_MultiView_TFIDF_LogReg",
        "M1d_MultiView_TFIDF_CalSVC",
        "M1f_SVD_LEACE_LogReg",
        "M1g_Hybrid_Sty_Sparse_GBDT",
    ]
    stack_oof = np.zeros((len(train), NUM_CLASSES), dtype=np.float64)
    stack_test = np.zeros((len(test), NUM_CLASSES), dtype=np.float64)
    fold_weights = []

    for fold in range(N_FOLDS):
        tr_idx = folds != fold
        va_idx = folds == fold

        # Step A: Temperature-calibrate each base submodel strictly inside training folds
        cal_logits_tr, cal_logits_va, cal_logits_te = [], [], []
        for k in meta_keys:
            z_all = probs_to_logits(oofs[k])
            z_te = probs_to_logits(tests[k])
            temp = fit_temperature(z_all[tr_idx], y[tr_idx])
            cal_logits_tr.append(z_all[tr_idx] / temp)
            cal_logits_va.append(z_all[va_idx] / temp)
            cal_logits_te.append(z_te / temp)

        # Step B: Optimize convex simplex weights minimizing multi-class log-loss in logit space
        def obj(raw_w: np.ndarray) -> float:
            w = softmax(raw_w)
            z_blend = sum(wi * z for wi, z in zip(w, cal_logits_tr))
            p_blend = softmax(z_blend, axis=1)
            return float(log_loss(y[tr_idx], np.clip(p_blend, 1e-7, 1.0 - 1e-7), labels=np.arange(NUM_CLASSES)))

        res = minimize(obj, np.zeros(len(meta_keys)), method="BFGS")
        w = softmax(res.x)
        fold_weights.append(w)

        stack_oof[va_idx] = softmax(sum(wi * z for wi, z in zip(w, cal_logits_va)), axis=1)
        stack_test += softmax(sum(wi * z for wi, z in zip(w, cal_logits_te)), axis=1) / N_FOLDS

    mean_w = np.mean(fold_weights, axis=0)
    print("\n[Level-2 Calibrated Logit-Simplex Weights]", {k: round(float(wi), 3) for k, wi in zip(meta_keys, mean_w)})

    oofs["M1_TrackB_MetaStacker"] = stack_oof
    tests["M1_TrackB_MetaStacker"] = stack_test

    # Evaluate Nested-OOF Balanced Accuracy Post-Processing
    postproc_report = evaluate_nested_postprocessing(stack_oof, y, folds, l2_reg=0.025)

    # Compute full ablation metrics table
    ablation_records = []
    for name in model_names + ["M1_TrackB_MetaStacker"]:
        m = compute_detailed_metrics(y, oofs[name], word_counts, name)
        ablation_records.append(m)
        print(
            f"[OOF] {name:30s} | BAcc={m['balanced_accuracy']:.5f} | "
            f"LogLoss={m['log_loss']:.4f} | LabAcc={m['lab_accuracy']:.4f} | "
            f"RecallStd={m['recall_std']:.4f}"
        )

    print("\n[Nested-OOF Post-Processing Audit]")
    print(json.dumps(postproc_report, indent=2))

    # Save OOF parquet for later stacking with Colab GPU Tracks A / C / D
    oof_df = pd.DataFrame(
        stack_oof, columns=[f"prob_{m}" for m in OFFICIAL_MODELS]
    )
    oof_df.insert(0, "fold", folds)
    oof_df.insert(0, "model", train["model"].values)
    oof_df.insert(0, "prompt_id", train["prompt_id"].values)
    oof_df.insert(0, "id", train["id"].values)
    oof_df.to_parquet(ARTIFACTS_DIR / "track_b_oof.parquet", index=False)

    # Also save individual submodel OOFs for downstream multi-track stacking
    np.savez_compressed(
        ARTIFACTS_DIR / "track_b_submodel_oofs.npz",
        **{k: v.astype(np.float32) for k, v in oofs.items()},
    )
    np.savez_compressed(
        ARTIFACTS_DIR / "track_b_submodel_tests.npz",
        **{k: v.astype(np.float32) for k, v in tests.items()},
    )

    # Save metrics JSON
    summary = {
        "runtime_sec": round(time.perf_counter() - t0, 2),
        "n_stylometry_features": int(X_sty.shape[1]),
        "ablation": [
            {k: v for k, v in rec.items() if k != "confusion_matrix_family_order"}
            for rec in ablation_records
        ],
        "postprocessing": postproc_report,
    }
    (ARTIFACTS_DIR / "track_b_metrics.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )

    # Emit verified submission.parquet
    final_test_logits = probs_to_logits(stack_test) / postproc_report["mean_temperature"]
    if postproc_report["use_bias_postprocess"]:
        final_test_logits = final_test_logits + np.array(postproc_report["mean_logit_bias"])[None, :]
    test_preds = [IDX_TO_MODEL[int(i)] for i in np.argmax(final_test_logits, axis=1)]
    sub_df = pd.DataFrame({"id": test["id"].astype(str), "model": test_preds})
    sub_path = ARTIFACTS_DIR / "submission_track_b.parquet"
    sub_df.to_parquet(sub_path, index=False)
    val_report = validate_submission(sub_path)
    print("\n[Submission Validation]", json.dumps(val_report, indent=2))

    # Export real OOF telemetry to Forensic Diagnostics Workbench
    wb_path = export_workbench_payload(
        train=train,
        X_sty=X_sty,
        sty_names=sty_names,
        ablation_records=ablation_records,
        best_probs=stack_oof,
        postproc_report=postproc_report,
        model_oofs={k: oofs[k] for k in meta_keys},
    )
    print(f"[Workbench] Exported authentic diagnostics payload -> {wb_path}")
    print(f"[Done] Total runtime: {time.perf_counter() - t0:.1f}s")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run leak-free 5-fold Track B + LEACE pipeline")
    parser.add_argument("--reuse-gbdt-cache", action="store_true", help="Reuse locked 5-fold GBDT/CalSVC cache")
    args = parser.parse_args()
    run_track_b_pipeline(reuse_gbdt_cache=args.reuse_gbdt_cache)
