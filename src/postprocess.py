"""Leak-free Nested-OOF Balanced Accuracy Post-Processing & Prior-Shift Stress Testing."""

from __future__ import annotations

import numpy as np
from scipy.optimize import minimize, minimize_scalar
from scipy.special import log_softmax, softmax
from sklearn.metrics import balanced_accuracy_score, log_loss


def probs_to_logits(probs: np.ndarray, eps: float = 1e-7) -> np.ndarray:
    p = np.clip(probs, eps, 1.0 - eps)
    p = p / p.sum(axis=1, keepdims=True)
    return np.log(p)


def fit_temperature(logits: np.ndarray, y_true: np.ndarray) -> float:
    """Find scalar temperature minimizing multi-class log-loss."""
    def obj(t: float) -> float:
        p = softmax(logits / t, axis=1)
        return float(log_loss(y_true, p, labels=np.arange(logits.shape[1])))

    res = minimize_scalar(obj, bounds=(0.2, 5.0), method="bounded")
    return float(res.x)


def apply_damped_sinkhorn(
    probs: np.ndarray,
    damping: float = 0.2,
    n_iters: int = 15,
    eps: float = 1e-12,
) -> np.ndarray:
    """Conservative temperature-damped Sinkhorn-Knopp column-marginal balancing.

    damping=0.0 returns original probs; damping=1.0 enforces exact uniform 1/K column sums.
    """
    if damping <= 0.0:
        return probs.copy()
    n, k = probs.shape
    p = np.clip(probs.astype(np.float64), eps, None)
    p = p / p.sum(axis=1, keepdims=True)

    target_col = n / k
    q = p.copy()
    for _ in range(n_iters):
        col_sums = np.clip(q.sum(axis=0, keepdims=True), eps, None)
        q *= (target_col / col_sums) ** damping
        q /= np.clip(q.sum(axis=1, keepdims=True), eps, None)
    return q


def fit_logit_bias_coordinate_ascent(
    logits: np.ndarray,
    y_true: np.ndarray,
    l2_reg: float = 0.015,
    n_rounds: int = 4,
    grid_points: int = 25,
) -> np.ndarray:
    """Coordinate ascent over 18 class logit biases maximizing regularized Balanced Accuracy."""
    k = logits.shape[1]
    bias = np.zeros(k, dtype=np.float64)
    grid = np.linspace(-0.8, 0.8, grid_points)

    def score_fn(b: np.ndarray) -> float:
        preds = np.argmax(logits + b[None, :], axis=1)
        bacc = balanced_accuracy_score(y_true, preds)
        penalty = l2_reg * float(np.mean(b ** 2))
        return bacc - penalty

    best_score = score_fn(bias)
    for _ in range(n_rounds):
        improved = False
        for c in range(k):
            orig = bias[c]
            best_c = orig
            for delta in grid:
                bias[c] = orig + delta
                s = score_fn(bias)
                if s > best_score + 1e-9:
                    best_score = s
                    best_c = bias[c]
                    improved = True
            bias[c] = best_c
        # Zero-center bias for identifiability
        bias -= bias.mean()
        if not improved:
            break
    return bias


def evaluate_nested_postprocessing(
    oof_probs: np.ndarray,
    y_true: np.ndarray,
    folds: np.ndarray,
    l2_reg: float = 0.02,
    sinkhorn_damping_grid: tuple[float, ...] = (0.0, 0.1, 0.2, 0.35),
) -> dict:
    """Strictly nested OOF evaluation of Temperature + Bias + Damped Sinkhorn."""
    raw_preds = np.argmax(oof_probs, axis=1)
    raw_bacc = float(balanced_accuracy_score(y_true, raw_preds))
    logits = probs_to_logits(oof_probs)

    unique_folds = sorted(np.unique(folds))
    nested_bias_preds = np.zeros_like(y_true)
    nested_cal_probs = np.zeros_like(oof_probs, dtype=np.float64)
    fold_biases = []
    fold_temps = []

    for f in unique_folds:
        tr = folds != f
        va = folds == f
        temp = fit_temperature(logits[tr], y_true[tr])
        fold_temps.append(temp)
        tr_cal_logits = logits[tr] / temp
        va_cal_logits = logits[va] / temp
        nested_cal_probs[va] = softmax(va_cal_logits, axis=1)

        bias = fit_logit_bias_coordinate_ascent(
            tr_cal_logits, y_true[tr], l2_reg=l2_reg
        )
        fold_biases.append(bias)
        nested_bias_preds[va] = np.argmax(va_cal_logits + bias[None, :], axis=1)

    nested_bias_bacc = float(balanced_accuracy_score(y_true, nested_bias_preds))
    mean_temp = float(np.mean(fold_temps))
    mean_bias = np.mean(fold_biases, axis=0)

    # Evaluate fold-wise damped Sinkhorn (simulating test-set batch marginal alignment)
    sinkhorn_results = {}
    for damp in sinkhorn_damping_grid:
        sh_preds = np.zeros_like(y_true)
        for f in unique_folds:
            va = folds == f
            p_va = apply_damped_sinkhorn(nested_cal_probs[va], damping=damp)
            sh_preds[va] = np.argmax(p_va, axis=1)
        sinkhorn_results[f"damping_{damp:.2f}"] = round(
            float(balanced_accuracy_score(y_true, sh_preds)), 5
        )

    # Prior-shift stress test for Sinkhorn (subsample skewed classes on OOF)
    rng = np.random.default_rng(42)
    skew_weights = np.linspace(0.4, 1.6, oof_probs.shape[1])
    skew_idx = []
    for c in range(oof_probs.shape[1]):
        c_idx = np.where(y_true == c)[0]
        take = max(20, int(len(c_idx) * min(1.0, skew_weights[c] / 1.6)))
        skew_idx.extend(rng.choice(c_idx, size=take, replace=False).tolist())
    skew_idx = np.array(skew_idx)
    skew_stress = {}
    for damp in sinkhorn_damping_grid:
        p_sk = apply_damped_sinkhorn(nested_cal_probs[skew_idx], damping=damp)
        skew_stress[f"damping_{damp:.2f}"] = round(
            float(balanced_accuracy_score(y_true[skew_idx], np.argmax(p_sk, axis=1))), 5
        )

    return {
        "raw_oof_bacc": round(raw_bacc, 5),
        "nested_temp_bias_bacc": round(nested_bias_bacc, 5),
        "delta_nested_bias": round(nested_bias_bacc - raw_bacc, 5),
        "mean_temperature": round(mean_temp, 4),
        "mean_logit_bias": [round(float(x), 4) for x in mean_bias],
        "sinkhorn_uniform_oof": sinkhorn_results,
        "sinkhorn_skewed_stress": skew_stress,
        "use_bias_postprocess": bool(nested_bias_bacc > raw_bacc + 0.0005),
    }
