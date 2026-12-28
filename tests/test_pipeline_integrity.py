"""Unit tests verifying anti-leakage CV, LEACE mathematical erasure, stylometry, and submission checks."""

from __future__ import annotations

import tempfile
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from src.config import ARTIFACTS_DIR, DATA_DIR, OFFICIAL_MODELS
from src.leace import LEACEPromptEraser
from src.postprocess import apply_damped_sinkhorn, fit_temperature, probs_to_logits
from src.stylometry import StylometryExtractor, to_function_word_skeleton
from src.validate_submission import validate_submission


def test_zero_prompt_leakage():
    folds = pd.read_parquet(ARTIFACTS_DIR / "folds.parquet")
    assert len(folds) == 2699
    assert folds["fold"].nunique() == 5
    for i in range(5):
        for j in range(i + 1, 5):
            pi = set(folds.loc[folds["fold"] == i, "prompt_id"])
            pj = set(folds.loc[folds["fold"] == j, "prompt_id"])
            assert pi.isdisjoint(pj), f"Prompt overlap between fold {i} and {j}"
    print("[PASS] test_zero_prompt_leakage")


def test_leace_erases_linear_prompt_signal():
    rng = np.random.default_rng(0)
    n_prompts = 6
    n_per = 40
    prompts = np.repeat(np.arange(n_prompts), n_per)
    # Create synthetic features with strong linear prompt shift + orthogonal class signal
    prompt_vecs = rng.normal(0, 3.0, size=(n_prompts, 16))
    X = prompt_vecs[prompts] + rng.normal(0, 0.5, size=(len(prompts), 16))

    acc_before = LogisticRegression(max_iter=500).fit(X, prompts).score(X, prompts)
    X_erased = LEACEPromptEraser(reg=1e-4, strength=1.0).fit_transform(X, prompts)
    acc_after = LogisticRegression(max_iter=500).fit(X_erased, prompts).score(X_erased, prompts)

    assert acc_before > 0.95, f"Expected strong initial prompt signal, got {acc_before}"
    assert acc_after < 0.28, f"LEACE failed to erase linear prompt signal: {acc_after}"
    print(f"[PASS] test_leace_erases_linear_prompt_signal (prompt acc: {acc_before:.3f} -> {acc_after:.3f})")


def test_stylometry_preserves_unicode_forensics():
    t_claude_46 = "It is simple \u2014 don't ignore it; it's clear."
    t_gpt_sol = "It is simple\u2014don\u2019t ignore \u201cthis\u201d; it\u2019s clear."
    ext = StylometryExtractor().fit([t_claude_46, t_gpt_sol])
    X = ext.transform([t_claude_46, t_gpt_sol])
    names = ext.get_feature_names_out()
    idx = {n: i for i, n in enumerate(names)}

    assert X[0, idx["has_em_spaced"]] == 1.0
    assert X[1, idx["has_em_spaced"]] == 0.0
    assert X[1, idx["has_em_unspaced"]] == 1.0
    assert X[0, idx["has_curly_apos"]] == 0.0
    assert X[1, idx["has_curly_apos"]] == 1.0
    assert X[1, idx["has_curly_dbl"]] == 1.0

    sk0 = to_function_word_skeleton(t_claude_46)
    sk1 = to_function_word_skeleton(t_gpt_sol)
    assert "SPACED_EMDASH" in sk0
    assert "UNSPACED_EMDASH" in sk1
    print("[PASS] test_stylometry_preserves_unicode_forensics")


def test_submission_validator_catches_invalid():
    test = pd.read_csv(DATA_DIR / "test.csv")
    with tempfile.TemporaryDirectory() as tmp:
        good = Path(tmp) / "submission.parquet"
        pd.DataFrame({"id": test["id"], "model": OFFICIAL_MODELS[0]}).to_parquet(good, index=False)
        res = validate_submission(good)
        assert res["status"] == "PASS"

        bad_label = Path(tmp) / "bad.parquet"
        pd.DataFrame({"id": test["id"], "model": "not-a-real-llm"}).to_parquet(bad_label, index=False)
        try:
            validate_submission(bad_label)
            raise AssertionError("Should have rejected invalid model label")
        except ValueError:
            pass
    print("[PASS] test_submission_validator_catches_invalid")


def test_sinkhorn_and_temperature():
    rng = np.random.default_rng(7)
    logits = rng.normal(0, 1.5, size=(180, 18))
    logits[:, 0] += 1.2  # induce severe class-0 prediction skew
    ex = np.exp(logits - logits.max(axis=1, keepdims=True))
    probs = ex / ex.sum(axis=1, keepdims=True)
    raw_std = float(np.std(probs.sum(axis=0)))
    balanced = apply_damped_sinkhorn(probs, damping=0.5, n_iters=20)
    bal_std = float(np.std(balanced.sum(axis=0)))
    assert bal_std < raw_std * 0.25, f"Sinkhorn did not balance marginals: {raw_std} -> {bal_std}"
    y = np.argmax(probs, axis=1)
    t = fit_temperature(probs_to_logits(probs), y)
    assert 0.2 <= t <= 5.0
    print(f"[PASS] test_sinkhorn_and_temperature (col-sum std: {raw_std:.2f} -> {bal_std:.2f}, T={t:.2f})")


if __name__ == "__main__":
    test_zero_prompt_leakage()
    test_leace_erases_linear_prompt_signal()
    test_stylometry_preserves_unicode_forensics()
    test_submission_validator_catches_invalid()
    test_sinkhorn_and_temperature()
    print("ALL 5 INTEGRITY TESTS PASSED!")
