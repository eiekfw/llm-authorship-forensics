"""Authentic EDA and leak-free 5-fold StratifiedGroupKFold split generation."""

from __future__ import annotations

import json
import re
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from src.config import (
    ARTIFACTS_DIR,
    DATA_DIR,
    FAMILY_ORDERED_MODELS,
    MODEL_TO_FAMILY,
    MODEL_TO_IDX,
    N_FOLDS,
    OFFICIAL_MODELS,
    SEED,
)


def compute_forensic_eda(train: pd.DataFrame) -> dict:
    """Compute authentic per-model typographic and structural statistics."""
    records = []
    for model in FAMILY_ORDERED_MODELS:
        sub = train.loc[train["model"] == model, "text"]
        words = sub.str.split().str.len()
        chars = sub.str.len()
        sents = sub.apply(lambda t: max(1, len(re.findall(r"[.!?]+(?:\s|$)", t))))
        per_100w = lambda series: float((series / words.clip(lower=1) * 100.0).mean())

        records.append(
            {
                "model": model,
                "family": MODEL_TO_FAMILY[model],
                "count": int(len(sub)),
                "word_mean": round(float(words.mean()), 2),
                "word_std": round(float(words.std()), 2),
                "char_mean": round(float(chars.mean()), 1),
                "avg_word_len": round(float((chars / words.clip(lower=1)).mean()), 3),
                "avg_sent_len": round(float((words / sents).mean()), 2),
                "newlines_mean": round(float(sub.str.count("\n").mean()), 3),
                "em_dash_per_100w": round(per_100w(sub.str.count("\u2014")), 3),
                "en_dash_per_100w": round(per_100w(sub.str.count("\u2013")), 3),
                "hyphen_per_100w": round(per_100w(sub.str.count("-")), 3),
                "semicolon_per_100w": round(per_100w(sub.str.count(";")), 3),
                "colon_per_100w": round(per_100w(sub.str.count(":")), 3),
                "parens_per_100w": round(per_100w(sub.str.count(r"\(")), 3),
                "bold_md_per_100w": round(per_100w(sub.str.count(r"\*\*")), 3),
                "italic_md_per_100w": round(
                    per_100w(sub.str.count(r"(?<!\*)\*(?!\*)")), 3
                ),
                "curly_quote_per_100w": round(
                    per_100w(sub.str.count("[\u201c\u201d\u2018\u2019]")), 3
                ),
                "straight_quote_per_100w": round(
                    per_100w(sub.str.count("[\"']")), 3
                ),
                "question_per_100w": round(per_100w(sub.str.count(r"\?")), 3),
                "exclam_per_100w": round(per_100w(sub.str.count("!")), 3),
            }
        )

    wc = train["text"].str.split().str.len()
    return {
        "n_train": int(len(train)),
        "n_prompts": int(train["prompt_id"].nunique()),
        "n_models": int(train["model"].nunique()),
        "duplicate_texts": int(train["text"].duplicated().sum()),
        "word_count_summary": {
            "min": int(wc.min()),
            "p25": round(float(wc.quantile(0.25)), 1),
            "median": round(float(wc.median()), 1),
            "mean": round(float(wc.mean()), 1),
            "p75": round(float(wc.quantile(0.75)), 1),
            "p99": round(float(wc.quantile(0.99)), 1),
            "max": int(wc.max()),
        },
        "model_profiles": records,
    }


def build_locked_splits(
    train_path: Path | None = None,
    out_dir: Path | None = None,
) -> tuple[pd.DataFrame, dict]:
    """Generate deterministic 5-fold StratifiedGroupKFold grouped strictly by prompt_id."""
    train_path = train_path or DATA_DIR / "train.csv"
    out_dir = out_dir or ARTIFACTS_DIR
    out_dir.mkdir(parents=True, exist_ok=True)

    train = pd.read_csv(train_path)
    assert set(train["model"].unique()) == set(OFFICIAL_MODELS), "Model label mismatch!"

    train["target"] = train["model"].map(MODEL_TO_IDX).astype(int)
    train["family"] = train["model"].map(MODEL_TO_FAMILY)
    train["fold"] = -1

    sgkf = StratifiedGroupKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
    for fold, (_, val_idx) in enumerate(
        sgkf.split(train, train["target"], groups=train["prompt_id"])
    ):
        train.loc[val_idx, "fold"] = fold

    assert (train["fold"] >= 0).all(), "Unassigned folds detected!"

    # Verify zero prompt leakage across folds
    fold_prompts = [
        set(train.loc[train["fold"] == f, "prompt_id"]) for f in range(N_FOLDS)
    ]
    for i in range(N_FOLDS):
        for j in range(i + 1, N_FOLDS):
            overlap = fold_prompts[i].intersection(fold_prompts[j])
            assert len(overlap) == 0, f"Prompt leakage between folds {i} and {j}!"

    folds_path = out_dir / "folds.parquet"
    train[["id", "prompt_id", "model", "family", "target", "fold"]].to_parquet(
        folds_path, index=False
    )

    eda = compute_forensic_eda(train)
    eda["fold_summary"] = [
        {
            "fold": int(f),
            "rows": int((train["fold"] == f).sum()),
            "prompts": int(train.loc[train["fold"] == f, "prompt_id"].nunique()),
            "min_class_count": int(
                train.loc[train["fold"] == f, "model"].value_counts().min()
            ),
            "max_class_count": int(
                train.loc[train["fold"] == f, "model"].value_counts().max()
            ),
        }
        for f in range(N_FOLDS)
    ]

    eda_path = out_dir / "eda_summary.json"
    eda_path.write_text(json.dumps(eda, indent=2), encoding="utf-8")
    return train, eda


if __name__ == "__main__":
    df, eda = build_locked_splits()
    print(f"Locked 5-fold StratifiedGroupKFold -> artifacts/folds.parquet ({len(df)} rows)")
    print("Fold summary:", json.dumps(eda["fold_summary"], indent=2))
    prof_df = pd.DataFrame(eda["model_profiles"])
    cols = [
        "model",
        "word_mean",
        "avg_sent_len",
        "newlines_mean",
        "em_dash_per_100w",
        "semicolon_per_100w",
        "colon_per_100w",
        "bold_md_per_100w",
        "curly_quote_per_100w",
        "straight_quote_per_100w",
    ]
    print("\n--- FORENSIC TYPOGRAPHY PROFILES (PER 100 WORDS) ---")
    print(prof_df[cols].to_string(index=False))
