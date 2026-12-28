"""Strict Kaggle submission.parquet schema and integrity validator."""

from __future__ import annotations

from pathlib import Path
import pandas as pd

from src.config import DATA_DIR, OFFICIAL_MODELS


def validate_submission(
    sub_path: Path | str,
    test_path: Path | str | None = None,
    sample_sub_path: Path | str | None = None,
) -> dict:
    """Validate submission.parquet against official Kaggle Code Competition constraints."""
    sub_path = Path(sub_path)
    test_path = Path(test_path) if test_path else DATA_DIR / "test.csv"
    sample_sub_path = (
        Path(sample_sub_path)
        if sample_sub_path
        else DATA_DIR / "sample_submission.parquet"
    )

    if not sub_path.exists():
        raise FileNotFoundError(f"Submission file not found: {sub_path}")
    if sub_path.suffix != ".parquet":
        raise ValueError(f"Submission must be a .parquet file, got: {sub_path.name}")

    sub = pd.read_parquet(sub_path)
    test = pd.read_csv(test_path)
    sample = pd.read_parquet(sample_sub_path)

    expected_cols = list(sample.columns)
    if list(sub.columns) != expected_cols:
        raise ValueError(
            f"Column mismatch: expected {expected_cols}, got {list(sub.columns)}"
        )

    if len(sub) != len(test):
        raise ValueError(
            f"Row count mismatch: expected {len(test)} (test.csv), got {len(sub)}"
        )

    if not (sub["id"].astype(str).values == test["id"].astype(str).values).all():
        raise ValueError("ID alignment mismatch between submission.parquet and test.csv")

    if sub["id"].duplicated().any():
        raise ValueError("Duplicate IDs detected in submission.parquet")

    null_counts = sub.isnull().sum().to_dict()
    if any(v > 0 for v in null_counts.values()):
        raise ValueError(f"Null values detected in submission.parquet: {null_counts}")

    invalid_labels = sorted(set(sub["model"].astype(str)) - set(OFFICIAL_MODELS))
    if invalid_labels:
        raise ValueError(f"Invalid predicted model labels: {invalid_labels}")

    return {
        "status": "PASS",
        "path": str(sub_path),
        "rows": int(len(sub)),
        "columns": list(sub.columns),
        "unique_predicted_models": int(sub["model"].nunique()),
        "prediction_counts": sub["model"].value_counts().to_dict(),
    }


if __name__ == "__main__":
    import argparse, json

    parser = argparse.ArgumentParser(description="Validate Kaggle submission.parquet")
    parser.add_argument("submission", type=str, help="Path to submission.parquet")
    args = parser.parse_args()
    report = validate_submission(args.submission)
    print(json.dumps(report, indent=2))
