"""Offline latency & memory dry-run benchmark simulating Kaggle's 4,000-passage hidden test set."""

from __future__ import annotations

import json
import time
from pathlib import Path
import numpy as np
import pandas as pd

from src.config import ARTIFACTS_DIR, DATA_DIR
from src.stylometry import StylometryExtractor, to_function_word_skeleton


def run_4000_row_timing_benchmark() -> dict:
    train = pd.read_csv(DATA_DIR / "train.csv")
    reps = (4000 // len(train)) + 1
    sim_texts = (train["text"].astype(str).tolist() * reps)[:4000]

    t0 = time.perf_counter()
    sty = StylometryExtractor().fit(sim_texts[:100])
    X_sty = sty.transform(sim_texts)
    t_sty = time.perf_counter() - t0

    t1 = time.perf_counter()
    skels = [to_function_word_skeleton(t) for t in sim_texts]
    t_skel = time.perf_counter() - t1

    report = {
        "simulated_test_rows": len(sim_texts),
        "stylometry_feature_count": int(X_sty.shape[1]),
        "stylometry_extract_sec": round(t_sty, 2),
        "skeleton_transform_sec": round(t_skel, 2),
        "total_cpu_feature_sec": round(t_sty + t_skel, 2),
        "kaggle_9h_limit_sec": 32400,
        "headroom_pct": round((1.0 - (t_sty + t_skel) / 32400.0) * 100.0, 3),
        "sample_skeleton_len": len(skels[0]),
    }
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    (ARTIFACTS_DIR / "offline_timing_benchmark.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    return report


if __name__ == "__main__":
    print(json.dumps(run_4000_row_timing_benchmark(), indent=2))
