"""Mean and standard deviation of the test metrics over all training seeds that have results.

Seed 0 is stored as <model>_<task>_test.csv, seed N as <model>_<task>_seedN_test.csv.

Usage:  python seeds.py
"""
import pandas as pd

from common import RESULTS_DIR
from report import MODELS, TASKS, scalar_metrics


def seed_table(results_dir=RESULTS_DIR):
    rows = {}
    for task in TASKS:
        for model in MODELS:
            stem = f"{model.lower()}_{task}"
            files = [f for f in [results_dir / f"{stem}_test.csv",
                                 *sorted(results_dir.glob(f"{stem}_seed*_test.csv"))] if f.exists()]
            if not files:
                continue
            m = pd.DataFrame([scalar_metrics(pd.read_csv(f)) for f in files])
            rows[task, model] = {"seeds": len(files)}
            for col in ("CD MAE", "CD Spearman", "CL MAE", "CL Spearman"):
                rows[task, model] |= {f"{col} mean": m[col].mean(), f"{col} std": m[col].std()}
    return pd.DataFrame(rows).T


if __name__ == "__main__":
    print(seed_table().to_string(float_format=lambda v: f"{v:.3g}"))
