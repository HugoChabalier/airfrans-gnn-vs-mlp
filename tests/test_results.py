"""The published tables must match the per-simulation predictions stored in results/."""
import pandas as pd
import pytest

from common import RESULTS_DIR
from report import MODELS, TASKS, load_runs, scalar_metrics
from seeds import seed_table


def test_summary_matches_predictions():
    runs = load_runs()
    published = pd.read_csv(RESULTS_DIR / "report" / "summary_scalars.csv", index_col=[0, 1])
    assert set(runs) == {(t, m) for t in TASKS for m in MODELS}
    for key, df in runs.items():
        for metric, value in scalar_metrics(df).items():
            assert published.loc[key, metric] == pytest.approx(value, rel=1e-6), (key, metric)


def test_seed_table_averages_over_seeds(tmp_path):
    def write(name, error):
        cd = pd.Series([0.01, 0.02, 0.03])
        pd.DataFrame({"name": list("abc"), "cd_true": cd, "cd_pred": cd + error,
                      "cl_true": cd, "cl_pred": cd}).to_csv(tmp_path / name, index=False)

    write("mlp_full_test.csv", 0.001)
    write("mlp_full_seed1_test.csv", 0.003)
    row = seed_table(tmp_path).loc[("full", "MLP")]
    assert row["seeds"] == 2
    assert row["CD MAE mean"] == pytest.approx(0.002)
    assert row["CD MAE std"] == pytest.approx(0.001414, rel=1e-3)
