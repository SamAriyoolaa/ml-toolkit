import numpy as np
import pandas as pd
import pytest

from mltoolkit import eda
from mltoolkit.plotting import plot_importance


@pytest.fixture
def frame():
    rng = np.random.default_rng(3)
    n = 500
    x = rng.normal(size=n)
    df = pd.DataFrame({
        "x": x,
        "x_copy": x * 2 + rng.normal(scale=0.01, size=n),   # nearly collinear with x
        "noise": rng.normal(size=n),
        "city": rng.choice(["Ibadan", "Lagos", "Abuja"], size=n),
    })
    df.loc[:9, "noise"] = np.nan
    df.loc[10, ["x", "x_copy"]] = [50.0, 100.0]              # one clear outlier, collinearity kept
    y = pd.Series((x > 0).astype(int), name="target")
    return df, y


def test_summary_statistics_reports_missing_share(frame):
    df, _ = frame
    out = eda.summary_statistics(df)
    assert "city" not in out.index
    assert out.loc["noise", "missing_pct"] == pytest.approx(2.0)


def test_missing_report_lists_only_columns_with_gaps(frame):
    df, _ = frame
    out = eda.missing_report(df)
    assert list(out.index) == ["noise"]
    assert out.loc["noise", "missing"] == 10


def test_iqr_outliers_catch_the_planted_value(frame):
    df, _ = frame
    out = eda.iqr_outlier_report(df, ["x", "noise"])
    assert out.loc["x", "n_outliers"] >= 1


def test_high_correlation_pairs_and_vif_flag_collinearity(frame):
    df, _ = frame
    pairs = eda.high_correlation_pairs(df, ["x", "x_copy", "noise"], threshold=0.9)
    assert {"x", "x_copy"} == set(pairs.iloc[0][["feature_a", "feature_b"]])
    pytest.importorskip("statsmodels")
    vif = eda.compute_vif(df, ["x", "x_copy", "noise"])
    assert vif.loc["x_copy", "flag"] == "high (>10)"
    assert vif.loc["noise", "flag"] == "ok"


def test_mutual_information_ranks_the_informative_feature_first(frame):
    df, y = frame
    mi = eda.mutual_information(df, y)
    assert mi.index[0] in {"x", "x_copy"}
    assert "city" in mi.index


def test_plots_are_written(frame, tmp_path):
    df, y = frame
    assert eda.plot_boxplots(df, ["x", "noise"], tmp_path / "box.png").is_file()
    assert eda.plot_class_distribution(y, tmp_path / "cls.png", "classes").is_file()
    assert eda.plot_target_distribution(df["x"].abs(), tmp_path / "target.png", "x").is_file()
    assert eda.plot_correlation_heatmap(df, ["x", "x_copy", "noise"], tmp_path / "corr.png").is_file()
    imp = pd.Series({"x": 0.6, "noise": 0.1, "x_copy": 0.3})
    assert plot_importance(imp, tmp_path / "imp.png", "importance").is_file()
