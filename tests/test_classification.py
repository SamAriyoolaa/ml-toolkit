import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold

from mltoolkit.classification import (
    choose_threshold,
    classification_metrics,
    expected_cost,
    plot_confusion_matrices,
    plot_learning_curve,
    plot_roc_pr,
    plot_threshold_tradeoff,
    report_text,
)


@pytest.fixture
def scores():
    rng = np.random.default_rng(0)
    y = (rng.random(4000) < 0.1).astype(int)
    p = np.clip(rng.normal(0.3 + 0.4 * y, 0.15), 0, 1)
    return y, p


def test_metrics_perfect_classifier():
    m = classification_metrics([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9], threshold=0.5)
    for key in ("accuracy", "precision", "recall", "f1", "f2", "roc_auc", "pr_auc"):
        assert m[key] == pytest.approx(1.0)


def test_metrics_single_class_gives_nan_auc():
    m = classification_metrics([0, 0, 0], [0.1, 0.2, 0.3])
    assert np.isnan(m["roc_auc"]) and np.isnan(m["pr_auc"])


def test_expected_cost_counts_errors():
    y = np.array([0, 0, 1, 1])
    p = np.array([0.9, 0.1, 0.2, 0.8])        # one false alarm, one miss
    assert expected_cost(y, p, 0.5, cost_fp=10, cost_fn=100) == 110


def test_cost_threshold_matches_brute_force(scores):
    y, p = scores
    t = choose_threshold(y, p, ("cost", 10, 150))
    brute = min(np.unique(p), key=lambda g: expected_cost(y, p, g, 10, 150))
    assert expected_cost(y, p, t, 10, 150) == expected_cost(y, p, brute, 10, 150)


def test_cost_threshold_flags_nothing_when_alarms_too_expensive():
    y = np.array([0] * 99 + [1])
    p = np.linspace(0, 1, 100)[::-1]           # the only positive has the lowest score
    t = choose_threshold(y, p, ("cost", 1000, 1))
    assert (p >= t).sum() == 0


@pytest.mark.parametrize("objective", ["f1", "f2"])
def test_f_score_threshold_is_best_on_grid(scores, objective):
    y, p = scores
    beta = 1 if objective == "f1" else 2
    t = choose_threshold(y, p, objective)

    def fbeta(th):
        m = classification_metrics(y, p, th)
        return m["f1"] if beta == 1 else m["f2"]

    best_on_grid = max(fbeta(g) for g in np.linspace(0.01, 0.99, 99))
    assert fbeta(t) >= best_on_grid - 1e-9


def test_min_recall_threshold_meets_recall(scores):
    y, p = scores
    t = choose_threshold(y, p, ("min_recall", 0.9))
    assert classification_metrics(y, p, t)["recall"] >= 0.9


def test_fixed_and_unknown_objectives(scores):
    y, p = scores
    assert choose_threshold(y, p, ("fixed", 0.42)) == 0.42
    with pytest.raises(ValueError, match="Unknown threshold objective"):
        choose_threshold(y, p, "accuracy")


def test_report_text_uses_target_names(scores):
    y, p = scores
    text = report_text(y, p, 0.5, target_names=("stays", "churns"))
    assert "stays" in text and "churns" in text


def test_plots_are_written(scores, tmp_path):
    y, p = scores
    results = {"model A": (y, p, 0.5)}
    assert plot_confusion_matrices(results, tmp_path / "cm.png").is_file()
    assert plot_roc_pr(results, tmp_path / "roc_pr.png", prevalence=y.mean()).is_file()
    assert plot_threshold_tradeoff(y, p, 0.5, tmp_path / "thr.png", "trade-off").is_file()


def test_learning_curve_returns_table(scores, tmp_path):
    y, p = scores
    X = pd.DataFrame({"score": p, "noise": np.random.default_rng(1).random(len(p))})
    path, table = plot_learning_curve(LogisticRegression(), X, y, StratifiedKFold(3), "average_precision",
                                      tmp_path / "lc.png", "LR")
    assert path.is_file()
    assert {"train_size", "train_mean", "val_mean"} <= set(table.columns)
