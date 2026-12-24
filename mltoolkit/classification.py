"""Classification metrics, decision-threshold selection and evaluation plots."""
from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    fbeta_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import learning_curve

from .plotting import plot_importance, save_figure as _save  # noqa: F401  (plot_importance re-exported)


def classification_metrics(y_true: Sequence[int], proba: Sequence[float], threshold: float = 0.5) -> dict[str, float]:
    """Threshold-dependent and threshold-free metrics for a binary classifier."""
    y_true = np.asarray(y_true).astype(int)
    proba = np.asarray(proba, dtype=float)
    pred = (proba >= threshold).astype(int)
    return {
        "threshold": float(threshold),
        "accuracy": accuracy_score(y_true, pred),
        "balanced_accuracy": balanced_accuracy_score(y_true, pred),
        "precision": precision_score(y_true, pred, zero_division=0),
        "recall": recall_score(y_true, pred, zero_division=0),
        "f1": f1_score(y_true, pred, zero_division=0),
        "f2": fbeta_score(y_true, pred, beta=2, zero_division=0),
        "roc_auc": roc_auc_score(y_true, proba) if len(np.unique(y_true)) > 1 else float("nan"),
        "pr_auc": average_precision_score(y_true, proba) if len(np.unique(y_true)) > 1 else float("nan"),
    }


def expected_cost(y_true: Sequence[int], proba: Sequence[float], threshold: float,
                  cost_fp: float, cost_fn: float) -> float:
    y_true = np.asarray(y_true).astype(int)
    pred = (np.asarray(proba) >= threshold).astype(int)
    fp = int(((pred == 1) & (y_true == 0)).sum())
    fn = int(((pred == 0) & (y_true == 1)).sum())
    return fp * cost_fp + fn * cost_fn


def choose_threshold(y_true: Sequence[int], proba: Sequence[float], objective: Any) -> float:
    """Pick the decision threshold on out-of-fold training predictions.

    objective:
      "f1" / "f2"                      maximise F1 / F2
      ("min_recall", r)                highest precision among thresholds with recall >= r
      ("cost", cost_fp, cost_fn)       minimise expected misclassification cost
      ("fixed", t)                     use t as given
    """
    y_true = np.asarray(y_true).astype(int)
    proba = np.asarray(proba, dtype=float)
    if isinstance(objective, tuple) and objective[0] == "fixed":
        return float(objective[1])
    precision, recall, thresholds = precision_recall_curve(y_true, proba)
    precision, recall = precision[:-1], recall[:-1]  # align with thresholds
    if objective in ("f1", "f2"):
        beta2 = 1.0 if objective == "f1" else 4.0
        denom = beta2 * precision + recall
        score = np.divide((1 + beta2) * precision * recall, denom, out=np.zeros_like(denom), where=denom > 0)
        return float(thresholds[int(np.argmax(score))])
    if isinstance(objective, tuple) and objective[0] == "min_recall":
        ok = recall >= objective[1]
        if not ok.any():
            return float(thresholds[0])
        idx = np.where(ok)[0]
        return float(thresholds[idx[np.argmax(precision[idx])]])
    if isinstance(objective, tuple) and objective[0] == "cost":
        # Evaluate every distinct score as a cut-off (exact, and fine-grained even when positives
        # are 0.1% of rows): TP = recall * P, FP = TP / precision - TP, FN = P - TP.
        _, cfp, cfn = objective
        positives = y_true.sum()
        tp = recall * positives
        fp = np.divide(tp, precision, out=np.zeros_like(tp), where=precision > 0) - tp
        costs = fp * cfp + (positives - tp) * cfn
        best = int(np.argmin(costs))
        if positives * cfn <= costs[best]:          # flagging nothing is cheaper
            return float(np.nextafter(proba.max(), np.inf))
        return float(thresholds[best])
    raise ValueError(f"Unknown threshold objective: {objective!r}")


def report_text(y_true, proba, threshold: float, target_names=("negative", "positive")) -> str:
    pred = (np.asarray(proba) >= threshold).astype(int)
    return classification_report(y_true, pred, target_names=list(target_names), digits=3, zero_division=0)


# ----------------------------------------------------------------------------- plots
def plot_confusion_matrices(results: dict[str, tuple], path: str | Path, labels=("0", "1")) -> Path:
    """results: {model_name: (y_true, proba, threshold)}"""
    n = len(results)
    fig, axes = plt.subplots(1, n, figsize=(3.4 * n, 3.3))
    axes = np.atleast_1d(axes)
    for ax, (name, (y, p, t)) in zip(axes, results.items()):
        cm = confusion_matrix(y, (np.asarray(p) >= t).astype(int), labels=[0, 1])
        ConfusionMatrixDisplay(cm, display_labels=list(labels)).plot(ax=ax, colorbar=False, values_format=",d")
        ax.set_title(f"{name}\n(threshold {t:.3f})", fontsize=9)
    fig.tight_layout()
    return _save(fig, path)


def plot_roc_pr(results: dict[str, tuple], path: str | Path, prevalence: float | None = None) -> Path:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.4))
    for name, (y, p, _) in results.items():
        fpr, tpr, _ = roc_curve(y, p)
        ax1.plot(fpr, tpr, label=f"{name} (AUC {roc_auc_score(y, p):.3f})")
        prec, rec, _ = precision_recall_curve(y, p)
        ax2.plot(rec, prec, label=f"{name} (AP {average_precision_score(y, p):.3f})")
    ax1.plot([0, 1], [0, 1], "k--", lw=0.8)
    ax1.set(xlabel="False positive rate", ylabel="True positive rate", title="ROC curve (test set)")
    if prevalence is not None:
        ax2.axhline(prevalence, color="k", ls="--", lw=0.8, label=f"no-skill ({prevalence:.3f})")
    ax2.set(xlabel="Recall", ylabel="Precision", title="Precision-recall curve (test set)")
    ax1.legend(fontsize=8, loc="lower right")
    ax2.legend(fontsize=8, loc="upper right")
    fig.tight_layout()
    return _save(fig, path)


def plot_threshold_tradeoff(y_true, proba, chosen: float, path: str | Path, title: str) -> Path:
    precision, recall, thresholds = precision_recall_curve(y_true, proba)
    f1 = np.divide(2 * precision * recall, precision + recall, out=np.zeros_like(precision), where=(precision + recall) > 0)
    fig, ax = plt.subplots(figsize=(6.5, 3.8))
    ax.plot(thresholds, precision[:-1], label="precision")
    ax.plot(thresholds, recall[:-1], label="recall")
    ax.plot(thresholds, f1[:-1], label="F1")
    ax.axvline(chosen, color="k", ls="--", lw=0.9, label=f"chosen threshold {chosen:.3f}")
    ax.set(xlabel="decision threshold", ylabel="score", title=title)
    ax.legend(fontsize=8)
    fig.tight_layout()
    return _save(fig, path)


def plot_learning_curve(estimator, X, y, cv, scoring: str, path: str | Path, title: str,
                        train_sizes=np.linspace(0.1, 1.0, 5), n_jobs: int = 1) -> tuple[Path, pd.DataFrame]:
    sizes, train_scores, val_scores = learning_curve(
        estimator, X, y, cv=cv, scoring=scoring, train_sizes=train_sizes, n_jobs=n_jobs, error_score="raise"
    )
    table = pd.DataFrame({
        "train_size": sizes,
        "train_mean": train_scores.mean(1), "train_std": train_scores.std(1),
        "val_mean": val_scores.mean(1), "val_std": val_scores.std(1),
    })
    fig, ax = plt.subplots(figsize=(6.2, 3.9))
    for col, lab in (("train", "training"), ("val", "cross-validation")):
        ax.plot(sizes, table[f"{col}_mean"], "o-", label=lab)
        ax.fill_between(sizes, table[f"{col}_mean"] - table[f"{col}_std"], table[f"{col}_mean"] + table[f"{col}_std"], alpha=0.15)
    ax.set(xlabel="training rows", ylabel=scoring, title=title)
    ax.legend()
    fig.tight_layout()
    return _save(fig, path), table.round(4)
