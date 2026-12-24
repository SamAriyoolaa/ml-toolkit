"""Exploratory data analysis helpers shared by the notebook and the reports.

Every function returns a DataFrame (for tables) or saves a figure (for plots) so the
same analysis can be reproduced from the notebook or from a script.
"""
from __future__ import annotations

from pathlib import Path
from typing import Iterable

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.feature_selection import mutual_info_classif, mutual_info_regression

from .plotting import save_figure as _save


def summary_statistics(df: pd.DataFrame, columns: Iterable[str] | None = None) -> pd.DataFrame:
    """Mean, median, std, quartiles, skew and missing share for numeric columns."""
    cols = list(columns) if columns is not None else df.select_dtypes("number").columns.tolist()
    num = df[cols].apply(pd.to_numeric, errors="coerce")
    out = pd.DataFrame(
        {
            "count": num.count(),
            "mean": num.mean(),
            "median": num.median(),
            "std": num.std(),
            "min": num.min(),
            "q1": num.quantile(0.25),
            "q3": num.quantile(0.75),
            "max": num.max(),
            "skew": num.skew(),
            "missing_pct": num.isna().mean() * 100,
        }
    )
    return out.round(3)


def missing_report(df: pd.DataFrame) -> pd.DataFrame:
    """Count and share of missing values per column, worst first (only columns with gaps)."""
    miss = df.isna().sum()
    out = pd.DataFrame({"missing": miss, "missing_pct": (miss / len(df) * 100).round(2)})
    return out[out["missing"] > 0].sort_values("missing", ascending=False)


def iqr_outlier_report(df: pd.DataFrame, columns: Iterable[str], k: float = 1.5) -> pd.DataFrame:
    """Tukey fences: share of values outside [Q1 - k*IQR, Q3 + k*IQR] per column."""
    rows = []
    for col in columns:
        s = pd.to_numeric(df[col], errors="coerce").dropna()
        if s.empty:
            continue
        q1, q3 = s.quantile([0.25, 0.75])
        iqr = q3 - q1
        lo, hi = q1 - k * iqr, q3 + k * iqr
        n_out = int(((s < lo) | (s > hi)).sum())
        rows.append({"feature": col, "lower_fence": lo, "upper_fence": hi,
                     "n_outliers": n_out, "outlier_pct": round(100 * n_out / len(s), 2)})
    return pd.DataFrame(rows).set_index("feature").sort_values("outlier_pct", ascending=False)


def plot_boxplots(df: pd.DataFrame, columns: list[str], path: str | Path, ncols: int = 4) -> Path:
    nrows = int(np.ceil(len(columns) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(4 * ncols, 2.6 * nrows))
    axes = np.atleast_1d(axes).ravel()
    for ax, col in zip(axes, columns):
        sns.boxplot(x=pd.to_numeric(df[col], errors="coerce"), ax=ax, color="#8fb3d9", fliersize=1.5)
        ax.set_title(col, fontsize=9)
        ax.set_xlabel("")
    for ax in axes[len(columns):]:
        ax.axis("off")
    fig.suptitle("Box plots (points beyond the whiskers are IQR outliers)", fontsize=11)
    fig.tight_layout()
    return _save(fig, path)


def plot_class_distribution(y: pd.Series, path: str | Path, title: str) -> Path:
    counts = y.value_counts().sort_index()
    fig, ax = plt.subplots(figsize=(5, 3.2))
    bars = ax.bar(counts.index.astype(str), counts.values, color=["#8fb3d9", "#d98f8f"][: len(counts)])
    for b, v in zip(bars, counts.values):
        ax.text(b.get_x() + b.get_width() / 2, v, f"{v:,}\n({v / counts.sum():.2%})", ha="center", va="bottom", fontsize=8)
    ax.set_title(title)
    ax.set_ylabel("rows")
    ax.margins(y=0.25)
    fig.tight_layout()
    return _save(fig, path)


def plot_target_distribution(y: pd.Series, path: str | Path, title: str) -> Path:
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.4))
    sns.histplot(y, bins=50, ax=axes[0], color="#8fb3d9")
    axes[0].set_title(f"{title} (raw)")
    sns.histplot(np.log1p(y), bins=50, ax=axes[1], color="#9fd98f")
    axes[1].set_title(f"{title} (log1p)")
    fig.tight_layout()
    return _save(fig, path)


def plot_correlation_heatmap(df: pd.DataFrame, columns: list[str], path: str | Path, title: str = "Correlation (Spearman)") -> Path:
    corr = df[columns].apply(pd.to_numeric, errors="coerce").corr(method="spearman")
    size = max(6, 0.45 * len(columns))
    fig, ax = plt.subplots(figsize=(size, size * 0.85))
    sns.heatmap(corr, cmap="RdBu_r", center=0, vmin=-1, vmax=1, ax=ax, square=True,
                cbar_kws={"shrink": 0.7}, annot=len(columns) <= 14, fmt=".2f", annot_kws={"size": 7})
    ax.set_title(title)
    fig.tight_layout()
    return _save(fig, path)


def high_correlation_pairs(df: pd.DataFrame, columns: list[str], threshold: float = 0.8) -> pd.DataFrame:
    corr = df[columns].apply(pd.to_numeric, errors="coerce").corr(method="spearman")
    pairs = []
    for i, a in enumerate(columns):
        for b in columns[i + 1:]:
            r = corr.loc[a, b]
            if pd.notna(r) and abs(r) >= threshold:
                pairs.append({"feature_a": a, "feature_b": b, "spearman_r": round(float(r), 3)})
    return pd.DataFrame(pairs, columns=["feature_a", "feature_b", "spearman_r"])


def compute_vif(df: pd.DataFrame, columns: list[str], max_rows: int = 20000, random_state: int = 42) -> pd.DataFrame:
    """Variance inflation factor on median-imputed numeric columns (constant columns dropped).

    VIF > 10 is the usual flag for problematic multicollinearity; VIF 5-10 is moderate.
    """
    from statsmodels.stats.outliers_influence import variance_inflation_factor
    from statsmodels.tools.tools import add_constant

    X = df[columns].apply(pd.to_numeric, errors="coerce")
    if len(X) > max_rows:
        X = X.sample(max_rows, random_state=random_state)
    X = X.fillna(X.median())
    X = X.loc[:, X.std() > 0]
    Xc = add_constant(X, has_constant="add").to_numpy(dtype=float)
    vifs = [variance_inflation_factor(Xc, i + 1) for i in range(X.shape[1])]
    out = pd.DataFrame({"feature": X.columns, "vif": np.round(vifs, 2)}).sort_values("vif", ascending=False)
    out["flag"] = np.select([out["vif"] > 10, out["vif"] > 5], ["high (>10)", "moderate (5-10)"], "ok")
    return out.set_index("feature")


def mutual_information(X: pd.DataFrame, y: pd.Series, task: str = "classification",
                       random_state: int = 42, max_rows: int = 30000) -> pd.DataFrame:
    """Mutual information between each (encoded) raw feature and the target."""
    X = X.copy()
    if len(X) > max_rows:
        idx = X.sample(max_rows, random_state=random_state).index
        X, y = X.loc[idx], y.loc[idx]
    discrete = []
    for col in X.columns:
        if not pd.api.types.is_numeric_dtype(X[col]) or pd.api.types.is_bool_dtype(X[col]):
            X[col] = X[col].astype("category").cat.codes
            discrete.append(True)
        else:
            X[col] = pd.to_numeric(X[col], errors="coerce")
            X[col] = X[col].fillna(X[col].median())
            discrete.append(False)
    fn = mutual_info_classif if task == "classification" else mutual_info_regression
    mi = fn(X.to_numpy(dtype=float), np.asarray(y), discrete_features=np.array(discrete), random_state=random_state)
    return pd.DataFrame({"feature": X.columns, "mutual_info": np.round(mi, 4)}).sort_values(
        "mutual_info", ascending=False).set_index("feature")
