"""Figure helpers shared by the EDA, classification and regression modules."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from .utils import ensure_dir


def save_figure(fig: plt.Figure, path: str | Path) -> Path:
    """Save a figure at 130 dpi, creating the folder if needed, and close it."""
    path = Path(path)
    ensure_dir(path.parent)
    fig.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_importance(importance: pd.Series, path: str | Path, title: str, top: int = 20) -> Path:
    """Horizontal bar chart of the `top` largest values of a feature-importance series."""
    imp = importance.sort_values(ascending=True).tail(top)
    fig, ax = plt.subplots(figsize=(7, 0.32 * len(imp) + 1.2))
    ax.barh(imp.index.astype(str), imp.values, color="#8fb3d9")
    ax.set_title(title)
    fig.tight_layout()
    return save_figure(fig, path)
