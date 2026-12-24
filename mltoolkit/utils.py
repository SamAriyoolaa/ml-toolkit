"""Seeding, logging, JSON and artifact I/O with clear errors, and XGBoost-safe feature names."""
from __future__ import annotations

import json
import logging
import os
import random
from pathlib import Path
from typing import Any

import joblib
import numpy as np


def set_seed(seed: int) -> None:
    """Fix every random number generator the project uses."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)


def get_logger(name: str = "project") -> logging.Logger:
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter("%(asctime)s | %(levelname)s | %(message)s", "%H:%M:%S"))
        logger.addHandler(handler)
        logger.setLevel(logging.INFO)
    return logger


def ensure_dir(path: str | Path) -> Path:
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    return path


def _to_jsonable(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_jsonable(v) for v in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return None if np.isnan(obj) else float(obj)
    if isinstance(obj, np.ndarray):
        return _to_jsonable(obj.tolist())
    if isinstance(obj, float) and np.isnan(obj):
        return None
    return obj


def save_json(obj: Any, path: str | Path) -> None:
    path = Path(path)
    ensure_dir(path.parent)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(_to_jsonable(obj), fh, indent=2)


def load_json(path: str | Path) -> Any:
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"JSON file not found: {path}")
    try:
        with open(path, encoding="utf-8") as fh:
            return json.load(fh)
    except json.JSONDecodeError as exc:
        raise ValueError(f"File {path} is not valid JSON: {exc}") from exc


def save_artifact(obj: Any, path: str | Path) -> None:
    path = Path(path)
    ensure_dir(path.parent)
    joblib.dump(obj, path, compress=3)


def load_artifact(path: str | Path, train_command: str = "python -m src.train") -> Any:
    """Load a joblib artifact, failing with an actionable message."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(
            f"Model file not found: {path}. Train the model first with `{train_command}`."
        )
    try:
        return joblib.load(path)
    except Exception as exc:  # corrupted or incompatible pickle
        raise RuntimeError(
            f"Could not load model from {path}: {exc}. Re-train with the pinned requirements."
        ) from exc


def sanitize_name(name: str) -> str:
    """Make a feature name safe for XGBoost (which rejects '[', ']' and '<')."""
    out = str(name)
    for bad, good in (("[", "("), ("]", ")"), ("<", "lt "), (">", "gt "), (",", ";")):
        out = out.replace(bad, good)
    return out.strip()


def onehot_name_combiner(feature: str, category: Any) -> str:
    """Picklable OneHotEncoder name combiner producing XGBoost-safe names."""
    return sanitize_name(f"{feature}={category}")
