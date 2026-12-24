import json

import numpy as np
import pytest

from mltoolkit.utils import (
    ensure_dir,
    load_artifact,
    load_json,
    onehot_name_combiner,
    sanitize_name,
    save_artifact,
    save_json,
    set_seed,
)


def test_sanitize_name_removes_characters_xgboost_rejects():
    out = sanitize_name(" income[<50k], >2 ")
    for bad in "[]<>,":
        assert bad not in out
    assert out == "income(lt 50k); gt 2"


def test_onehot_name_combiner_is_xgboost_safe():
    assert onehot_name_combiner("grade", "A<1") == "grade=Alt 1"


def test_save_json_converts_numpy_types_and_nan(tmp_path):
    path = tmp_path / "nested" / "out.json"
    save_json({"a": np.int64(3), "b": np.float32(0.5), "c": np.array([1, 2]), "d": float("nan")}, path)
    assert json.loads(path.read_text()) == {"a": 3, "b": 0.5, "c": [1, 2], "d": None}
    assert load_json(path)["a"] == 3


def test_load_json_errors_are_clear(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_json(tmp_path / "missing.json")
    bad = tmp_path / "bad.json"
    bad.write_text("{not json")
    with pytest.raises(ValueError, match="not valid JSON"):
        load_json(bad)


def test_artifact_round_trip(tmp_path):
    path = tmp_path / "models" / "m.joblib"
    save_artifact({"threshold": 0.3, "weights": np.arange(3)}, path)
    bundle = load_artifact(path)
    assert bundle["threshold"] == 0.3
    assert bundle["weights"].tolist() == [0, 1, 2]


def test_load_artifact_missing_file_names_the_train_command(tmp_path):
    with pytest.raises(FileNotFoundError, match="python -m src.train"):
        load_artifact(tmp_path / "none.joblib")
    with pytest.raises(FileNotFoundError, match="make train"):
        load_artifact(tmp_path / "none.joblib", train_command="make train")


def test_load_artifact_corrupt_file(tmp_path):
    path = tmp_path / "broken.joblib"
    path.write_bytes(b"not a pickle")
    with pytest.raises(RuntimeError, match="Could not load model"):
        load_artifact(path)


def test_set_seed_makes_numpy_repeatable():
    set_seed(7)
    a = np.random.rand(3)
    set_seed(7)
    assert np.allclose(a, np.random.rand(3))


def test_ensure_dir_creates_nested_folders(tmp_path):
    target = ensure_dir(tmp_path / "a" / "b")
    assert target.is_dir()
