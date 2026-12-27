"""Exercise CSV preparation on a small, deterministic stand-in for S6E11."""

import numpy as np
import polars as pl
import pytest

import validation_suite as vs
from prepare_data import prepare


@pytest.fixture
def sample_data(tmp_path, monkeypatch):
    for key, value in {"NTR": 100, "NTE": 20, "TEST_ID_START": 100, "N_POSITIVES": 10}.items():
        monkeypatch.setattr(vs, key, value)
    features = pl.DataFrame({"id": range(120), **{f"x{i}": range(120) for i in range(24)}})
    train = features.head(100).with_columns(pl.Series("is_fraud", [0] * 90 + [1] * 10))
    train.write_csv(tmp_path / "train.csv")
    features.tail(20).write_csv(tmp_path / "test.csv")
    return tmp_path


def test_prepare_preserves_ids_and_stratifies(sample_data):
    prepare(sample_data)
    folds = pl.read_parquet(sample_data / "folds.parquet")
    np.testing.assert_array_equal(folds["id"], np.arange(100))
    np.testing.assert_array_equal(np.bincount(folds["fold_5"]), [20] * 5)
    np.testing.assert_array_equal(np.bincount(folds["fold_5"].tail(10)), [2] * 5)
    np.testing.assert_array_equal(pl.read_parquet(sample_data / "test.parquet")["id"], np.arange(100, 120))


def test_prepare_rejects_reordered_ids(sample_data):
    path = sample_data / "test.csv"
    pl.read_csv(path).reverse().write_csv(path)
    with pytest.raises(ValueError, match="consecutive IDs"):
        prepare(sample_data)
    assert not (sample_data / "folds.parquet").exists()
