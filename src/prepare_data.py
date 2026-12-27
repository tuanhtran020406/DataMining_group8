"""Convert the two S6E11 CSV files into the inputs shared by local experiments."""

from pathlib import Path

import numpy as np
import polars as pl
from sklearn.model_selection import StratifiedKFold

import validation_suite as vs


def prepare(data_dir: Path) -> None:
    train = pl.read_csv(data_dir / "train.csv")
    test = pl.read_csv(data_dir / "test.csv")
    if len(train) != vs.NTR or len(test) != vs.NTE:
        raise ValueError(f"Expected {vs.NTR} train rows and {vs.NTE} test rows.")
    if "id" not in test or len(test.columns) != 25 or set(train.columns) != set(test.columns) | {"is_fraud"}:
        raise ValueError("Expected id, 24 shared features and a train-only is_fraud label.")
    for frame, start in ((train, 0), (test, vs.TEST_ID_START)):
        if not np.array_equal(frame["id"].to_numpy(), np.arange(start, start + len(frame))):
            raise ValueError(f"Expected consecutive IDs starting at {start} in CSV order.")

    y = train["is_fraud"].to_numpy()
    if not np.isin(y, [0, 1]).all() or y.sum() != vs.N_POSITIVES:
        raise ValueError("Unexpected labels or fraud count in train.csv.")

    splitter = StratifiedKFold(vs.N_OUTER_FOLDS, shuffle=True, random_state=vs.CANONICAL_SEED)
    folds = np.empty(len(y), dtype=np.int8)
    for number, (_, valid) in enumerate(splitter.split(np.zeros(len(y)), y)):
        folds[valid] = number

    train.write_parquet(data_dir / "train.parquet")
    test.write_parquet(data_dir / "test.parquet")
    pl.DataFrame({"id": train["id"], "fold_5": folds}).write_parquet(data_dir / "folds.parquet")
    report = vs.verify_folds(data_dir / "folds.parquet", data_dir / "train.parquet")
    print(f"Verified {report['n_rows']} training rows. Positives per fold: {report['fold_positives']}")


if __name__ == "__main__":
    prepare(vs.DEFAULT_DATA_DIR)
