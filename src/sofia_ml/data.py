"""Data loading and schema validation utilities."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from sofia_ml.config import FEATURE_COLUMNS, ID_COLUMN, TARGET_COLUMN, ProjectPaths


@dataclass(frozen=True)
class DatasetBundle:
    """Validated training, test, and sample submission tables."""

    train_df: pd.DataFrame
    test_df: pd.DataFrame
    sample_submission: pd.DataFrame
    feature_names: tuple[str, ...] = FEATURE_COLUMNS

    @property
    def X_train(self) -> pd.DataFrame:
        return self.train_df.loc[:, list(self.feature_names)].copy()

    @property
    def y_train(self) -> pd.Series:
        return self.train_df[TARGET_COLUMN].copy()

    @property
    def X_test(self) -> pd.DataFrame:
        return self.test_df.loc[:, list(self.feature_names)].copy()

    @property
    def train_ids(self) -> np.ndarray:
        return self.train_df[ID_COLUMN].to_numpy()

    @property
    def test_ids(self) -> np.ndarray:
        return self.test_df[ID_COLUMN].to_numpy()


def _validate_columns(df: pd.DataFrame, expected: list[str], name: str) -> None:
    missing = [col for col in expected if col not in df.columns]
    if missing:
        raise ValueError(f"{name} is missing expected columns: {missing}")


def load_dataset(paths: ProjectPaths | None = None) -> DatasetBundle:
    """Load competition CSV files and validate their schemas and IDs."""
    resolved_paths = paths or ProjectPaths.discover()

    for label, path in (
        ("train", resolved_paths.train_path),
        ("test", resolved_paths.test_path),
        ("sample submission", resolved_paths.sample_submission_path),
    ):
        if not path.is_file():
            raise FileNotFoundError(f"Expected {label} file not found at {path}")

    train_df = pd.read_csv(resolved_paths.train_path)
    test_df = pd.read_csv(resolved_paths.test_path)
    sample_sub = pd.read_csv(resolved_paths.sample_submission_path)

    expected_train = [ID_COLUMN, *FEATURE_COLUMNS, TARGET_COLUMN]
    expected_test = [ID_COLUMN, *FEATURE_COLUMNS]
    expected_sub = [ID_COLUMN, TARGET_COLUMN]

    _validate_columns(train_df, expected_train, "train_df")
    _validate_columns(test_df, expected_test, "test_df")
    _validate_columns(sample_sub, expected_sub, "sample_submission")

    if not np.array_equal(test_df[ID_COLUMN].to_numpy(), sample_sub[ID_COLUMN].to_numpy()):
        raise ValueError("Test IDs do not match sample submission ID order.")

    if train_df[TARGET_COLUMN].isna().any():
        raise ValueError("Training target contains NaN values.")

    return DatasetBundle(
        train_df=train_df,
        test_df=test_df,
        sample_submission=sample_sub,
    )
