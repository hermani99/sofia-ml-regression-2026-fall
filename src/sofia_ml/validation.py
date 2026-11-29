"""Leak-free cross-validation engine and experiment tracking."""

from __future__ import annotations

import csv
import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, clone
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import StratifiedKFold

from sofia_ml.config import CVConfig

EstimatorFactory = Callable[[], BaseEstimator]


@dataclass(frozen=True)
class CVResult:
    """Structured results from cross-validating a regression estimator."""

    experiment_name: str
    model_family: str
    oof_predictions: np.ndarray
    test_predictions: np.ndarray | None
    oof_r2: float
    oof_rmse: float
    fold_r2_scores: tuple[float, ...]
    fold_r2_mean: float
    fold_r2_std: float
    runtime_seconds: float
    notes: str = ""

    def summary_dict(self) -> dict[str, Any]:
        return {
            "timestamp_utc": datetime.now(UTC).isoformat(timespec="seconds"),
            "experiment_name": self.experiment_name,
            "model_family": self.model_family,
            "oof_r2": round(self.oof_r2, 6),
            "fold_r2_mean": round(self.fold_r2_mean, 6),
            "fold_r2_std": round(self.fold_r2_std, 6),
            "oof_rmse": round(self.oof_rmse, 6),
            "runtime_seconds": round(self.runtime_seconds, 2),
            "notes": self.notes,
        }


def make_target_bins(y: np.ndarray | pd.Series, n_bins: int) -> np.ndarray:
    """Create quantile bins for continuous regression targets to stratify folds."""
    y_arr = np.asarray(y, dtype=float)
    effective_bins = max(2, min(n_bins, len(y_arr) // 20))
    return np.asarray(
        pd.qcut(y_arr, q=effective_bins, labels=False, duplicates="drop"),
        dtype=int,
    )


def iter_stratified_splits(
    y: np.ndarray | pd.Series,
    cv_config: CVConfig,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Generate deterministic (repeat x fold) train/validation index splits."""
    bins = make_target_bins(y, cv_config.n_target_bins)
    dummy_x = np.zeros(len(bins))
    splits: list[tuple[np.ndarray, np.ndarray]] = []
    for repeat_idx in range(cv_config.n_repeats):
        splitter = StratifiedKFold(
            n_splits=cv_config.n_splits,
            shuffle=True,
            random_state=cv_config.random_state + repeat_idx * 1009,
        )
        for train_idx, val_idx in splitter.split(dummy_x, bins):
            splits.append((train_idx, val_idx))
    return splits


def evaluate_estimator(
    estimator: BaseEstimator | EstimatorFactory,
    X: pd.DataFrame,
    y: pd.Series | np.ndarray,
    *,
    experiment_name: str,
    model_family: str,
    cv_config: CVConfig | None = None,
    X_test: pd.DataFrame | None = None,
    notes: str = "",
) -> CVResult:
    """Fit and evaluate an estimator strictly within CV folds with zero leakage."""
    start_time = time.perf_counter()
    resolved_cv = cv_config or CVConfig()
    y_arr = np.asarray(y, dtype=float)
    n_samples = len(y_arr)
    splits = iter_stratified_splits(y_arr, resolved_cv)

    oof_sum = np.zeros(n_samples, dtype=float)
    oof_counts = np.zeros(n_samples, dtype=float)
    test_sum = np.zeros(len(X_test), dtype=float) if X_test is not None else None
    fold_scores: list[float] = []

    for train_idx, val_idx in splits:
        model = estimator() if callable(estimator) else clone(estimator)
        X_tr, y_tr = X.iloc[train_idx], y_arr[train_idx]
        X_val, y_val = X.iloc[val_idx], y_arr[val_idx]

        model.fit(X_tr, y_tr)
        val_pred = np.asarray(model.predict(X_val), dtype=float)

        oof_sum[val_idx] += val_pred
        oof_counts[val_idx] += 1.0
        fold_scores.append(float(r2_score(y_val, val_pred)))

        if X_test is not None and test_sum is not None:
            test_sum += np.asarray(model.predict(X_test), dtype=float)

    if np.any(oof_counts == 0):
        raise RuntimeError("Some training rows were never assigned to a validation fold.")

    oof_preds = oof_sum / oof_counts
    test_preds = (test_sum / len(splits)) if test_sum is not None else None
    runtime = time.perf_counter() - start_time

    return CVResult(
        experiment_name=experiment_name,
        model_family=model_family,
        oof_predictions=oof_preds,
        test_predictions=test_preds,
        oof_r2=float(r2_score(y_arr, oof_preds)),
        oof_rmse=float(np.sqrt(mean_squared_error(y_arr, oof_preds))),
        fold_r2_scores=tuple(fold_scores),
        fold_r2_mean=float(np.mean(fold_scores)),
        fold_r2_std=float(np.std(fold_scores)),
        runtime_seconds=runtime,
        notes=notes,
    )


class ExperimentLogger:
    """Append-only CSV logger for structured experiment tracking."""

    FIELDNAMES: tuple[str, ...] = (
        "timestamp_utc",
        "experiment_name",
        "model_family",
        "oof_r2",
        "fold_r2_mean",
        "fold_r2_std",
        "oof_rmse",
        "runtime_seconds",
        "notes",
    )

    def __init__(self, log_path: Path) -> None:
        self.log_path = log_path
        self.log_path.parent.mkdir(parents=True, exist_ok=True)

    def log(self, result: CVResult) -> None:
        file_exists = self.log_path.is_file() and self.log_path.stat().st_size > 0
        with self.log_path.open("a", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=self.FIELDNAMES)
            if not file_exists:
                writer.writeheader()
            writer.writerow(result.summary_dict())

    def load_frame(self) -> pd.DataFrame:
        if not self.log_path.is_file():
            return pd.DataFrame(columns=list(self.FIELDNAMES))
        return pd.read_csv(self.log_path)
