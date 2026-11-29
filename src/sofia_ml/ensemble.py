"""Out-of-fold ensembling and nested-CV stacking utilities."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize
from sklearn.linear_model import RidgeCV
from sklearn.metrics import r2_score

from sofia_ml.config import CVConfig
from sofia_ml.validation import CVResult, iter_stratified_splits


@dataclass(frozen=True)
class BlendResult:
    """Structured output of an OOF-optimized convex ensemble blend."""

    model_names: tuple[str, ...]
    weights: tuple[float, ...]
    oof_predictions: np.ndarray
    test_predictions: np.ndarray | None
    oof_r2: float
    nested_cv_r2: float


def fit_convex_weights(oof_matrix: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Solve for non-negative weights summing to 1 that minimize MSE (maximize R2)."""
    n_models = oof_matrix.shape[1]
    init_weights = np.full(n_models, 1.0 / n_models)

    def loss(weights: np.ndarray) -> float:
        preds = oof_matrix @ weights
        return float(np.mean((y - preds) ** 2))

    result = minimize(
        loss,
        init_weights,
        method="SLSQP",
        bounds=[(0.0, 1.0)] * n_models,
        constraints={"type": "eq", "fun": lambda w: float(np.sum(w) - 1.0)},
    )
    weights = np.clip(result.x, 0.0, 1.0)
    return weights / np.sum(weights)


def optimize_convex_blend(
    results: list[CVResult],
    y: np.ndarray,
    cv_config: CVConfig | None = None,
) -> BlendResult:
    """Compute an OOF convex blend and verify it via out-of-fold nested CV."""
    resolved_cv = cv_config or CVConfig()
    names = tuple(res.experiment_name for res in results)
    oof_matrix = np.column_stack([res.oof_predictions for res in results])
    y_arr = np.asarray(y, dtype=float)

    # Nested evaluation of blend weights to prevent meta-overfitting.
    nested_oof = np.zeros_like(y_arr)
    nested_counts = np.zeros_like(y_arr)
    for tr_idx, val_idx in iter_stratified_splits(y_arr, resolved_cv):
        fold_w = fit_convex_weights(oof_matrix[tr_idx], y_arr[tr_idx])
        nested_oof[val_idx] += oof_matrix[val_idx] @ fold_w
        nested_counts[val_idx] += 1.0
    nested_preds = nested_oof / nested_counts
    nested_r2 = float(r2_score(y_arr, nested_preds))

    full_weights = fit_convex_weights(oof_matrix, y_arr)
    oof_preds = oof_matrix @ full_weights
    oof_r2 = float(r2_score(y_arr, oof_preds))

    test_preds: np.ndarray | None = None
    if all(res.test_predictions is not None for res in results):
        test_matrix = np.column_stack([res.test_predictions for res in results])  # type: ignore[arg-type]
        test_preds = test_matrix @ full_weights

    return BlendResult(
        model_names=names,
        weights=tuple(round(float(w), 6) for w in full_weights),
        oof_predictions=oof_preds,
        test_predictions=test_preds,
        oof_r2=oof_r2,
        nested_cv_r2=nested_r2,
    )


def evaluate_ridge_stack(
    results: list[CVResult],
    y: np.ndarray,
    cv_config: CVConfig | None = None,
) -> tuple[float, np.ndarray, np.ndarray | None, RidgeCV]:
    """Fit a regularized Ridge meta-learner evaluated via nested CV."""
    resolved_cv = cv_config or CVConfig()
    oof_matrix = np.column_stack([res.oof_predictions for res in results])
    y_arr = np.asarray(y, dtype=float)

    nested_oof = np.zeros_like(y_arr)
    nested_counts = np.zeros_like(y_arr)
    alphas = np.logspace(-2, 4, 25)
    for tr_idx, val_idx in iter_stratified_splits(y_arr, resolved_cv):
        meta = RidgeCV(alphas=alphas)
        meta.fit(oof_matrix[tr_idx], y_arr[tr_idx])
        nested_oof[val_idx] += meta.predict(oof_matrix[val_idx])
        nested_counts[val_idx] += 1.0

    nested_preds = nested_oof / nested_counts
    nested_r2 = float(r2_score(y_arr, nested_preds))

    final_meta = RidgeCV(alphas=alphas).fit(oof_matrix, y_arr)
    test_preds: np.ndarray | None = None
    if all(res.test_predictions is not None for res in results):
        test_matrix = np.column_stack([res.test_predictions for res in results])  # type: ignore[arg-type]
        test_preds = final_meta.predict(test_matrix)

    return nested_r2, nested_preds, test_preds, final_meta
