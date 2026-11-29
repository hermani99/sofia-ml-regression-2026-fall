"""Model factory registry for diverse regression families.

All estimators operate inside scikit-learn Pipelines so imputation, scaling,
and feature transforms are always fit strictly within each CV training fold.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

from catboost import CatBoostRegressor
from lightgbm import LGBMRegressor
from sklearn.base import BaseEstimator
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.kernel_ridge import KernelRidge
from sklearn.linear_model import HuberRegressor, RidgeCV
from sklearn.neighbors import KNeighborsRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    PolynomialFeatures,
    QuantileTransformer,
    RobustScaler,
    SplineTransformer,
    StandardScaler,
)
from sklearn.svm import SVR
from xgboost import XGBRegressor

from sofia_ml.config import DEFAULT_RANDOM_SEED


@dataclass(frozen=True)
class ModelSpec:
    """Metadata and factory callable for a benchmark or candidate model."""

    name: str
    family: str
    description: str
    factory: Callable[[], BaseEstimator]


def build_benchmark_specs(seed: int = DEFAULT_RANDOM_SEED) -> list[ModelSpec]:
    """Return a clean, diverse suite of baseline and nonlinear regression models."""
    return [
        ModelSpec(
            name="knn_weighted",
            family="knn",
            description="Distance-weighted k-NN Regression (k=25, Lecture 6)",
            factory=lambda: Pipeline(
                [
                    ("imputer", SimpleImputer(strategy="median")),
                    ("scaler", StandardScaler()),
                    ("model", KNeighborsRegressor(n_neighbors=25, weights="distance")),
                ]
            ),
        ),
        ModelSpec(
            name="ridge_raw_baseline",
            family="linear",
            description="Median impute + StandardScaler + RidgeCV (linear floor)",
            factory=lambda: Pipeline(
                [
                    ("imputer", SimpleImputer(strategy="median")),
                    ("scaler", StandardScaler()),
                    ("model", RidgeCV(alphas=[0.1, 1.0, 10.0, 100.0, 500.0])),
                ]
            ),
        ),
        ModelSpec(
            name="huber_linear",
            family="linear",
            description="Robust linear regression (outlier sensitivity diagnostic)",
            factory=lambda: Pipeline(
                [
                    ("imputer", SimpleImputer(strategy="median")),
                    ("scaler", RobustScaler()),
                    ("model", HuberRegressor(max_iter=1000, alpha=1.0)),
                ]
            ),
        ),
        ModelSpec(
            name="poly2_ridge",
            family="polynomial",
            description="Degree-2 polynomial interactions + RidgeCV",
            factory=lambda: Pipeline(
                [
                    ("imputer", SimpleImputer(strategy="median")),
                    ("scaler", StandardScaler()),
                    ("poly", PolynomialFeatures(degree=2, include_bias=False)),
                    ("model", RidgeCV(alphas=[1.0, 10.0, 50.0, 100.0, 500.0, 2000.0])),
                ]
            ),
        ),
        ModelSpec(
            name="spline_ridge",
            family="spline",
            description="Cubic B-spline basis expansion + RidgeCV (additive nonlinear)",
            factory=lambda: Pipeline(
                [
                    ("imputer", SimpleImputer(strategy="median")),
                    ("scaler", StandardScaler()),
                    ("spline", SplineTransformer(n_knots=6, degree=3, include_bias=False)),
                    ("model", RidgeCV(alphas=[0.1, 1.0, 10.0, 100.0, 500.0])),
                ]
            ),
        ),
        ModelSpec(
            name="svr_rbf",
            family="kernel",
            description="RBF Support Vector Regressor (smooth nonlinear manifold)",
            factory=lambda: Pipeline(
                [
                    ("imputer", SimpleImputer(strategy="median")),
                    ("scaler", StandardScaler()),
                    ("model", SVR(kernel="rbf", C=50.0, epsilon=5.0)),
                ]
            ),
        ),
        ModelSpec(
            name="kernel_ridge_rbf",
            family="kernel",
            description="RBF Kernel Ridge Regression (L2-optimal smooth kernel)",
            factory=lambda: Pipeline(
                [
                    ("imputer", SimpleImputer(strategy="median")),
                    ("scaler", StandardScaler()),
                    ("model", KernelRidge(kernel="rbf", alpha=0.5, gamma=0.02)),
                ]
            ),
        ),
        ModelSpec(
            name="kernel_ridge_poly3",
            family="kernel",
            description="Degree-3 Polynomial Kernel Ridge Regression",
            factory=lambda: Pipeline(
                [
                    ("imputer", SimpleImputer(strategy="median")),
                    ("scaler", StandardScaler()),
                    ("model", KernelRidge(kernel="poly", degree=3, alpha=10.0, coef0=1.0)),
                ]
            ),
        ),
        ModelSpec(
            name="extratrees_default",
            family="forest",
            description="ExtraTreesRegressor (500 trees)",
            factory=lambda: Pipeline(
                [
                    ("imputer", SimpleImputer(strategy="median")),
                    (
                        "model",
                        ExtraTreesRegressor(
                            n_estimators=500,
                            min_samples_leaf=2,
                            random_state=seed,
                            n_jobs=-1,
                        ),
                    ),
                ]
            ),
        ),
        ModelSpec(
            name="hist_gbdt_default",
            family="gbdt",
            description="Scikit-Learn HistGradientBoosting (native NaN handling)",
            factory=lambda: HistGradientBoostingRegressor(
                max_iter=500,
                learning_rate=0.04,
                max_leaf_nodes=31,
                min_samples_leaf=20,
                l2_regularization=1.0,
                random_state=seed,
            ),
        ),
        ModelSpec(
            name="lightgbm_default",
            family="gbdt",
            description="LightGBM Regressor (native NaN handling)",
            factory=lambda: LGBMRegressor(
                n_estimators=700,
                learning_rate=0.03,
                num_leaves=31,
                subsample=0.8,
                subsample_freq=1,
                colsample_bytree=0.8,
                reg_lambda=2.0,
                random_state=seed,
                verbose=-1,
                n_jobs=-1,
            ),
        ),
        ModelSpec(
            name="xgboost_default",
            family="gbdt",
            description="XGBoost Regressor (native NaN handling)",
            factory=lambda: XGBRegressor(
                n_estimators=700,
                learning_rate=0.03,
                max_depth=5,
                subsample=0.8,
                colsample_bytree=0.8,
                reg_lambda=2.0,
                random_state=seed,
                n_jobs=-1,
                tree_method="hist",
            ),
        ),
        ModelSpec(
            name="catboost_default",
            family="gbdt",
            description="CatBoost Regressor (symmetric oblivious trees, native NaN)",
            factory=lambda: CatBoostRegressor(
                iterations=1200,
                learning_rate=0.04,
                depth=6,
                l2_leaf_reg=3.0,
                random_seed=seed,
                verbose=False,
            ),
        ),
        ModelSpec(
            name="mlp_quantile",
            family="neural",
            description="Quantile-normal MLP Regressor with early stopping",
            factory=lambda: Pipeline(
                [
                    ("imputer", SimpleImputer(strategy="median")),
                    (
                        "scaler",
                        QuantileTransformer(
                            output_distribution="normal",
                            n_quantiles=500,
                            random_state=seed,
                        ),
                    ),
                    (
                        "model",
                        MLPRegressor(
                            hidden_layer_sizes=(128, 64),
                            activation="relu",
                            alpha=1e-2,
                            learning_rate_init=3e-3,
                            max_iter=500,
                            early_stopping=True,
                            n_iter_no_change=25,
                            random_state=seed,
                        ),
                    ),
                ]
            ),
        ),
    ]
