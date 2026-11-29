"""Diagnostic script to uncover exact nonlinear, interaction, and sparse polynomial structure."""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LassoCV, RidgeCV
from sklearn.metrics import r2_score
from sklearn.model_selection import KFold
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

from sofia_ml.config import DEFAULT_RANDOM_SEED, ProjectPaths
from sofia_ml.data import load_dataset

logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
logger = logging.getLogger(__name__)


def inspect_polynomial_terms(X: pd.DataFrame, y: np.ndarray, degree: int) -> None:
    """Fit standardized LassoCV on polynomial features and print strongest terms."""
    imp = SimpleImputer(strategy="median")
    X_imp = imp.fit_transform(X)
    scaler = StandardScaler()
    X_std = scaler.fit_transform(X_imp)

    poly = PolynomialFeatures(degree=degree, include_bias=False)
    X_poly = poly.fit_transform(X_std)
    names = poly.get_feature_names_out(list(X.columns))

    # Re-standardize polynomial features so coefficients reflect standardized effect sizes
    poly_scaler = StandardScaler()
    X_poly_std = poly_scaler.fit_transform(X_poly)

    kf = KFold(n_splits=5, shuffle=True, random_state=DEFAULT_RANDOM_SEED)
    oof = np.zeros_like(y, dtype=float)
    for tr_idx, val_idx in kf.split(X_poly_std):
        model = LassoCV(cv=5, random_state=DEFAULT_RANDOM_SEED, max_iter=5000, n_jobs=-1)
        model.fit(X_poly_std[tr_idx], y[tr_idx])
        oof[val_idx] = model.predict(X_poly_std[val_idx])

    cv_r2 = float(r2_score(y, oof))
    full_model = LassoCV(cv=5, random_state=DEFAULT_RANDOM_SEED, max_iter=5000, n_jobs=-1).fit(
        X_poly_std, y
    )
    coefs = pd.Series(full_model.coef_, index=names)
    nonzero = coefs[coefs.abs() > 1e-6].reindex(coefs.abs().sort_values(ascending=False).index)
    nonzero = nonzero.dropna()

    logger.info(
        "\n=== Degree-%d Polynomial LassoCV (%d terms) | 5-Fold OOF R2 = %.5f | Nonzero = %d ===",
        degree,
        X_poly.shape[1],
        cv_r2,
        len(nonzero),
    )
    for term, val in nonzero.head(25).items():
        logger.info("  %-18s : %+9.4f", term, val)


def inspect_missingness_signal(X: pd.DataFrame, y: np.ndarray) -> None:
    """Test whether missingness indicators or row NaN counts correlate with target."""
    nan_count = X.isna().sum(axis=1).to_numpy()
    corr_count = float(np.corrcoef(nan_count, y)[0, 1])
    logger.info("\n=== Missingness Diagnostics ===")
    logger.info(
        "Row NaN count distribution: %s", pd.Series(nan_count).value_counts().sort_index().to_dict()
    )
    logger.info("Corr(row_nan_count, target) = %+.4f", corr_count)
    top_miss = []
    for col in X.columns:
        ind = X[col].isna().astype(float).to_numpy()
        if ind.sum() > 0:
            c = float(np.corrcoef(ind, y)[0, 1])
            top_miss.append((col, int(ind.sum()), c))
    top_miss.sort(key=lambda t: abs(t[2]), reverse=True)
    for col, cnt, c in top_miss[:5]:
        logger.info("  isna(%-3s): count=%2d, corr_with_target=%+.4f", col, cnt, c)


def inspect_feature_level_interactions(X: pd.DataFrame, y: np.ndarray) -> None:
    """Check raw-scale linear + quadratic + interaction OLS on complete rows."""
    complete_mask = ~X.isna().any(axis=1)
    Xc = X.loc[complete_mask]
    yc = y[complete_mask]
    logger.info(
        "\nComplete rows (zero NaNs): %d / %d (%.1f%%)", len(Xc), len(X), 100 * len(Xc) / len(X)
    )

    # Also test unscaled polynomial Lasso on complete rows
    poly = PolynomialFeatures(degree=2, include_bias=False)
    Xp = poly.fit_transform(Xc.to_numpy())
    poly.get_feature_names_out(list(X.columns))
    scaler = StandardScaler()
    Xp_std = scaler.fit_transform(Xp)
    kf = KFold(n_splits=5, shuffle=True, random_state=DEFAULT_RANDOM_SEED)
    oof = np.zeros_like(yc)
    for tr_idx, val_idx in kf.split(Xp_std):
        m = RidgeCV(alphas=[0.1, 1.0, 10.0, 100.0, 500.0]).fit(Xp_std[tr_idx], yc[tr_idx])
        oof[val_idx] = m.predict(Xp_std[val_idx])
    logger.info("Complete-rows Degree-2 RidgeCV 5-Fold R2 = %.5f", r2_score(yc, oof))


def main() -> None:
    paths = ProjectPaths.discover()
    bundle = load_dataset(paths)
    X = bundle.X_train
    y = bundle.y_train.to_numpy(dtype=float)

    inspect_missingness_signal(X, y)
    inspect_feature_level_interactions(X, y)
    inspect_polynomial_terms(X, y, degree=2)
    inspect_polynomial_terms(X, y, degree=3)


if __name__ == "__main__":
    main()
