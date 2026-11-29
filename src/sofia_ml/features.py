"""Domain-discovered structural feature engineering transformers.

All statistics (means, standard deviations, conditional expectations) are fit
strictly on training folds to guarantee zero validation leakage.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import norm
from sklearn.base import BaseEstimator, TransformerMixin

IDX_X0: int = 0
IDX_X6: int = 6
IDX_X11: int = 11
IDX_X17: int = 17


class StructuralFeatureTransformer(BaseEstimator, TransformerMixin):
    """Build leak-free structural features motivated by EDA and residual diagnostics.

    Generated feature blocks:
      1. Mean-imputed base features (x0..x19)
      2. Exact regime probability P(x17 + x11 >= 0 | observed x17, x11)
      3. Regime boundary margin (x17 + x11)
      4. Analytical conditional expectations E[x11^2 | x11] and E[log(|x6| + 0.5) | x6]
      5. Regime-interacted linear features: P(regime_1) * x_j
      6. Optional |x0| magnitude feature
    """

    def __init__(
        self,
        *,
        include_interactions: bool = True,
        include_abs_x0: bool = True,
        log6_shift: float = 0.5,
    ) -> None:
        self.include_interactions = include_interactions
        self.include_abs_x0 = include_abs_x0
        self.log6_shift = log6_shift

    def fit(
        self, X: pd.DataFrame | np.ndarray, y: np.ndarray | None = None
    ) -> StructuralFeatureTransformer:
        arr = np.asarray(X, dtype=float)
        self.n_features_in_ = arr.shape[1]
        self.means_: np.ndarray = np.nanmean(arr, axis=0)
        self.stds_: np.ndarray = np.nanstd(arr, axis=0)
        self.expected_x11_sq_: float = float(np.nanmean(arr[:, IDX_X11] ** 2))
        self.expected_log6_: float = float(
            np.nanmean(np.log(np.abs(arr[:, IDX_X6]) + self.log6_shift))
        )
        both_valid = (~np.isnan(arr[:, IDX_X17])) & (~np.isnan(arr[:, IDX_X11]))
        self.prior_regime1_: float = float(
            np.mean((arr[both_valid, IDX_X17] + arr[both_valid, IDX_X11]) >= 0.0)
        )
        return self

    def compute_regime1_probability(self, arr: np.ndarray) -> np.ndarray:
        """Return exact P(x17 + x11 >= 0 | observed x17, x11) under Gaussian marginals."""
        v17 = arr[:, IDX_X17]
        v11 = arr[:, IDX_X11]

        both = (~np.isnan(v17)) & (~np.isnan(v11))
        only17 = (~np.isnan(v17)) & np.isnan(v11)
        only11 = np.isnan(v17) & (~np.isnan(v11))
        neither = np.isnan(v17) & np.isnan(v11)

        prob1 = np.zeros(len(arr), dtype=float)
        prob1[both] = ((v17[both] + v11[both]) >= 0.0).astype(float)
        if np.any(only17):
            z17 = (-v17[only17] - self.means_[IDX_X11]) / self.stds_[IDX_X11]
            prob1[only17] = 1.0 - norm.cdf(z17)
        if np.any(only11):
            z11 = (-v11[only11] - self.means_[IDX_X17]) / self.stds_[IDX_X17]
            prob1[only11] = 1.0 - norm.cdf(z11)
        if np.any(neither):
            prob1[neither] = self.prior_regime1_
        return prob1

    def transform(self, X: pd.DataFrame | np.ndarray) -> np.ndarray:
        arr = np.asarray(X, dtype=float)
        X_imp = np.where(np.isnan(arr), self.means_, arr)
        prob1 = self.compute_regime1_probability(arr)

        v11 = arr[:, IDX_X11]
        v6 = arr[:, IDX_X6]
        x11_sq = np.where(np.isnan(v11), self.expected_x11_sq_, v11**2)
        log6 = np.where(
            np.isnan(v6),
            self.expected_log6_,
            np.log(np.abs(v6) + self.log6_shift),
        )
        margin = X_imp[:, IDX_X17] + X_imp[:, IDX_X11]

        blocks: list[np.ndarray] = [
            X_imp,
            prob1[:, None],
            margin[:, None],
            x11_sq[:, None],
            log6[:, None],
        ]
        if self.include_abs_x0:
            blocks.append(np.abs(X_imp[:, IDX_X0])[:, None])
        if self.include_interactions:
            blocks.append(X_imp * prob1[:, None])
        return np.hstack(blocks)
