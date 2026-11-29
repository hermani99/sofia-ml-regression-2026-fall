"""Exact Bayes-optimal piecewise linear + mixture corruption regressor.

Motivated directly by residual diagnostics on Sofia ML Regression 2026 Fall:
  1. ~87.3% of observations follow an exact piecewise linear process with
     residual noise sigma ~ 0.77, switching at the boundary (x17 + x11 >= 0).
  2. ~12.7% of observations include an additive corruption offset:
         delta(x11, x6) ~ alpha + beta1 * x11^2 + beta2 * log(|x6| + 0.5)
     with beta1 ~ -4.0 and beta2 ~ +4.42 (residual sigma ~ 0.69).
  3. ~10% of rows contain 1-3 MCAR missing feature values; exact conditional
     expectations (including truncated-normal corrections when x11 or x17 is
     missing) outperform naive median imputation under MSE / R2 loss.
"""

from __future__ import annotations

from typing import Literal

import numpy as np
import pandas as pd
from scipy.stats import norm
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.linear_model import LinearRegression, LogisticRegression, RANSACRegressor

from sofia_ml.features import IDX_X0, IDX_X6, IDX_X11, IDX_X17

CorruptionProbMode = Literal["constant", "abs_x0", "shrunk_x0"]


class PiecewiseBayesRegressor(BaseEstimator, RegressorMixin):
    """Two-regime linear model with Bayes missingness integration and mixture correction."""

    def __init__(
        self,
        *,
        ransac_threshold: float = 4.0,
        inlier_threshold: float = 3.5,
        separation_margin: float = 5.0,
        log6_shift: float = 0.5,
        corruption_prob_mode: CorruptionProbMode = "constant",
        prob_reg_c: float = 0.25,
        prob_shrinkage: float = 0.5,
        use_truncated_correction: bool = True,
        use_em_refinement: bool = False,
        em_iterations: int = 15,
        random_state: int = 42,
    ) -> None:
        self.ransac_threshold = ransac_threshold
        self.inlier_threshold = inlier_threshold
        self.separation_margin = separation_margin
        self.log6_shift = log6_shift
        self.corruption_prob_mode = corruption_prob_mode
        self.prob_reg_c = prob_reg_c
        self.prob_shrinkage = prob_shrinkage
        self.use_truncated_correction = use_truncated_correction
        self.use_em_refinement = use_em_refinement
        self.em_iterations = em_iterations
        self.random_state = random_state

    def _fit_regime_weights(
        self,
        X_complete: np.ndarray,
        y_complete: np.ndarray,
        regime1_mask: np.ndarray,
    ) -> tuple[LinearRegression, LinearRegression]:
        """Recover unbiased regime linear weights via RANSAC + clean-inlier OLS."""
        r0 = RANSACRegressor(
            LinearRegression(),
            residual_threshold=self.ransac_threshold,
            random_state=self.random_state,
        ).fit(X_complete[~regime1_mask], y_complete[~regime1_mask])
        r1 = RANSACRegressor(
            LinearRegression(),
            residual_threshold=self.ransac_threshold,
            random_state=self.random_state,
        ).fit(X_complete[regime1_mask], y_complete[regime1_mask])

        initial_pred = np.where(
            regime1_mask,
            r1.predict(X_complete),
            r0.predict(X_complete),
        )
        initial_res = y_complete - initial_pred

        clean0 = (~regime1_mask) & (np.abs(initial_res) < self.inlier_threshold)
        clean1 = regime1_mask & (np.abs(initial_res) < self.inlier_threshold)
        w0 = LinearRegression().fit(X_complete[clean0], y_complete[clean0])
        w1 = LinearRegression().fit(X_complete[clean1], y_complete[clean1])
        return w0, w1

    def _delta_features(self, x11_sq: np.ndarray, log6: np.ndarray) -> np.ndarray:
        return np.column_stack([x11_sq, log6])

    def _refine_via_em(
        self,
        Xc: np.ndarray,
        yc: np.ndarray,
        regime1_c: np.ndarray,
        phi_c: np.ndarray,
    ) -> None:
        """Jointly refine regime weights, corruption offset, and mixing rate via EM."""
        p_corrupt = self.base_corruption_prob_
        sigma = 0.72
        for _ in range(self.em_iterations):
            base_pred = np.where(regime1_c, self.reg1_.predict(Xc), self.reg0_.predict(Xc))
            delta_pred = self.delta_reg_.predict(phi_c)

            like_in = (1.0 - p_corrupt) * norm.pdf(yc - base_pred, loc=0.0, scale=sigma)
            like_out = p_corrupt * norm.pdf(yc - base_pred - delta_pred, loc=0.0, scale=sigma)
            gamma = like_out / (like_in + like_out + 1e-300)

            y_clean_expected = yc - gamma * delta_pred
            self.reg0_ = LinearRegression().fit(Xc[~regime1_c], y_clean_expected[~regime1_c])
            self.reg1_ = LinearRegression().fit(Xc[regime1_c], y_clean_expected[regime1_c])

            base_pred = np.where(regime1_c, self.reg1_.predict(Xc), self.reg0_.predict(Xc))
            self.delta_reg_ = LinearRegression().fit(
                phi_c,
                yc - base_pred,
                sample_weight=np.maximum(gamma, 1e-9),
            )
            delta_pred = self.delta_reg_.predict(phi_c)
            sq_err = (1.0 - gamma) * (yc - base_pred) ** 2 + gamma * (
                yc - base_pred - delta_pred
            ) ** 2
            sigma = float(np.sqrt(np.mean(sq_err)))
            p_corrupt = float(np.mean(gamma))

        self.base_corruption_prob_ = p_corrupt
        self.noise_std_ = sigma

    def fit(
        self,
        X: pd.DataFrame | np.ndarray,
        y: pd.Series | np.ndarray,
    ) -> PiecewiseBayesRegressor:
        arr = np.asarray(X, dtype=float)
        y_arr = np.asarray(y, dtype=float)

        # Estimate Gaussian marginal parameters across all observed entries.
        self.means_: np.ndarray = np.nanmean(arr, axis=0)
        self.stds_: np.ndarray = np.nanstd(arr, axis=0)
        self.expected_x11_sq_: float = float(np.nanmean(arr[:, IDX_X11] ** 2))
        self.expected_log6_: float = float(
            np.nanmean(np.log(np.abs(arr[:, IDX_X6]) + self.log6_shift))
        )

        complete_mask = ~np.isnan(arr).any(axis=1)
        Xc = arr[complete_mask]
        yc = y_arr[complete_mask]
        regime1_c = (Xc[:, IDX_X17] + Xc[:, IDX_X11]) >= 0.0
        self.prior_regime1_: float = float(np.mean(regime1_c))

        # Stage 1: Clean linear regimes.
        self.reg0_, self.reg1_ = self._fit_regime_weights(Xc, yc, regime1_c)

        # Stage 2: Exact corruption offset delta(x11, x6).
        base_c = np.where(regime1_c, self.reg1_.predict(Xc), self.reg0_.predict(Xc))
        res_c = yc - base_c
        clean_outliers = (np.abs(Xc[:, IDX_X11]) > 3.0) & (res_c < -10.0)
        x11_sq_c = Xc[:, IDX_X11] ** 2
        log6_c = np.log(np.abs(Xc[:, IDX_X6]) + self.log6_shift)
        phi_c = self._delta_features(x11_sq_c, log6_c)

        self.delta_reg_ = LinearRegression().fit(phi_c[clean_outliers], res_c[clean_outliers])
        delta_c = self.delta_reg_.predict(phi_c)

        # Stage 3: Corruption probability p_hat on cleanly separated observations.
        separated = np.abs(delta_c) > self.separation_margin
        is_closer_to_out = np.abs(res_c[separated] - delta_c[separated]) < np.abs(res_c[separated])
        z_sep = is_closer_to_out.astype(int)
        self.base_corruption_prob_: float = float(np.mean(z_sep))
        self.noise_std_: float = float(np.std(res_c[np.abs(res_c) < self.inlier_threshold]))

        if self.use_em_refinement:
            self._refine_via_em(Xc, yc, regime1_c, phi_c)

        self.prob_clf_: LogisticRegression | None = None
        if self.corruption_prob_mode in ("abs_x0", "shrunk_x0"):
            z_feat = (np.abs(Xc[separated, IDX_X0]) / self.stds_[IDX_X0])[:, None]
            self.prob_clf_ = LogisticRegression(C=self.prob_reg_c, max_iter=1000).fit(z_feat, z_sep)

        return self

    def _predict_base_expectation(self, arr: np.ndarray) -> np.ndarray:
        """Compute exact E[w_regime^T x | observed x] with truncated-normal correction."""
        X_imp = np.where(np.isnan(arr), self.means_, arr)
        pred0 = self.reg0_.predict(X_imp)
        pred1 = self.reg1_.predict(X_imp)

        v17 = arr[:, IDX_X17]
        v11 = arr[:, IDX_X11]
        both = (~np.isnan(v17)) & (~np.isnan(v11))
        only17 = (~np.isnan(v17)) & np.isnan(v11)
        only11 = np.isnan(v17) & (~np.isnan(v11))
        neither = np.isnan(v17) & np.isnan(v11)

        prob1 = np.zeros(len(arr), dtype=float)
        prob1[both] = ((v17[both] + v11[both]) >= 0.0).astype(float)

        z17 = (-v17[only17] - self.means_[IDX_X11]) / self.stds_[IDX_X11]
        prob1[only17] = 1.0 - norm.cdf(z17)

        z11 = (-v11[only11] - self.means_[IDX_X17]) / self.stds_[IDX_X17]
        prob1[only11] = 1.0 - norm.cdf(z11)

        prob1[neither] = self.prior_regime1_

        base_pred = (1.0 - prob1) * pred0 + prob1 * pred1

        if self.use_truncated_correction:
            dw11 = float(self.reg1_.coef_[IDX_X11] - self.reg0_.coef_[IDX_X11])
            dw17 = float(self.reg1_.coef_[IDX_X17] - self.reg0_.coef_[IDX_X17])
            if np.any(only17):
                base_pred[only17] += dw11 * self.stds_[IDX_X11] * norm.pdf(z17)
            if np.any(only11):
                base_pred[only11] += dw17 * self.stds_[IDX_X17] * norm.pdf(z11)
            if np.any(neither):
                s_sum = float(np.hypot(self.stds_[IDX_X11], self.stds_[IDX_X17]))
                phi_both = float(norm.pdf(-(self.means_[IDX_X11] + self.means_[IDX_X17]) / s_sum))
                base_pred[neither] += (
                    dw11 * (self.stds_[IDX_X11] ** 2 / s_sum)
                    + dw17 * (self.stds_[IDX_X17] ** 2 / s_sum)
                ) * phi_both

        return base_pred

    def _predict_corruption_prob(self, arr: np.ndarray) -> np.ndarray:
        if self.corruption_prob_mode == "constant" or self.prob_clf_ is None:
            return np.full(len(arr), self.base_corruption_prob_, dtype=float)

        x0 = arr[:, IDX_X0]
        abs_x0 = np.where(
            np.isnan(x0),
            self.stds_[IDX_X0] * np.sqrt(2.0 / np.pi),
            np.abs(x0),
        )
        p_model = self.prob_clf_.predict_proba((abs_x0 / self.stds_[IDX_X0])[:, None])[:, 1]
        if self.corruption_prob_mode == "abs_x0":
            return p_model
        return (
            1.0 - self.prob_shrinkage
        ) * self.base_corruption_prob_ + self.prob_shrinkage * p_model

    def predict(self, X: pd.DataFrame | np.ndarray) -> np.ndarray:
        arr = np.asarray(X, dtype=float)
        base_pred = self._predict_base_expectation(arr)

        v11 = arr[:, IDX_X11]
        v6 = arr[:, IDX_X6]
        x11_sq = np.where(np.isnan(v11), self.expected_x11_sq_, v11**2)
        log6 = np.where(
            np.isnan(v6),
            self.expected_log6_,
            np.log(np.abs(v6) + self.log6_shift),
        )
        delta_pred = self.delta_reg_.predict(self._delta_features(x11_sq, log6))
        p_corrupt = self._predict_corruption_prob(arr)
        return base_pred + p_corrupt * delta_pred
