"""Unit tests for data validation, CV engine, and submission integrity checks."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import Ridge

from sofia_ml.config import ID_COLUMN, TARGET_COLUMN, CVConfig
from sofia_ml.submission import save_submission, validate_submission
from sofia_ml.validation import evaluate_estimator


def test_evaluate_estimator_reproducible_and_valid() -> None:
    rng = np.random.default_rng(0)
    X = pd.DataFrame(rng.normal(size=(120, 5)), columns=[f"x{i}" for i in range(5)])
    y = pd.Series(2.0 * X["x0"] - 1.5 * X["x1"] + rng.normal(scale=0.1, size=120))
    X_test = pd.DataFrame(rng.normal(size=(30, 5)), columns=[f"x{i}" for i in range(5)])

    cv_cfg = CVConfig(n_splits=5, n_repeats=1, random_state=42)
    res_a = evaluate_estimator(
        Ridge(alpha=1.0),
        X,
        y,
        experiment_name="ridge_a",
        model_family="linear",
        cv_config=cv_cfg,
        X_test=X_test,
    )
    res_b = evaluate_estimator(
        Ridge(alpha=1.0),
        X,
        y,
        experiment_name="ridge_b",
        model_family="linear",
        cv_config=cv_cfg,
        X_test=X_test,
    )

    assert res_a.oof_r2 > 0.95
    assert np.allclose(res_a.oof_predictions, res_b.oof_predictions)
    assert res_a.test_predictions is not None
    assert res_a.test_predictions.shape == (30,)


def test_submission_validation_catches_errors(tmp_path: Path) -> None:
    sample = pd.DataFrame({ID_COLUMN: [10, 20, 30], TARGET_COLUMN: [0.0, 0.0, 0.0]})

    # Valid save
    out_path, audit = save_submission(
        np.array([1.2, 2.3, 3.4]),
        sample,
        tmp_path,
        tag="test",
        experiment_name="unit_test",
        oof_r2=0.5,
    )
    assert out_path.is_file()
    assert audit.n_rows == 3

    # Bad NaN values
    bad_nan = pd.DataFrame({ID_COLUMN: [10, 20, 30], TARGET_COLUMN: [1.0, np.nan, 3.0]})
    with pytest.raises(ValueError, match="NaN"):
        validate_submission(bad_nan, sample)

    # Misaligned IDs
    bad_ids = pd.DataFrame({ID_COLUMN: [10, 30, 20], TARGET_COLUMN: [1.0, 2.0, 3.0]})
    with pytest.raises(ValueError, match="IDs"):
        validate_submission(bad_ids, sample)


def test_piecewise_bayes_recovers_synthetic_dgp() -> None:
    from sofia_ml.features import StructuralFeatureTransformer
    from sofia_ml.structural import PiecewiseBayesRegressor

    rng = np.random.default_rng(7)
    n = 900
    X_arr = rng.normal(scale=10.0, size=(n, 20))
    X_arr[:, 11] = rng.normal(scale=5.5, size=n)
    w0 = rng.normal(scale=2.0, size=20)
    w1 = rng.normal(scale=2.0, size=20)
    regime1 = (X_arr[:, 17] + X_arr[:, 11]) >= 0.0
    y = np.where(regime1, X_arr @ w1, X_arr @ w0) + rng.normal(scale=0.7, size=n)

    # Inject 12% corruption on x11^2 + log(|x6| + 0.5)
    corrupt = rng.random(n) < 0.12
    y = y + corrupt * (-4.0 * X_arr[:, 11] ** 2 + 4.4 * np.log(np.abs(X_arr[:, 6]) + 0.5))

    # Inject ~1% MCAR NaNs
    nan_mask = rng.random((n, 20)) < 0.01
    X_missing = X_arr.copy()
    X_missing[nan_mask] = np.nan

    X_df = pd.DataFrame(X_missing, columns=[f"x{i}" for i in range(20)])
    model = PiecewiseBayesRegressor(corruption_prob_mode="constant", random_state=42)
    model.fit(X_df.iloc[:700], y[:700])
    preds = model.predict(X_df.iloc[700:])
    assert np.all(np.isfinite(preds))
    assert np.max(np.abs(model.reg0_.coef_ - w0)) < 0.08
    assert np.max(np.abs(model.reg1_.coef_ - w1)) < 0.08
    assert abs(model.delta_reg_.coef_[0] - (-4.0)) < 0.10
    assert np.corrcoef(y[700:], preds)[0, 1] > 0.75

    fe = StructuralFeatureTransformer().fit(X_df.iloc[:700])
    Xt = fe.transform(X_df.iloc[700:])
    assert np.all(np.isfinite(Xt))
    assert Xt.shape == (200, 45)

