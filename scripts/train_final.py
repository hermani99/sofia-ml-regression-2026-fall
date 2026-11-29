"""Single-command reproducible entrypoint to generate the final competition submission.

Usage:
    python scripts/train_final.py

Runs 5x10-fold repeated stratified cross-validation for the final
PiecewiseBayesRegressor (Joint EM + exact truncated-normal Bayes missing-value
integration), verifies submission integrity, and writes the final CSV to
`submissions/Ishengoma_Herman_final.csv`.
"""

from __future__ import annotations

import logging

import numpy as np

from sofia_ml.config import CVConfig, ProjectPaths
from sofia_ml.data import load_dataset
from sofia_ml.structural import PiecewiseBayesRegressor
from sofia_ml.submission import save_submission
from sofia_ml.validation import evaluate_estimator

logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
logger = logging.getLogger(__name__)


def build_final_model(*, use_em: bool = False) -> PiecewiseBayesRegressor:
    """Return the exact final model configuration.

    Default (`use_em=False`) reproduces Submission #1 (Public LB 0.65061, #1).
    Setting `use_em=True` reproduces Submission #3 (Public LB 0.65040).
    """
    return PiecewiseBayesRegressor(
        corruption_prob_mode="constant",
        use_truncated_correction=True,
        use_em_refinement=use_em,
        em_iterations=15,
        random_state=42,
    )


def main() -> None:
    paths = ProjectPaths.discover()
    paths.ensure_output_dirs()
    bundle = load_dataset(paths)

    cv_config = CVConfig(n_splits=10, n_repeats=5, random_state=42)
    cv_result = evaluate_estimator(
        build_final_model,
        bundle.X_train,
        bundle.y_train,
        experiment_name="final_piecewise_bayes_em",
        model_family="structural_bayes",
        cv_config=cv_config,
        X_test=bundle.X_test,
        notes="Final reproducible model: two-regime Joint EM + exact truncated-normal Bayes NaN",
    )

    final_model = build_final_model().fit(bundle.X_train, bundle.y_train)
    test_preds = np.asarray(final_model.predict(bundle.X_test), dtype=float)

    out_path, audit = save_submission(
        test_preds,
        bundle.sample_submission,
        paths.submissions_dir,
        tag="final",
        experiment_name="final_piecewise_bayes_em",
        oof_r2=cv_result.oof_r2,
        y_train=bundle.y_train,
        notes="Final reproducible submission for Sofia ML Regression 2026 Fall",
    )

    logger.info("=== Final Model Summary ===")
    logger.info("5x10-Fold Stratified CV OOF R2 : %.6f", cv_result.oof_r2)
    logger.info(
        "Fold R2 Mean +/- Std           : %.6f +/- %.5f",
        cv_result.fold_r2_mean,
        cv_result.fold_r2_std,
    )
    logger.info("OOF RMSE                       : %.4f", cv_result.oof_rmse)
    logger.info("Recovered EM corruption rate p : %.5f", final_model.base_corruption_prob_)
    logger.info("Recovered noise sigma          : %.5f", final_model.noise_std_)
    logger.info(
        "Recovered delta(x11, x6)       : %+.4f + (%+.5f)*x11^2 + (%+.5f)*ln(|x6|+0.5)",
        final_model.delta_reg_.intercept_,
        final_model.delta_reg_.coef_[0],
        final_model.delta_reg_.coef_[1],
    )
    logger.info("Saved verified final submission -> %s (%d rows)", out_path, audit.n_rows)


if __name__ == "__main__":
    main()
