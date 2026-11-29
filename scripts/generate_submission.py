"""CLI entrypoint to train a named model configuration, evaluate CV, and save a submission CSV."""

from __future__ import annotations

import argparse
import logging

import numpy as np
from sklearn.kernel_ridge import KernelRidge
from sklearn.linear_model import RidgeCV
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from sofia_ml.config import CVConfig, ProjectPaths
from sofia_ml.data import load_dataset
from sofia_ml.features import StructuralFeatureTransformer
from sofia_ml.structural import PiecewiseBayesRegressor
from sofia_ml.submission import save_submission
from sofia_ml.validation import ExperimentLogger, evaluate_estimator

logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
logger = logging.getLogger(__name__)


def build_candidate(name: str):
    """Return (model_family, description, estimator_factory) for a named candidate."""
    if name == "bayes_constant":
        return (
            "structural_bayes",
            "Two-regime RANSAC+OLS + truncated-normal Bayes NaN integral + constant corruption rate",
            lambda: PiecewiseBayesRegressor(
                corruption_prob_mode="constant",
                use_truncated_correction=True,
                random_state=42,
            ),
        )
    if name == "bayes_em":
        return (
            "structural_bayes",
            "Two-regime Joint-EM MLE + truncated-normal Bayes NaN integral + constant EM rate",
            lambda: PiecewiseBayesRegressor(
                corruption_prob_mode="constant",
                use_truncated_correction=True,
                use_em_refinement=True,
                em_iterations=15,
                random_state=42,
            ),
        )
    if name == "bayes_x0":
        return (
            "structural_bayes",
            "Two-regime RANSAC+OLS + exact truncated-normal Bayes NaN integral + regularized p(|x0|)",
            lambda: PiecewiseBayesRegressor(
                corruption_prob_mode="abs_x0",
                prob_reg_c=0.25,
                use_truncated_correction=True,
                random_state=42,
            ),
        )
    if name == "bayes_shrunk_x0":
        return (
            "structural_bayes",
            "Two-regime RANSAC+OLS + exact truncated-normal Bayes NaN integral + 50% shrunk p(|x0|)",
            lambda: PiecewiseBayesRegressor(
                corruption_prob_mode="shrunk_x0",
                prob_reg_c=0.25,
                prob_shrinkage=0.5,
                use_truncated_correction=True,
                random_state=42,
            ),
        )
    if name == "ridge_fe":
        return (
            "linear_fe",
            "StructuralFeatureTransformer + StandardScaler + RidgeCV",
            lambda: Pipeline(
                [
                    ("fe", StructuralFeatureTransformer()),
                    ("sc", StandardScaler()),
                    ("model", RidgeCV(alphas=np.logspace(-2, 4, 25))),
                ]
            ),
        )
    if name == "mlp_fe":
        return (
            "neural_fe",
            "StructuralFeatureTransformer + StandardScaler + MLPRegressor(128, 64)",
            lambda: Pipeline(
                [
                    ("fe", StructuralFeatureTransformer()),
                    ("sc", StandardScaler()),
                    (
                        "model",
                        MLPRegressor(
                            hidden_layer_sizes=(128, 64),
                            alpha=2.0,
                            learning_rate_init=2e-3,
                            max_iter=600,
                            early_stopping=True,
                            n_iter_no_change=25,
                            random_state=42,
                        ),
                    ),
                ]
            ),
        )
    if name == "kernel_ridge_fe":
        return (
            "kernel_fe",
            "StructuralFeatureTransformer + StandardScaler + RBF KernelRidge",
            lambda: Pipeline(
                [
                    ("fe", StructuralFeatureTransformer()),
                    ("sc", StandardScaler()),
                    ("model", KernelRidge(kernel="rbf", alpha=0.5, gamma=0.005)),
                ]
            ),
        )
    raise ValueError(f"Unknown candidate: {name}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train, cross-validate, and save a Kaggle submission."
    )
    parser.add_argument("--candidate", required=True, help="Named model candidate to train.")
    parser.add_argument(
        "--tag", required=True, help="Short submission tag (e.g. sub1_bayes_const)."
    )
    parser.add_argument("--repeats", type=int, default=5, help="CV repeats for validation.")
    parser.add_argument(
        "--full-fit",
        action="store_true",
        help="Use full-train refit instead of CV-fold average for test preds.",
    )
    args = parser.parse_args()

    paths = ProjectPaths.discover()
    paths.ensure_output_dirs()
    bundle = load_dataset(paths)
    family, desc, factory = build_candidate(args.candidate)

    cv_cfg = CVConfig(n_splits=10, n_repeats=args.repeats, random_state=42)
    res = evaluate_estimator(
        factory,
        bundle.X_train,
        bundle.y_train,
        experiment_name=args.candidate,
        model_family=family,
        cv_config=cv_cfg,
        X_test=bundle.X_test,
        notes=desc,
    )
    ExperimentLogger(paths.experiments_log_path).log(res)

    if args.full_fit:
        final_model = factory().fit(bundle.X_train, bundle.y_train)
        test_preds = np.asarray(final_model.predict(bundle.X_test), dtype=float)
    else:
        assert res.test_predictions is not None
        test_preds = res.test_predictions

    out_path, audit = save_submission(
        test_preds,
        bundle.sample_submission,
        paths.submissions_dir,
        tag=args.tag,
        experiment_name=args.candidate,
        oof_r2=res.oof_r2,
        y_train=bundle.y_train,
        notes=desc,
    )
    logger.info(
        "Candidate=%s | %dx10-CV OOF R2=%.6f (+/- %.5f) | RMSE=%.3f",
        args.candidate,
        args.repeats,
        res.oof_r2,
        res.fold_r2_std,
        res.oof_rmse,
    )
    logger.info("Saved verified submission -> %s", out_path)
    logger.info("Audit: %s", audit)


if __name__ == "__main__":
    main()
