"""CLI entrypoint to benchmark diverse model families on a shared leak-free CV split."""

from __future__ import annotations

import logging

import pandas as pd

from sofia_ml.config import CVConfig, ProjectPaths
from sofia_ml.data import load_dataset
from sofia_ml.ensemble import optimize_convex_blend
from sofia_ml.models import build_benchmark_specs
from sofia_ml.validation import CVResult, ExperimentLogger, evaluate_estimator

logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
logger = logging.getLogger(__name__)


def main() -> None:
    paths = ProjectPaths.discover()
    paths.ensure_output_dirs()
    bundle = load_dataset(paths)
    cv_config = CVConfig(n_splits=10, n_repeats=1, random_state=42)
    exp_logger = ExperimentLogger(paths.experiments_log_path)

    X_train = bundle.X_train
    y_train = bundle.y_train
    X_test = bundle.X_test

    results: list[CVResult] = []
    for spec in build_benchmark_specs(seed=cv_config.random_state):
        logger.info("Evaluating %-22s (%s)...", spec.name, spec.family)
        res = evaluate_estimator(
            spec.factory,
            X_train,
            y_train,
            experiment_name=spec.name,
            model_family=spec.family,
            cv_config=cv_config,
            X_test=X_test,
            notes=spec.description,
        )
        results.append(res)
        exp_logger.log(res)
        logger.info(
            "  -> OOF R2 = %.5f | Fold mean = %.5f +/- %.5f | RMSE = %.3f | %.1fs",
            res.oof_r2,
            res.fold_r2_mean,
            res.fold_r2_std,
            res.oof_rmse,
            res.runtime_seconds,
        )

    results_sorted = sorted(results, key=lambda r: r.oof_r2, reverse=True)
    summary_df = pd.DataFrame([r.summary_dict() for r in results_sorted])
    summary_df.to_csv(paths.reports_dir / "benchmark_summary.csv", index=False)

    logger.info("\n=== Benchmark Ranking (10-Fold Stratified CV) ===")
    for rank, res in enumerate(results_sorted, start=1):
        logger.info(
            "%2d. %-22s | OOF R2 = %.5f (+/- %.5f) | family=%s",
            rank,
            res.experiment_name,
            res.oof_r2,
            res.fold_r2_std,
            res.model_family,
        )

    top_diverse = results_sorted[:5]
    blend = optimize_convex_blend(top_diverse, y_train.to_numpy(), cv_config=cv_config)
    logger.info("\n=== Top-5 Benchmark Convex Blend ===")
    logger.info("Nested CV R2 = %.5f | Full OOF R2 = %.5f", blend.nested_cv_r2, blend.oof_r2)
    for name, weight in zip(blend.model_names, blend.weights, strict=True):
        if weight > 0.005:
            logger.info("  %-22s: %.4f", name, weight)


if __name__ == "__main__":
    main()
