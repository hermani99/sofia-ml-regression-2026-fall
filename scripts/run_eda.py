"""CLI entrypoint to run exploratory data analysis and generate report figures."""

from __future__ import annotations

import json
import logging

from sofia_ml.config import ProjectPaths
from sofia_ml.data import load_dataset
from sofia_ml.eda import run_eda

logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
logger = logging.getLogger(__name__)


def main() -> None:
    paths = ProjectPaths.discover()
    bundle = load_dataset(paths)
    logger.info(
        "Loaded train=%s, test=%s, features=%d",
        bundle.train_df.shape,
        bundle.test_df.shape,
        len(bundle.feature_names),
    )

    summary = run_eda(bundle, paths)
    logger.info(
        "Adversarial validation AUC (train vs test): %.4f", summary["adversarial_validation_auc"]
    )
    logger.info("Target stats: %s", json.dumps(summary["target_stats"]))
    logger.info("ID signal: %s", json.dumps(summary["id_signal"]))
    logger.info("Top 8 ExtraTrees features:")
    for feat, imp in list(summary["et_feature_importances"].items())[:8]:
        logger.info("  %-4s -> %.4f", feat, imp)
    logger.info("Saved EDA artifacts to %s", paths.reports_dir)


if __name__ == "__main__":
    main()
