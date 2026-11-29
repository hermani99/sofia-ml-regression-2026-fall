"""Production-ready ML package for the Sofia ML Regression 2026 Fall competition."""

from sofia_ml.config import CVConfig, ProjectPaths
from sofia_ml.data import DatasetBundle, load_dataset
from sofia_ml.submission import save_submission, validate_submission
from sofia_ml.validation import CVResult, ExperimentLogger, evaluate_estimator

__all__ = [
    "CVConfig",
    "CVResult",
    "DatasetBundle",
    "ExperimentLogger",
    "ProjectPaths",
    "evaluate_estimator",
    "load_dataset",
    "save_submission",
    "validate_submission",
]
