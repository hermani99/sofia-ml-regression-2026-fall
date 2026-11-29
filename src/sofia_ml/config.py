"""Centralized configuration and immutable constants for the competition pipeline."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

ID_COLUMN: str = "Id"
TARGET_COLUMN: str = "target"
FEATURE_COLUMNS: tuple[str, ...] = tuple(f"x{i}" for i in range(20))

TRAIN_FILENAME: str = "fall2026_kaggle_linear_regression_challenge_train.csv"
TEST_FILENAME: str = "fall2026_kaggle_linear_regression_challenge_test.csv"
SAMPLE_SUBMISSION_FILENAME: str = (
    "fall2026_kaggle_linear_regression_challenge_sampleSubmission.csv"
)

BASELINE_PUBLIC_R2: float = 0.28575
DEFAULT_RANDOM_SEED: int = 42
TEAM_SUBMISSION_NAME: str = "Ishengoma_Herman"


@dataclass(frozen=True)
class ProjectPaths:
    """Resolved filesystem paths rooted at the repository directory."""

    root: Path

    @classmethod
    def discover(cls, start: Path | None = None) -> ProjectPaths:
        """Locate the project root by searching upward for pyproject.toml."""
        current = (start or Path(__file__)).resolve()
        for candidate in (current, *current.parents):
            if (candidate / "pyproject.toml").is_file():
                return cls(root=candidate)
        raise FileNotFoundError("Could not locate project root containing pyproject.toml.")

    @property
    def data_dir(self) -> Path:
        return self.root / "data"

    @property
    def train_path(self) -> Path:
        return self.data_dir / TRAIN_FILENAME

    @property
    def test_path(self) -> Path:
        return self.data_dir / TEST_FILENAME

    @property
    def sample_submission_path(self) -> Path:
        return self.data_dir / SAMPLE_SUBMISSION_FILENAME

    @property
    def reports_dir(self) -> Path:
        return self.root / "reports"

    @property
    def figures_dir(self) -> Path:
        return self.reports_dir / "figures"

    @property
    def experiments_log_path(self) -> Path:
        return self.reports_dir / "experiments.csv"

    @property
    def submissions_dir(self) -> Path:
        return self.root / "submissions"

    @property
    def slides_dir(self) -> Path:
        return self.root / "slides"

    def ensure_output_dirs(self) -> None:
        """Create output directories if they do not already exist."""
        for directory in (
            self.reports_dir,
            self.figures_dir,
            self.submissions_dir,
            self.slides_dir,
        ):
            directory.mkdir(parents=True, exist_ok=True)


@dataclass(frozen=True)
class CVConfig:
    """Cross-validation protocol settings."""

    n_splits: int = 10
    n_repeats: int = 1
    n_target_bins: int = 20
    random_state: int = DEFAULT_RANDOM_SEED
