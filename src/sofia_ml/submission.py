"""Submission validation, formatting, and audit logging."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd

from sofia_ml.config import ID_COLUMN, TARGET_COLUMN, TEAM_SUBMISSION_NAME


@dataclass(frozen=True)
class SubmissionAudit:
    """Metadata saved alongside every generated Kaggle submission."""

    filename: str
    submission_title: str
    experiment_name: str
    oof_r2: float
    n_rows: int
    pred_mean: float
    pred_std: float
    pred_min: float
    pred_max: float
    created_utc: str
    notes: str = ""


def validate_submission(
    submission_df: pd.DataFrame,
    sample_submission: pd.DataFrame,
    y_train: pd.Series | np.ndarray | None = None,
) -> None:
    """Verify structural and statistical integrity of a Kaggle submission frame."""
    expected_cols = [ID_COLUMN, TARGET_COLUMN]
    if list(submission_df.columns) != expected_cols:
        raise ValueError(
            f"Submission columns {list(submission_df.columns)} != expected {expected_cols}."
        )

    if len(submission_df) != len(sample_submission):
        raise ValueError(
            f"Submission row count {len(submission_df)} != expected {len(sample_submission)}."
        )

    if not np.array_equal(
        submission_df[ID_COLUMN].to_numpy(),
        sample_submission[ID_COLUMN].to_numpy(),
    ):
        raise ValueError("Submission IDs do not match sample submission order.")

    preds = submission_df[TARGET_COLUMN].to_numpy(dtype=float)
    if not np.all(np.isfinite(preds)):
        raise ValueError("Submission contains NaN or infinite predictions.")

    if float(np.std(preds)) < 1e-9:
        raise ValueError("Submission predictions are nearly constant.")

    if y_train is not None:
        y_arr = np.asarray(y_train, dtype=float)
        y_std = float(np.std(y_arr))
        if abs(float(np.mean(preds)) - float(np.mean(y_arr))) > 3.0 * y_std:
            raise ValueError("Submission mean deviates drastically from training target mean.")


def save_submission(
    predictions: np.ndarray,
    sample_submission: pd.DataFrame,
    output_dir: Path,
    *,
    tag: str,
    experiment_name: str,
    oof_r2: float,
    y_train: pd.Series | np.ndarray | None = None,
    notes: str = "",
) -> tuple[Path, SubmissionAudit]:
    """Validate, write, and audit-log a submission CSV."""
    output_dir.mkdir(parents=True, exist_ok=True)

    submission_df = pd.DataFrame(
        {
            ID_COLUMN: sample_submission[ID_COLUMN].to_numpy(),
            TARGET_COLUMN: np.asarray(predictions, dtype=float),
        }
    )
    validate_submission(submission_df, sample_submission, y_train=y_train)

    filename = f"{TEAM_SUBMISSION_NAME}_{tag}.csv"
    output_path = output_dir / filename
    submission_df.to_csv(output_path, index=False)

    preds = submission_df[TARGET_COLUMN].to_numpy(dtype=float)
    audit = SubmissionAudit(
        filename=filename,
        submission_title=TEAM_SUBMISSION_NAME,
        experiment_name=experiment_name,
        oof_r2=round(float(oof_r2), 6),
        n_rows=len(submission_df),
        pred_mean=round(float(np.mean(preds)), 6),
        pred_std=round(float(np.std(preds)), 6),
        pred_min=round(float(np.min(preds)), 6),
        pred_max=round(float(np.max(preds)), 6),
        created_utc=datetime.now(UTC).isoformat(timespec="seconds"),
        notes=notes,
    )

    manifest_path = output_dir / "submission_manifest.json"
    records: list[dict] = []
    if manifest_path.is_file():
        records = json.loads(manifest_path.read_text(encoding="utf-8"))
    records.append(asdict(audit))
    manifest_path.write_text(json.dumps(records, indent=2) + "\n", encoding="utf-8")

    return output_path, audit
