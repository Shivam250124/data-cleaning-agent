"""Utilities for custom CSV dataset upload, classification, and safe CSV export."""

from __future__ import annotations

import os
import re
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import pandas as pd

from app.config import DIFFICULTY_CONFIG
from app.exceptions import DatasetLoadError
from app.models import DifficultyLevel


LARGE_DATASET_WARNING_ROWS = 1000


@dataclass(frozen=True)
class DatasetMetadata:
    """Metadata describing a loaded sample or custom dataset."""

    filename: str
    rows: int
    columns: int
    column_names: list[str]
    difficulty: DifficultyLevel
    max_steps: int
    classification_label: str
    is_custom: bool
    warning: Optional[str] = None


def classify_dataset(row_count: int) -> tuple[DifficultyLevel, int, str, Optional[str]]:
    """
    Classify a dataset into Easy, Medium, or Hard based on row count.

    Uses existing difficulty definitions without discarding or modifying rows:
    - Easy:   <= 100 rows  (approx. 50 rows  -> 15 max steps)
    - Medium: 101-350 rows (approx. 200 rows -> 30 max steps)
    - Hard:   > 350 rows   (approx. 500 rows -> 60 max steps)
    """
    if row_count <= 100:
        diff = DifficultyLevel.easy
        label = "Easy (<= 100 rows)"
    elif row_count <= 350:
        diff = DifficultyLevel.medium
        label = "Medium (101-350 rows)"
    else:
        diff = DifficultyLevel.hard
        label = "Hard (> 350 rows)"

    max_steps = DIFFICULTY_CONFIG[diff]["max_steps"]
    warning = None
    if row_count > LARGE_DATASET_WARNING_ROWS:
        warning = (
            f"Large dataset ({row_count:,} rows): all rows are preserved, "
            "but cleaning steps and LLM calls may take longer."
        )
    return diff, max_steps, label, warning


def load_and_validate_csv(file_path: str) -> tuple[pd.DataFrame, DatasetMetadata]:
    """
    Load and validate a user-uploaded CSV file without altering its contents.

    Raises DatasetLoadError with a clear message if the file is invalid.
    """
    if not file_path or not os.path.exists(file_path):
        raise DatasetLoadError("Uploaded file could not be found.")

    path = Path(file_path)
    if path.suffix.lower() != ".csv":
        raise DatasetLoadError(
            f"Invalid file type '{path.suffix or 'unknown'}'. Please upload a .csv file."
        )

    if os.path.getsize(file_path) == 0:
        raise DatasetLoadError("The uploaded CSV file is empty.")

    df: Optional[pd.DataFrame] = None
    last_err: Optional[Exception] = None
    for encoding in ("utf-8", "utf-8-sig", "latin-1"):
        try:
            df = pd.read_csv(file_path, encoding=encoding)
            break
        except UnicodeDecodeError as e:
            last_err = e
        except Exception as e:
            raise DatasetLoadError(f"Could not parse CSV file: {e}") from e

    if df is None:
        raise DatasetLoadError(f"Could not decode CSV file: {last_err}")

    if df.empty or len(df.columns) == 0:
        raise DatasetLoadError("The uploaded CSV has no data rows or columns.")

    rows, cols = df.shape
    diff, max_steps, label, warning = classify_dataset(rows)
    meta = DatasetMetadata(
        filename=path.name,
        rows=rows,
        columns=cols,
        column_names=[str(c) for c in df.columns],
        difficulty=diff,
        max_steps=max_steps,
        classification_label=label,
        is_custom=True,
        warning=warning,
    )
    return df, meta


def sanitize_filename(name: str) -> str:
    """Sanitize a filename while keeping readable spaces, letters, digits, and hyphens."""
    cleaned = re.sub(r"[^\w\s.\-]", "", name).strip()
    cleaned = re.sub(r"\s+", " ", cleaned)
    return cleaned or "dataset.csv"


def export_df_to_csv_file(
    df: pd.DataFrame,
    filename: str,
    out_dir: Optional[str] = None,
) -> str:
    """
    Write a DataFrame to a standalone CSV file for download without touching originals.
    """
    target_dir = out_dir or tempfile.mkdtemp(prefix="dca_export_")
    os.makedirs(target_dir, exist_ok=True)
    safe_name = sanitize_filename(filename)
    if not safe_name.lower().endswith(".csv"):
        safe_name += ".csv"
    out_path = os.path.join(target_dir, safe_name)
    df.to_csv(out_path, index=False)
    return out_path
