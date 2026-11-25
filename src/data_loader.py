"""
data_loader.py
==============

Week 1 — Step 1: load the raw AgriPak dataset and inspect it.

This module is deliberately small and does exactly two jobs:

1. ``load_raw_data``  -> read ``data/raw/crop_data.csv`` into a DataFrame.
2. ``inspect_dataset`` -> summarise shape / columns / types / statistics so the
   analyst (and the reviewer) can confirm the data matches the business brief.

No cleaning happens here. Cleaning lives in ``data_cleaning.py`` so that each
module has a single, obvious responsibility.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

# --------------------------------------------------------------------------
# Dataset schema (from the Week 1 business brief)
# --------------------------------------------------------------------------

# Expected columns of crop_data.csv, in file order. Used for validation.
EXPECTED_COLUMNS: list[str] = [
    "region",
    "soil_type",
    "crop",
    "rainfall_mm",
    "temperature_c",
    "fertilizer_used",
    "irrigation_used",
    "weather_condition",
    "days_to_harvest",
    "low_yield_risk",
]

# The binary prediction target: 0 = no risk, 1 = low-yield risk.
TARGET_COLUMN: str = "low_yield_risk"

# Columns that must only ever contain 0 or 1.
BINARY_COLUMNS: list[str] = ["fertilizer_used", "irrigation_used", TARGET_COLUMN]

# Categorical / numeric feature groups (shared by cleaning, training and EDA).
CATEGORICAL_COLUMNS: list[str] = [
    "region",
    "soil_type",
    "crop",
    "weather_condition",
]

NUMERIC_COLUMNS: list[str] = [
    "rainfall_mm",
    "temperature_c",
    "days_to_harvest",
]

# Repository root = parent of the ``src/`` folder. Anchoring paths here means
# the scripts work no matter which directory they are launched from.
REPO_ROOT = Path(__file__).resolve().parent.parent

# Default location of the raw file, anchored to the repository root.
DEFAULT_RAW_PATH = REPO_ROOT / "data" / "raw" / "crop_data.csv"


def load_raw_data(path: str | Path = DEFAULT_RAW_PATH) -> pd.DataFrame:
    """
    Read the raw CSV into a pandas DataFrame.

    Parameters
    ----------
    path : str or Path
        Location of ``crop_data.csv``. Defaults to ``data/raw/crop_data.csv``.

    Returns
    -------
    pd.DataFrame
        The raw dataset, unmodified.

    Raises
    ------
    FileNotFoundError
        If the CSV does not exist at ``path`` — the message tells the user
        exactly where the file was expected.
    """
    path = Path(path)

    if not path.exists():
        raise FileNotFoundError(
            f"Dataset not found: '{path}'.\n"
            "Expected the raw file at data/raw/crop_data.csv. "
            "Copy crop_data.csv into that folder and try again."
        )

    try:
        df = pd.read_csv(path)
    except pd.errors.EmptyDataError as exc:
        raise ValueError(f"The file '{path}' is empty - nothing to load.") from exc
    except PermissionError as exc:
        raise PermissionError(f"Cannot read '{path}' - check file permissions.") from exc

    if df.empty:
        raise ValueError(f"The file '{path}' loaded successfully but contains no rows.")

    return df


def inspect_dataset(df: pd.DataFrame) -> dict[str, Any]:
    """
    Produce a structured summary of a DataFrame.

    The returned dictionary mirrors the checks requested in the brief:
    shape, columns, data types, statistical summary, missing values and
    duplicate records.

    Parameters
    ----------
    df : pd.DataFrame
        Dataset to inspect.

    Returns
    -------
    dict
        Keys: ``shape``, ``columns``, ``dtypes``, ``describe``,
        ``missing_values``, ``duplicate_rows``, ``memory_mb``.
    """
    if df is None or not isinstance(df, pd.DataFrame):
        raise TypeError("inspect_dataset expects a pandas DataFrame.")

    summary: dict[str, Any] = {
        "shape": df.shape,
        "columns": list(df.columns),
        "dtypes": df.dtypes.astype(str).to_dict(),
        # Transposed describe() gives one row per column — easier to read.
        # ``describe()`` (numeric only) is used for printing because
        # ``describe(include="all")`` upcasts everything to object dtype in
        # pandas >= 3.0, which would hide the numeric statistics.
        "describe": df.describe().T,
        "describe_all": df.describe(include="all").T,
        "missing_values": df.isna().sum().to_dict(),
        "duplicate_rows": int(df.duplicated().sum()),
        # Round-trip size of the in-memory DataFrame, in megabytes.
        "memory_mb": round(df.memory_usage(deep=True).sum() / 1024**2, 2),
    }
    return summary


def print_inspection(summary: dict[str, Any]) -> None:
    """Print an ``inspect_dataset`` summary in a readable format."""
    rows, cols = summary["shape"]
    print("=" * 60)
    print("DATASET INSPECTION")
    print("=" * 60)
    print(f"Rows        : {rows:,}")
    print(f"Columns     : {cols}")
    print(f"Memory      : {summary['memory_mb']} MB")
    print(f"Duplicate rows: {summary['duplicate_rows']:,}")
    print("-" * 60)
    print("Columns & data types:")
    for name, dtype in summary["dtypes"].items():
        print(f"  - {name:<20} {dtype}")
    print("-" * 60)
    print("Missing values per column:")
    print("  (none)" if not any(summary["missing_values"].values())
          else "  " + str(summary["missing_values"]))
    print("-" * 60)
    print("Statistical summary (numeric columns):")
    print(summary["describe"].round(3).to_string())
    print("=" * 60)


def save_dataframe(df: pd.DataFrame, path: str | Path) -> Path:
    """
    Save a DataFrame to CSV, creating parent folders as needed.

    Returns the resolved path so callers can log where the file went.
    """
    if df is None or not isinstance(df, pd.DataFrame):
        raise TypeError("save_dataframe expects a pandas DataFrame.")

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    try:
        df.to_csv(path, index=False)
    except OSError as exc:
        raise OSError(f"Could not write CSV to '{path}': {exc}") from exc

    return path
