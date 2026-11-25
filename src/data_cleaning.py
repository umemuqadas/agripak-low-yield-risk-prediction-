"""
data_cleaning.py
================

Week 1 — Step 2: validate and clean the raw dataset.

Guiding rule from the brief: **do not perform unnecessary cleaning just to
make the project look more complicated.**

Therefore this module *validates first* and only applies a fix when a check
actually fails. Every check and every action is recorded in a "cleaning log"
(dictionary) which is written to the console and stored in the processed
folder, so the decisions are auditable.

Checks performed
----------------
1. Schema      : expected columns present, target present.
2. Missing     : counted; rows dropped only if missing values exist.
3. Duplicates  : counted; duplicates dropped only if they exist.
4. Ranges      : physically plausible bounds for rainfall / temperature /
                 days-to-harvest (e.g. rainfall cannot be negative).
5. Binary      : fertilizer_used, irrigation_used and low_yield_risk must be
                 exactly {0, 1}.
6. Data types  : numerics coerced to numeric, binary/target stored as int.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd

from data_loader import (
    BINARY_COLUMNS,
    CATEGORICAL_COLUMNS,
    EXPECTED_COLUMNS,
    NUMERIC_COLUMNS,
    REPO_ROOT,
    TARGET_COLUMN,
    save_dataframe,
)

# Physically plausible bounds. These are deliberately generous sanity limits —
# they only catch impossible values (e.g. negative rainfall), not outliers.
VALID_RANGES: dict[str, tuple[float, float]] = {
    "rainfall_mm": (0.0, 2000.0),        # mm of rain, cannot be negative
    "temperature_c": (-20.0, 60.0),      # Celsius, agricultural sanity range
    "days_to_harvest": (0.0, 365.0),     # days between sowing and harvest
}

PROCESSED_CLEAN_PATH = REPO_ROOT / "data" / "processed" / "crop_data_cleaned.csv"
PROCESSED_LOG_PATH = REPO_ROOT / "data" / "processed" / "cleaning_log.json"


# --------------------------------------------------------------------------
# Validation helpers
# --------------------------------------------------------------------------

def validate_schema(df: pd.DataFrame) -> list[str]:
    """Return a list of schema problems (empty list = schema is valid)."""
    problems: list[str] = []

    missing = [c for c in EXPECTED_COLUMNS if c not in df.columns]
    if missing:
        problems.append(f"Missing expected columns: {missing}")

    unexpected = [c for c in df.columns if c not in EXPECTED_COLUMNS]
    if unexpected:
        problems.append(f"Unexpected extra columns: {unexpected}")

    if TARGET_COLUMN not in df.columns:
        problems.append(f"Target column '{TARGET_COLUMN}' is required.")

    return problems


def validate_ranges(df: pd.DataFrame) -> list[str]:
    """Return rows whose numeric values fall outside plausible bounds."""
    problems: list[str] = []

    for column, (low, high) in VALID_RANGES.items():
        if column not in df.columns:
            continue
        numeric = pd.to_numeric(df[column], errors="coerce")
        out_of_range = numeric.notna() & ((numeric < low) | (numeric > high))
        if out_of_range.any():
            problems.append(
                f"'{column}': {int(out_of_range.sum())} value(s) outside "
                f"[{low}, {high}] (min={numeric.min()}, max={numeric.max()})"
            )
        # Non-numeric entries that could not be coerced at all.
        bad_type = numeric.isna() & df[column].notna()
        if bad_type.any():
            problems.append(f"'{column}': {int(bad_type.sum())} non-numeric value(s)")

    return problems


def validate_binary(df: pd.DataFrame) -> list[str]:
    """Return a list of problems for columns that must be strictly 0/1."""
    problems: list[str] = []

    for column in BINARY_COLUMNS:
        if column not in df.columns:
            continue
        values = set(pd.to_numeric(df[column], errors="coerce").dropna().unique())
        if not values.issubset({0, 1}):
            problems.append(
                f"'{column}' must contain only 0/1, found {sorted(values)[:10]}"
            )

    return problems


# --------------------------------------------------------------------------
# Main cleaning routine
# --------------------------------------------------------------------------

def clean_data(
    df: pd.DataFrame,
    save: bool = True,
    cleaned_path: str | Path = PROCESSED_CLEAN_PATH,
    log_path: str | Path = PROCESSED_LOG_PATH,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """
    Validate the raw dataset and apply cleaning *only where needed*.

    Parameters
    ----------
    df : pd.DataFrame
        Raw dataset as loaded from ``crop_data.csv``.
    save : bool
        When True (default) the cleaned data and the cleaning log are written
        to ``data/processed/``.
    cleaned_path, log_path : str or Path
        Output locations.

    Returns
    -------
    (cleaned_df, log)
        The cleaned DataFrame and a dictionary describing every decision.

    Raises
    ------
    ValueError
        If the schema is invalid — cleaning cannot proceed safely.
    """
    if not isinstance(df, pd.DataFrame):
        raise TypeError("clean_data expects a pandas DataFrame.")

    # 1. Schema must be right before we touch anything.
    schema_problems = validate_schema(df)
    if schema_problems:
        raise ValueError(
            "Schema validation failed:\n  - " + "\n  - ".join(schema_problems)
        )

    log: dict[str, Any] = {
        "input_rows": int(len(df)),
        "checks": {},
        "actions": [],
    }

    # 2. Missing values — reported always, handled only if present.
    missing_total = int(df.isna().sum().sum())
    log["checks"]["missing_values"] = {c: int(v) for c, v in df.isna().sum().items()}
    if missing_total:
        df = df.dropna().reset_index(drop=True)
        log["actions"].append(
            f"Dropped {missing_total} row(s) containing missing values "
            "(complete-case analysis; dataset has no imputation needs)."
        )
    else:
        log["actions"].append("No missing values found - no imputation required.")

    # 3. Duplicates — reported always, dropped only if present.
    dup_count = int(df.duplicated().sum())
    log["checks"]["duplicate_rows"] = dup_count
    if dup_count:
        df = df.drop_duplicates().reset_index(drop=True)
        log["actions"].append(f"Removed {dup_count} duplicate row(s).")
    else:
        log["actions"].append("No duplicate rows found - no de-duplication required.")

    # 4. Value-range validation (report only: impossible values would be fixed,
    #    but with this dataset the check simply passes).
    range_problems = validate_ranges(df)
    log["checks"]["range_problems"] = range_problems
    if range_problems:
        # Remove rows with impossible values rather than inventing replacements.
        mask = pd.Series(True, index=df.index)
        for column, (low, high) in VALID_RANGES.items():
            if column in df.columns:
                numeric = pd.to_numeric(df[column], errors="coerce")
                mask &= numeric.between(low, high)
        removed = int((~mask).sum())
        df = df[mask].reset_index(drop=True)
        log["actions"].append(
            f"Removed {removed} row(s) with out-of-range numeric values."
        )
    else:
        log["actions"].append(
            "All numeric values within plausible physical ranges - no action needed."
        )

    # 5. Binary-column validation.
    binary_problems = validate_binary(df)
    log["checks"]["binary_problems"] = binary_problems
    if binary_problems:
        raise ValueError(
            "Binary column validation failed:\n  - " + "\n  - ".join(binary_problems)
        )
    log["actions"].append(
        "Binary columns (fertilizer_used, irrigation_used, low_yield_risk) "
        "contain only 0/1."
    )

    # 6. Data-type correction — only where a type is genuinely wrong.
    type_corrections: list[str] = []
    for column in NUMERIC_COLUMNS + BINARY_COLUMNS:
        if column not in df.columns:
            continue
        if not pd.api.types.is_numeric_dtype(df[column]):
            df[column] = pd.to_numeric(df[column], errors="coerce")
            type_corrections.append(column)

    for column in CATEGORICAL_COLUMNS:
        if column not in df.columns:
            continue
        # Already textual? (pandas >= 3.0 uses the dedicated ``str`` dtype,
        # pandas 2.x uses ``object``). Only cast when it is genuinely not text.
        if not (
            pd.api.types.is_string_dtype(df[column])
            or pd.api.types.is_object_dtype(df[column])
        ):
            df[column] = df[column].astype(str)
            type_corrections.append(column)

    # Binary + target stay integers so they behave like flags downstream.
    for column in BINARY_COLUMNS:
        if column in df.columns:
            df[column] = df[column].astype("int64")

    log["checks"]["dtype_corrections"] = type_corrections
    log["actions"].append(
        "Data types corrected: "
        + (", ".join(type_corrections) if type_corrections else "none needed.")
    )

    log["output_rows"] = int(len(df))
    log["final_dtypes"] = df.dtypes.astype(str).to_dict()

    if save:
        save_dataframe(df, cleaned_path)
        log["actions"].append(f"Saved cleaned dataset to {cleaned_path}.")

        log_path = Path(log_path)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        log_path.write_text(json.dumps(log, indent=2), encoding="utf-8")
        log["actions"].append(f"Saved cleaning log to {log_path}.")

    return df, log


def print_cleaning_log(log: dict[str, Any]) -> None:
    """Pretty-print the cleaning log produced by :func:`clean_data`."""
    print("=" * 60)
    print("DATA CLEANING LOG")
    print("=" * 60)
    print(f"Rows in : {log['input_rows']:,}")
    print(f"Rows out: {log['output_rows']:,}")
    print("-" * 60)
    print("Decisions:")
    for i, action in enumerate(log["actions"], start=1):
        print(f"  {i}. {action}")
    print("=" * 60)
