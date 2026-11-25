"""
data_splitting.py
=================

Week 1 — Step 3: stratified 80/20 train-test split.

Why stratified?
---------------
The target is imbalanced (35% risk / 65% no-risk). A *random* split could
shift those proportions between train and test, which would make the
evaluation noisy. Stratification guarantees both splits keep the same
35/65 class mix as the full dataset.

Reproducibility
---------------
``random_state=42`` fixes the RNG, so every run on every machine produces the
identical split. The saved ``train.csv`` / ``test.csv`` are the single source
of truth for all later weeks — the test set must never be used for training.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd
from sklearn.model_selection import train_test_split

from data_loader import REPO_ROOT, TARGET_COLUMN, save_dataframe

TRAIN_PATH = REPO_ROOT / "data" / "processed" / "train.csv"
TEST_PATH = REPO_ROOT / "data" / "processed" / "test.csv"

TEST_SIZE = 0.2      # 20% held out for evaluation
RANDOM_STATE = 42    # fixes the split so results are reproducible


def split_data(
    df: pd.DataFrame,
    target: str = TARGET_COLUMN,
    test_size: float = TEST_SIZE,
    random_state: int = RANDOM_STATE,
    save: bool = True,
    train_path: str | Path = TRAIN_PATH,
    test_path: str | Path = TEST_PATH,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Split the dataset into stratified train (80%) and test (20%) sets.

    Parameters
    ----------
    df : pd.DataFrame
        Cleaned dataset containing the target column.
    target : str
        Name of the binary target column.
    test_size : float
        Fraction of rows reserved for testing (0.2 = 20%).
    random_state : int
        Seed for reproducibility.
    save : bool
        Persist train/test CSVs into ``data/processed/`` (default True).
    train_path, test_path : str or Path
        Output locations.

    Returns
    -------
    (train_df, test_df)
        Both frames include the target column.

    Raises
    ------
    ValueError
        If the target column is missing or the split would be degenerate.
    """
    if not isinstance(df, pd.DataFrame):
        raise TypeError("split_data expects a pandas DataFrame.")
    if target not in df.columns:
        raise ValueError(f"Target column '{target}' not found in the dataset.")
    if not 0.0 < test_size < 1.0:
        raise ValueError(f"test_size must be between 0 and 1, got {test_size}.")

    features = df.drop(columns=[target])

    train_x, test_x, train_y, test_y = train_test_split(
        features,
        df[target],
        test_size=test_size,
        random_state=random_state,
        stratify=df[target],   # keeps the 35/65 class ratio in both splits
    )

    # Recombine features + target so each saved CSV is self-contained.
    train_df = train_x.copy()
    train_df[target] = train_y.to_numpy()
    train_df = train_df.reset_index(drop=True)

    test_df = test_x.copy()
    test_df[target] = test_y.to_numpy()
    test_df = test_df.reset_index(drop=True)

    # Guard rail: the two splits must not share any row index/position.
    if len(train_df) + len(test_df) != len(df):
        raise RuntimeError("Split lost rows - train + test must equal the input size.")

    if save:
        save_dataframe(train_df, train_path)
        save_dataframe(test_df, test_path)

    return train_df, test_df


def summarise_split(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    target: str = TARGET_COLUMN,
) -> dict[str, Any]:
    """Compare sizes and class balance of the two splits (for logging)."""
    def ratio(frame: pd.DataFrame) -> float:
        return float(frame[target].mean()) if len(frame) else float("nan")

    summary = {
        "train_rows": int(len(train_df)),
        "test_rows": int(len(test_df)),
        "train_positive_rate": round(ratio(train_df), 4),
        "test_positive_rate": round(ratio(test_df), 4),
        "train_share": round(len(train_df) / (len(train_df) + len(test_df)), 4),
        "test_share": round(len(test_df) / (len(train_df) + len(test_df)), 4),
    }
    return summary


def print_split_summary(summary: dict[str, Any]) -> None:
    """Pretty-print the output of :func:`summarise_split`."""
    print("=" * 60)
    print("TRAIN / TEST SPLIT")
    print("=" * 60)
    print(f"Train rows : {summary['train_rows']:,} ({summary['train_share']:.1%})")
    print(f"Test rows  : {summary['test_rows']:,} ({summary['test_share']:.1%})")
    print(f"Train risk rate: {summary['train_positive_rate']:.4f}")
    print(f"Test  risk rate: {summary['test_positive_rate']:.4f}")
    print("(both should be ~ 0.3500 - stratification worked)")
    print("=" * 60)
