"""
main.py
=======

Week 1 end-to-end runner.

Runs the complete pipeline in order and writes the reports:

    load  ->  inspect  ->  clean  ->  split  ->  train  ->  evaluate  ->  leak-check
                                                                        |
                                          reports/baseline_results.md, reports/leakage_report.md

Usage (from the repository root)::

    python src/main.py

Every stage is logged, and any failure exits with a clear message and a
non-zero exit code so it can be caught by a scheduler or CI job.
"""

from __future__ import annotations

import argparse
import logging
import sys
import time
from pathlib import Path
from typing import Any

from data_cleaning import clean_data, print_cleaning_log
from data_loader import (
    DEFAULT_RAW_PATH,
    TARGET_COLUMN,
    inspect_dataset,
    load_raw_data,
    print_inspection,
)
from data_splitting import print_split_summary, split_data, summarise_split
from evaluation import (
    evaluate_model,
    plot_confusion_matrix,
    print_metrics,
    write_baseline_report,
)
from leakage_check import (
    print_leakage_summary,
    run_leakage_check,
    write_leakage_report,
)
from train import FEATURE_COLUMNS, get_coefficients, train_model

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-7s | %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("agripak")


def run_pipeline(raw_path: Path = DEFAULT_RAW_PATH) -> dict[str, Any]:
    """
    Execute the full Week 1 pipeline.

    Returns a dictionary with the artifacts of the run (metrics, summaries,
    report paths) so callers can inspect or re-use them.
    """
    started = time.time()
    results: dict[str, Any] = {}

    # ---- Stage 1: load ---------------------------------------------------
    logger.info("Stage 1/7 - loading raw data from %s", raw_path)
    raw_df = load_raw_data(raw_path)
    summary = inspect_dataset(raw_df)
    print_inspection(summary)
    logger.info("Loaded %s rows x %s columns", *summary["shape"])

    # ---- Stage 2: clean --------------------------------------------------
    logger.info("Stage 2/7 - validating and cleaning")
    clean_df, cleaning_log = clean_data(raw_df, save=True)
    print_cleaning_log(cleaning_log)
    results["cleaning_log"] = cleaning_log

    # ---- Stage 3: split --------------------------------------------------
    logger.info("Stage 3/7 - stratified 80/20 train-test split (random_state=42)")
    train_df, test_df = split_data(clean_df, target=TARGET_COLUMN, save=True)
    split_summary = summarise_split(train_df, test_df, target=TARGET_COLUMN)
    print_split_summary(split_summary)
    results["split_summary"] = split_summary

    # ---- Stage 4: train --------------------------------------------------
    logger.info("Stage 4/7 - fitting Logistic Regression baseline on TRAIN only")
    X_train = train_df[FEATURE_COLUMNS]
    y_train = train_df[TARGET_COLUMN]
    model = train_model(X_train, y_train)
    coefficients = get_coefficients(model)
    logger.info("Model fitted on %s training rows", len(X_train))
    results["coefficients"] = coefficients

    # ---- Stage 5: evaluate ----------------------------------------------
    logger.info("Stage 5/7 - evaluating on the held-out TEST set")
    X_test = test_df[FEATURE_COLUMNS]
    y_test = test_df[TARGET_COLUMN]
    metrics = evaluate_model(model, X_test, y_test,
                             feature_columns=FEATURE_COLUMNS)
    print_metrics(metrics)
    matrix_path = plot_confusion_matrix(metrics["confusion_matrix"])
    logger.info("Confusion matrix saved to %s", matrix_path)

    report_path = write_baseline_report(metrics, coefficients, split_summary)
    logger.info("Baseline report written to %s", report_path)
    results["metrics"] = metrics
    results["baseline_report"] = report_path

    # ---- Stage 6: leakage check -----------------------------------------
    logger.info("Stage 6/7 - leakage sanity check (correlation screen)")
    # NOTE: this is a read-only statistical audit of the dataset, not model
    # training, so running it on the full cleaned data does not leak test
    # information into the model.
    leakage = run_leakage_check(clean_df, target=TARGET_COLUMN)
    print_leakage_summary(leakage)
    leakage_path = write_leakage_report(leakage)
    logger.info("Leakage report written to %s", leakage_path)
    results["leakage"] = leakage
    results["leakage_report"] = leakage_path

    # ---- Stage 7: done ---------------------------------------------------
    elapsed = time.time() - started
    logger.info("Pipeline finished in %.1fs", elapsed)
    results["elapsed_seconds"] = round(elapsed, 2)
    return results


def main(argv: list[str] | None = None) -> int:
    """CLI entry point. Returns 0 on success, 1 on failure."""
    parser = argparse.ArgumentParser(
        description="AgriPak Week 1 pipeline: clean -> split -> train -> "
                    "evaluate -> leakage check.",
    )
    parser.add_argument(
        "--raw-path",
        type=Path,
        default=DEFAULT_RAW_PATH,
        help="Path to crop_data.csv (default: data/raw/crop_data.csv)",
    )
    args = parser.parse_args(argv)

    try:
        run_pipeline(raw_path=args.raw_path)
    except FileNotFoundError as exc:
        logger.error("INPUT ERROR: %s", exc)
        return 1
    except ValueError as exc:
        logger.error("VALIDATION ERROR: %s", exc)
        return 1
    except Exception:                     # noqa: BLE001 — last-resort guard
        logger.exception("UNEXPECTED ERROR - pipeline aborted")
        return 1

    logger.info("SUCCESS - all Week 1 stages completed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
