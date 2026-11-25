"""
evaluation.py
=============

Week 1 — Step 5: score the baseline model on the held-out test set.

The test set is used **once**, for evaluation only. Nothing here is ever fed
back into training.

Outputs
-------
* accuracy / precision / recall / F1-score
* confusion matrix (printed, plotted, and saved to ``reports/``)
* classification report
* ``reports/baseline_results.md`` — a written report with real numbers and
  an explanation of every metric in the agricultural context.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib

# Headless backend so the script works on servers / CI without a display.
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

from data_loader import REPO_ROOT

REPORT_PATH = REPO_ROOT / "reports" / "baseline_results.md"
CONFUSION_MATRIX_PATH = REPO_ROOT / "reports" / "confusion_matrix.png"

# Business cost of each error type, used when explaining the metrics.
ERROR_MEANING = {
    "true_negative": "Correctly cleared field — farmer plans normally.",
    "true_positive": "Correctly flagged field — farmer can intervene before harvest.",
    "false_positive": "Field flagged but would have yielded fine — "
                      "unnecessary cost of extra fertilizer/irrigation or inspection.",
    "false_negative": "Field NOT flagged but suffers low yield — "
                      "the expensive miss: lost harvest with no warning.",
}


def evaluate_model(
    model: Any,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    feature_columns: list[str] | None = None,
) -> dict[str, Any]:
    """
    Compute all Week 1 evaluation metrics on the held-out test set.

    Parameters
    ----------
    model : fitted estimator or Pipeline
    X_test, y_test : test features and true labels
    feature_columns : optional explicit column list to score on

    Returns
    -------
    dict with keys: accuracy, precision, recall, f1, confusion_matrix,
    classification_report, report_text, predictions.
    """
    if len(X_test) == 0:
        raise ValueError("Test set is empty - nothing to evaluate.")

    X = X_test[feature_columns] if feature_columns else X_test

    y_pred = model.predict(X)

    metrics = {
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "precision": float(precision_score(y_test, y_pred, zero_division=0)),
        "recall": float(recall_score(y_test, y_pred, zero_division=0)),
        "f1": float(f1_score(y_test, y_pred, zero_division=0)),
        "confusion_matrix": confusion_matrix(y_test, y_pred),
        "classification_report": classification_report(
            y_test, y_pred, target_names=["No risk (0)", "Low risk (1)"],
            zero_division=0,
        ),
        "report_text": None,      # filled below
        "predictions": y_pred,
        "n_test": int(len(y_test)),
        "positive_rate": float(y_test.mean()),
    }
    metrics["report_text"] = metrics["classification_report"]
    return metrics


def print_metrics(metrics: dict[str, Any]) -> None:
    """Print the headline metrics, confusion matrix and classification report."""
    print("=" * 60)
    print("BASELINE MODEL EVALUATION (held-out test set)")
    print("=" * 60)
    print(f"Test rows          : {metrics['n_test']:,}")
    print(f"Actual risk rate   : {metrics['positive_rate']:.4f}")
    print("-" * 60)
    print(f"Accuracy  : {metrics['accuracy']:.4f}")
    print(f"Precision : {metrics['precision']:.4f}")
    print(f"Recall    : {metrics['recall']:.4f}")
    print(f"F1-score  : {metrics['f1']:.4f}")
    print("-" * 60)
    print("Confusion matrix [rows = actual, cols = predicted]:")
    print(metrics["confusion_matrix"])
    print("-" * 60)
    print(metrics["classification_report"])
    print("=" * 60)


def plot_confusion_matrix(
    matrix: Any,
    save_path: str | Path = CONFUSION_MATRIX_PATH,
) -> Path:
    """Render a labelled confusion-matrix heatmap and save it as a PNG."""
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(6, 4.5))
    sns.heatmap(
        matrix,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["No risk (0)", "Low risk (1)"],
        yticklabels=["No risk (0)", "Low risk (1)"],
        ax=ax,
    )
    ax.set_xlabel("Predicted label")
    ax.set_ylabel("True label")
    ax.set_title("Logistic Regression baseline — confusion matrix")
    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)
    return save_path


def _confusion_numbers(matrix: Any) -> dict[str, int]:
    """Split a 2x2 confusion matrix into named counts."""
    tn, fp, fn, tp = matrix.ravel()
    return {
        "true_negative": int(tn),
        "false_positive": int(fp),
        "false_negative": int(fn),
        "true_positive": int(tp),
    }


def write_baseline_report(
    metrics: dict[str, Any],
    coefficients: pd.DataFrame,
    split_summary: dict[str, Any],
    path: str | Path = REPORT_PATH,
) -> Path:
    """
    Write ``reports/baseline_results.md`` containing the real numbers produced
    by this run plus the agricultural interpretation of each metric.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    counts = _confusion_numbers(metrics["confusion_matrix"])
    top = coefficients.head(10)

    lines: list[str] = []
    lines.append("# Baseline Model Results — Logistic Regression\n")
    lines.append("_Generated automatically by `src/evaluation.py`. "
                 "All numbers are measured, not estimated._\n")

    lines.append("## 1. Experiment setup\n")
    lines.append("| Item | Value |")
    lines.append("|---|---|")
    lines.append("| Model | `LogisticRegression(max_iter=1000, random_state=42)` |")
    lines.append("| Preprocessing | `ColumnTransformer` "
                 "(OneHotEncoder + StandardScaler + passthrough) |")
    lines.append("| Split | 80% train / 20% test, stratified, `random_state=42` |")
    lines.append(f"| Training rows | {split_summary['train_rows']:,} |")
    lines.append(f"| Test rows | {metrics['n_test']:,} |")
    lines.append(f"| Risk rate in test set | {metrics['positive_rate']:.4f} |")
    lines.append("| Features | region, soil_type, crop, rainfall_mm, "
                 "temperature_c, fertilizer_used, irrigation_used, "
                 "weather_condition, days_to_harvest |")
    lines.append(f"| Target | low_yield_risk (1 = low-yield risk) |\n")

    lines.append("## 2. Headline metrics\n")
    lines.append("| Metric | Score |")
    lines.append("|---|---|")
    lines.append(f"| Accuracy | **{metrics['accuracy']:.4f}** |")
    lines.append(f"| Precision | **{metrics['precision']:.4f}** |")
    lines.append(f"| Recall | **{metrics['recall']:.4f}** |")
    lines.append(f"| F1-score | **{metrics['f1']:.4f}** |\n")

    lines.append("### What these numbers mean on the farm\n")
    lines.append(
        f"- **Accuracy ({metrics['accuracy']:.4f})** — the share of all "
        f"{metrics['n_test']:,} test fields the model labelled correctly. "
        "Useful as a headline, but with a 35% risk rate a model that always "
        "predicted 'no risk' would already score 0.65, so accuracy alone "
        "is not enough."
    )
    lines.append(
        f"- **Precision ({metrics['precision']:.4f})** — of the fields the "
        "model *flagged* as at risk, this share really were. Low precision "
        "means farmers waste resources inspecting healthy fields."
    )
    lines.append(
        f"- **Recall ({metrics['recall']:.4f})** — of the fields that really "
        "were at risk, this share were caught. Low recall means genuinely "
        "failing fields slip through unreported — usually the costliest error "
        "in agriculture."
    )
    lines.append(
        f"- **F1-score ({metrics['f1']:.4f})** — the harmonic mean of precision "
        "and recall; the single best number to compare models with when the "
        "classes are 35/65.\n"
    )

    lines.append("## 3. Confusion matrix\n")
    lines.append("| | Predicted: No risk | Predicted: Low risk |")
    lines.append("|---|---|---|")
    lines.append(f"| **Actual: No risk** | {counts['true_negative']} "
                 f"| {counts['false_positive']} |")
    lines.append(f"| **Actual: Low risk** | {counts['false_negative']} "
                 f"| {counts['true_positive']} |\n")
    lines.append(f"![Confusion matrix](confusion_matrix.png)\n")

    lines.append("### Reading each cell\n")
    for key, label in [
        ("true_negative", "True negatives"),
        ("true_positive", "True positives"),
        ("false_positive", "False positives"),
        ("false_negative", "False negatives"),
    ]:
        lines.append(f"- **{label} ({counts[key]:,})** \u2014 {ERROR_MEANING[key]}")

    lines.append("\n## 4. Classification report\n")
    lines.append("```")
    lines.append(metrics["classification_report"].rstrip())
    lines.append("```\n")

    lines.append("## 5. Top model coefficients\n")
    lines.append("Coefficients are on the standardised scale, so they are "
                 "directly comparable. Negative = lowers predicted risk.\n")
    lines.append("| Feature | Coefficient | Odds ratio |")
    lines.append("|---|---|---|")
    for _, row in top.iterrows():
        lines.append(f"| {row['feature']} | {row['coefficient']:+.4f} "
                     f"| {row['odds_ratio']:.4f} |")
    lines.append("")

    path.write_text("\n".join(lines), encoding="utf-8")
    return path
