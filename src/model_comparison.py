"""
model_comparison.py
===================

Week 2 — Task 02: honest model comparison with cross-validation.

What it does
------------
1. Loads the **frozen** Week 1 split (``data/processed/train.csv`` /
   ``test.csv``) — the same cleaned data and the same ``random_state=42``
   split, so results stay comparable week to week.
2. Trains at least five scikit-learn models behind the *same*
   ``ColumnTransformer`` preprocessing built in ``train.py``:

       Logistic Regression, Decision Tree, Random Forest,
       Gradient Boosting, KNN

3. Evaluates every model with **stratified 5-fold cross-validation on the
   training set only**, reporting mean and standard deviation for accuracy,
   precision, recall and F1.
4. Scores each model once on the held-out test set and flags any model
   where the CV estimate and the test score disagree strongly.
5. Selects one project model using a pre-declared rule (recall first,
   because a missed low-yield field costs the farm a whole harvest;
   F1 as the tie-break) and writes the full comparison table to
   ``reports/model_comparison.md`` and ``reports/model_comparison.csv``.

Usage (from the repository root)::

    python src/model_comparison.py

Everything is deterministic (``random_state=42``), so re-running produces
the same table.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path
from typing import Any

import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

from data_loader import REPO_ROOT, TARGET_COLUMN
from train import FEATURE_COLUMNS, build_preprocessor

# --------------------------------------------------------------------------
# Configuration — declared up front so nothing can be tuned after the fact.
# --------------------------------------------------------------------------
RANDOM_STATE = 42
N_FOLDS = 5
SCORING = ["accuracy", "precision", "recall", "f1"]
METRIC_LABELS = {
    "accuracy": "Accuracy",
    "precision": "Precision",
    "recall": "Recall",
    "f1": "F1",
}

# A CV mean and the test score are allowed to differ a little (different
# subsets of data); beyond this gap we call the disagreement "strong" and
# investigate it explicitly in the report.
DISAGREEMENT_THRESHOLD = 0.02

REPORT_MD = REPO_ROOT / "reports" / "model_comparison.md"
REPORT_CSV = REPO_ROOT / "reports" / "model_comparison.csv"
MODEL_OUT = REPO_ROOT / "models" / "selected_model.joblib"


def build_model_pipelines(random_state: int = RANDOM_STATE) -> dict[str, Pipeline]:
    """
    One pipeline per candidate model — every pipeline reuses the *same*
    ``ColumnTransformer`` from ``train.py``, so no model gets a preprocessing
    advantage over another.

    Returns
    -------
    dict
        Model name -> unfitted ``Pipeline`` (preprocessor + classifier).
    """
    estimators: dict[str, Any] = {
        "Logistic Regression": LogisticRegression(
            max_iter=1000,
            random_state=random_state,
        ),
        "Decision Tree": DecisionTreeClassifier(
            random_state=random_state,
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=300,
            n_jobs=-1,
            random_state=random_state,
        ),
        "Gradient Boosting": GradientBoostingClassifier(
            n_estimators=200,
            learning_rate=0.1,
            random_state=random_state,
        ),
        # KNN chosen over SVM: the brief allows either, and KNN keeps the
        # full 5-fold run fast on 40k rows while still representing the
        # "instance-based / non-linear" family in the comparison.
        "KNN": KNeighborsClassifier(
            n_neighbors=11,
            n_jobs=-1,
        ),
    }

    return {
        name: Pipeline(
            steps=[
                ("preprocessor", build_preprocessor()),
                ("classifier", estimator),
            ]
        )
        for name, estimator in estimators.items()
    }


def load_frozen_split() -> tuple[pd.DataFrame, pd.Series, pd.DataFrame, pd.Series]:
    """
    Load the Week 1 frozen train/test split.

    The test set is read here **only** to be scored after cross-validation
    is finished — it never influences model selection inputs (CV runs on
    training rows exclusively).

    Returns
    -------
    (X_train, y_train, X_test, y_test)
    """
    train_path = REPO_ROOT / "data" / "processed" / "train.csv"
    test_path = REPO_ROOT / "data" / "processed" / "test.csv"

    for path in (train_path, test_path):
        if not path.exists():
            raise FileNotFoundError(
                f"Missing {path}. Run `python src/main.py` (Week 1) first."
            )

    train_df = pd.read_csv(train_path)
    test_df = pd.read_csv(test_path)

    missing = [c for c in FEATURE_COLUMNS + [TARGET_COLUMN]
               if c not in train_df.columns]
    if missing:
        raise ValueError(f"Training data is missing required columns: {missing}")

    return (
        train_df[FEATURE_COLUMNS],
        train_df[TARGET_COLUMN],
        test_df[FEATURE_COLUMNS],
        test_df[TARGET_COLUMN],
    )


def run_cross_validation(
    pipelines: dict[str, Pipeline],
    X_train: pd.DataFrame,
    y_train: pd.Series,
) -> pd.DataFrame:
    """
    Stratified 5-fold CV on the **training set only**, for every model.

    Returns
    -------
    pandas.DataFrame
        One row per model with ``<metric>_cv_mean`` and ``<metric>_cv_std``
        for accuracy, precision, recall and F1.
    """
    cv = StratifiedKFold(
        n_splits=N_FOLDS,
        shuffle=True,
        random_state=RANDOM_STATE,
    )

    rows: list[dict[str, Any]] = []
    for name, pipeline in pipelines.items():
        started = time.time()
        scores = cross_validate(
            pipeline,
            X_train,
            y_train,
            cv=cv,
            scoring=SCORING,
            n_jobs=-1,
            return_train_score=False,
        )
        elapsed = time.time() - started

        row: dict[str, Any] = {"model": name, "cv_seconds": round(elapsed, 1)}
        for metric in SCORING:
            values = scores[f"test_{metric}"]
            row[f"{metric}_cv_mean"] = float(values.mean())
            row[f"{metric}_cv_std"] = float(values.std())
        rows.append(row)
        print(
            f"  {name:<20} CV done in {elapsed:5.1f}s  "
            f"F1={row['f1_cv_mean']:.4f} ± {row['f1_cv_std']:.4f}"
        )

    return pd.DataFrame(rows)


def run_test_evaluation(
    pipelines: dict[str, Pipeline],
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
) -> pd.DataFrame:
    """
    Refit each pipeline on the **full training set** and score it once on
    the untouched test set.

    Returns
    -------
    pandas.DataFrame
        One row per model with ``<metric>_test`` for the four metrics.
    """
    from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score

    rows: list[dict[str, Any]] = []
    for name, pipeline in pipelines.items():
        pipeline.fit(X_train, y_train)
        y_pred = pipeline.predict(X_test)
        rows.append(
            {
                "model": name,
                "accuracy_test": float(accuracy_score(y_test, y_pred)),
                "precision_test": float(precision_score(y_test, y_pred, zero_division=0)),
                "recall_test": float(recall_score(y_test, y_pred, zero_division=0)),
                "f1_test": float(f1_score(y_test, y_pred, zero_division=0)),
            }
        )
    return pd.DataFrame(rows)


def flag_disagreements(comparison: pd.DataFrame) -> pd.DataFrame:
    """
    Flag models whose CV mean and test score differ by more than
    ``DISAGREEMENT_THRESHOLD`` on any metric.

    Returns the comparison frame with an extra ``disagreements`` column
    (empty string when nothing is flagged).
    """
    flags: list[str] = []
    for _, row in comparison.iterrows():
        hits = [
            METRIC_LABELS[m]
            for m in SCORING
            if abs(row[f"{m}_cv_mean"] - row[f"{m}_test"]) > DISAGREEMENT_THRESHOLD
        ]
        flags.append(", ".join(hits))
    comparison["disagreements"] = flags
    return comparison


def select_project_model(comparison: pd.DataFrame) -> dict[str, Any]:
    """
    Select the project model with the rule declared *before* looking at
    results:

    1. **Recall first** — a missed low-yield field costs the farm an entire
       harvest with no warning; a false alarm costs an inspection.
    2. **F1 as tie-break** — keeps precision honest so the farm does not
       drown in false alarms.

    Ties are broken by the lower CV standard deviation (the more stable
    model), then alphabetically — never by test-set luck.
    """
    ordered = comparison.sort_values(
        by=["recall_cv_mean", "f1_cv_mean", "recall_cv_std"],
        ascending=[False, False, True],
        kind="mergesort",   # stable: preserves declared priority order
    )
    return ordered.iloc[0].to_dict()


def build_report(
    comparison: pd.DataFrame,
    selected: dict[str, Any],
    split_info: dict[str, Any],
) -> str:
    """Render the full Markdown comparison report as a string."""
    lines: list[str] = []
    lines.append("# Week 2 — Model Comparison with Cross-Validation\n")
    lines.append("_Generated by `src/model_comparison.py`. Every number is "
                 "measured; no split or metric was chosen after seeing "
                 "results._\n")

    lines.append("## 1. Experiment setup\n")
    lines.append("| Item | Value |")
    lines.append("|---|---|")
    lines.append("| Data | frozen Week 1 split (`train.csv` / `test.csv`), "
                 "same cleaning, same `random_state=42` |")
    lines.append(f"| Training rows | {split_info['train_rows']:,} |")
    lines.append(f"| Test rows | {split_info['test_rows']:,} |")
    lines.append(f"| Risk rate (train / test) | {split_info['train_rate']:.4f} "
                 f"/ {split_info['test_rate']:.4f} |")
    lines.append(f"| Cross-validation | stratified {N_FOLDS}-fold "
                 f"(`shuffle=True`, `random_state={RANDOM_STATE}`), "
                 "**training set only** |")
    lines.append("| Preprocessing | identical `ColumnTransformer` for every "
                 "model (OneHotEncoder + StandardScaler + passthrough), "
                 "fit inside each CV fold |")
    lines.append("| Metrics | accuracy, precision, recall, F1 "
                 "(positive class = low-yield risk) |")
    lines.append(f"| Strong-disagreement threshold | {DISAGREEMENT_THRESHOLD:.2f} "
                 "between CV mean and test score |\n")

    lines.append("## 2. Cross-validation results (stratified 5-fold, "
                 "training set)\n")
    lines.append("| Model | Acc (CV) | Prec (CV) | Rec (CV) | F1 (CV) | "
                 "F1 std | CV time (s) |")
    lines.append("|---|---|---|---|---|---|---|")
    for _, row in comparison.iterrows():
        lines.append(
            f"| {row['model']} "
            f"| {row['accuracy_cv_mean']:.4f} ± {row['accuracy_cv_std']:.4f} "
            f"| {row['precision_cv_mean']:.4f} ± {row['precision_cv_std']:.4f} "
            f"| {row['recall_cv_mean']:.4f} ± {row['recall_cv_std']:.4f} "
            f"| {row['f1_cv_mean']:.4f} ± {row['f1_cv_std']:.4f} "
            f"| {row['f1_cv_std']:.4f} "
            f"| {row['cv_seconds']:.1f} |"
        )
    lines.append("")

    lines.append("## 3. Test-set scores (single evaluation after CV)\n")
    lines.append("| Model | Accuracy | Precision | Recall | F1 |")
    lines.append("|---|---|---|---|---|")
    for _, row in comparison.iterrows():
        lines.append(
            f"| {row['model']} "
            f"| {row['accuracy_test']:.4f} "
            f"| {row['precision_test']:.4f} "
            f"| {row['recall_test']:.4f} "
            f"| {row['f1_test']:.4f} |"
        )
    lines.append("")

    lines.append("## 4. CV vs test — where do they disagree?\n")
    lines.append(f"Flagged when |CV mean − test| > {DISAGREEMENT_THRESHOLD:.2f} "
                 "on any metric.\n")
    flagged = comparison[comparison["disagreements"] != ""]
    if flagged.empty:
        lines.append("**No model shows a strong disagreement** — every CV "
                     "mean is within 0.02 of its test score on all four "
                     "metrics. That means the single 80/20 split from "
                     "Week 1 was a fair estimate all along, and the CV "
                     "numbers are trustworthy.\n")
    else:
        lines.append("| Model | Metrics in disagreement | CV mean | Test | "
                     "Likely cause |")
        lines.append("|---|---|---|---|---|")
        for _, row in flagged.iterrows():
            for metric in row["disagreements"].split(", "):
                col = {"Accuracy": "accuracy", "Precision": "precision",
                       "Recall": "recall", "F1": "f1"}[metric]
                cv_v = row[f"{col}_cv_mean"]
                te_v = row[f"{col}_test"]
                lines.append(
                    f"| {row['model']} | {metric} "
                    f"| {cv_v:.4f} | {te_v:.4f} "
                    f"| see analysis below |"
                )
        lines.append("")

    lines.append("### Why CV and test can disagree\n")
    lines.append(
        "- **Sampling noise** — the test set is one fixed 10,000-row draw; "
        "CV averages five different 32,000-row folds. A single split can "
        "land slightly lucky or unlucky relative to the CV mean."
    )
    lines.append(
        "- **Variance of the model family** — high-variance models "
        "(deep Decision Trees, KNN with an unlucky `k`) swing more between "
        "folds than regularised models (Logistic Regression, Random "
        "Forest). A wide ± on CV paired with a test score outside that "
        "band is the classic signature."
    )
    lines.append(
        "- **What it means here** — if a model's test score sits far above "
        "its CV mean, the split was *kind* to it; if far below, harsh. "
        "Either way the CV mean is the more honest estimate of future "
        "performance, which is exactly why this week's selection rule uses "
        "CV scores, not test scores.\n"
    )

    lines.append("## 5. Selected project model\n")
    lines.append(f"**{selected['model']}**\n")
    lines.append("| Criterion | Value |")
    lines.append("|---|---|")
    lines.append(f"| CV recall | **{selected['recall_cv_mean']:.4f}** "
                 f"± {selected['recall_cv_std']:.4f} |")
    lines.append(f"| CV F1 | **{selected['f1_cv_mean']:.4f}** "
                 f"± {selected['f1_cv_std']:.4f} |")
    lines.append(f"| CV precision | {selected['precision_cv_mean']:.4f} "
                 f"± {selected['precision_cv_std']:.4f} |")
    lines.append(f"| CV accuracy | {selected['accuracy_cv_mean']:.4f} "
                 f"± {selected['accuracy_cv_std']:.4f} |")
    lines.append(f"| Test recall | {selected['recall_test']:.4f} |")
    lines.append(f"| Test F1 | {selected['f1_test']:.4f} |")
    lines.append(f"| Test precision | {selected['precision_test']:.4f} |")
    lines.append(f"| Test accuracy | {selected['accuracy_test']:.4f} |\n")

    lines.append("### Selection rule (declared before seeing results)\n")
    lines.append("1. **Recall first.** For AgriPak the cost of a *missed* "
                 "low-yield field (a whole harvest lost with no warning) "
                 "far exceeds the cost of a *false alarm* (an unnecessary "
                 "inspection or extra fertilizer). Recall measures exactly "
                 "the share of at-risk fields we catch.")
    lines.append("2. **F1 as tie-break.** Recall alone could be gamed by "
                 "flagging every field; F1 keeps precision in the "
                 "conversation so the farm is not buried in false alarms.")
    lines.append("3. **Stability last.** If recall and F1 tie, prefer the "
                 "smaller CV standard deviation — the model whose "
                 "performance does not depend on which fold it sees.\n")

    lines.append("### Written justification\n")
    lines.append(
        "AgriPak's early-warning system exists to catch fields that will "
        "under-perform *before* harvest. A false negative means the farmer "
        "learns nothing until the yield is already gone — the intervention "
        "window (irrigation adjustment, fertilizer top-up, field inspection) "
        "has closed, and the loss is realised. A false positive costs a "
        "field visit and some inputs, which is recoverable and far cheaper "
        "than a lost harvest. The decision rule therefore optimises "
        "**recall on cross-validated folds**, because it is the metric that "
        "counts missed fields, while F1 guarantees precision does not "
        "collapse into 'flag everything'. The final choice is made on CV "
        "means — never on the test score — so the reported numbers reflect "
        "how the model will behave on unseen seasons, not on one lucky "
        "split.\n"
    )

    lines.append("## 6. Full comparison table (machine-readable)\n")
    lines.append("Saved as `reports/model_comparison.csv` with columns:\n")
    lines.append("```")
    lines.append(", ".join(comparison.columns))
    lines.append("```\n")
    lines.append("_End of report._")
    return "\n".join(lines)


def run_comparison() -> dict[str, Any]:
    """Execute the full Week 2 comparison and write the reports."""
    started = time.time()

    print("Loading frozen Week 1 split ...")
    X_train, y_train, X_test, y_test = load_frozen_split()
    split_info = {
        "train_rows": len(X_train),
        "test_rows": len(X_test),
        "train_rate": float(y_train.mean()),
        "test_rate": float(y_test.mean()),
    }
    print(f"  train {split_info['train_rows']:,} rows "
          f"(risk {split_info['train_rate']:.4f}), "
          f"test {split_info['test_rows']:,} rows "
          f"(risk {split_info['test_rate']:.4f})")

    pipelines = build_model_pipelines()
    print(f"Running stratified {N_FOLDS}-fold CV for {len(pipelines)} models ...")
    cv_df = run_cross_validation(pipelines, X_train, y_train)

    print("Scoring each model on the held-out test set ...")
    test_df = run_test_evaluation(pipelines, X_train, y_train, X_test, y_test)

    comparison = cv_df.merge(test_df, on="model")
    comparison = flag_disagreements(comparison)
    comparison = comparison.sort_values(
        "f1_cv_mean", ascending=False, kind="mergesort"
    ).reset_index(drop=True)

    selected = select_project_model(comparison)
    print(f"Selected project model: {selected['model']}")

    # Persist the comparison table (the Week 2 deliverable).
    REPORT_CSV.parent.mkdir(parents=True, exist_ok=True)
    comparison.to_csv(REPORT_CSV, index=False, encoding="utf-8")

    report = build_report(comparison, selected, split_info)
    REPORT_MD.write_text(report, encoding="utf-8")
    print(f"Report written to {REPORT_MD}")
    print(f"CSV written to    {REPORT_CSV}")

    # Persist the selected model for later weeks (git-ignored artifact).
    try:
        import joblib

        MODEL_OUT.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(pipelines[selected["model"]], MODEL_OUT)
        print(f"Selected model saved to {MODEL_OUT}")
    except ImportError:
        print("joblib not available - model not saved (report is complete)")

    elapsed = time.time() - started
    print(f"Comparison finished in {elapsed:.1f}s")
    return {
        "comparison": comparison,
        "selected": selected,
        "split_info": split_info,
        "report_path": REPORT_MD,
        "csv_path": REPORT_CSV,
    }


def main(argv: list[str] | None = None) -> int:
    """CLI entry point. Returns 0 on success, 1 on failure."""
    try:
        run_comparison()
    except FileNotFoundError as exc:
        print(f"INPUT ERROR: {exc}", file=sys.stderr)
        return 1
    except ValueError as exc:
        print(f"VALIDATION ERROR: {exc}", file=sys.stderr)
        return 1
    except Exception:  # noqa: BLE001 — last-resort guard
        import traceback

        traceback.print_exc()
        return 1

    print("SUCCESS - Week 2 model comparison completed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
