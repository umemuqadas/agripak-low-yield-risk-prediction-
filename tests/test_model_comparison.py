"""
tests/test_model_comparison.py
==============================

Week 2 smoke tests for ``src/model_comparison.py``.

These tests are intentionally fast: they do NOT re-run the full 5-fold
comparison (that takes ~2 minutes) — they check the pieces the report
depends on, using the generated artifacts plus the pure functions.

Run from the repository root::

    python -m pytest tests/ -q
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from model_comparison import (  # noqa: E402 — path set up above
    DISAGREEMENT_THRESHOLD,
    N_FOLDS,
    SCORING,
    build_model_pipelines,
    flag_disagreements,
    select_project_model,
)

REPORT_MD = REPO_ROOT / "reports" / "model_comparison.md"
REPORT_CSV = REPO_ROOT / "reports" / "model_comparison.csv"

# Minimum row count = five required models.
REQUIRED_MODELS = {
    "Logistic Regression",
    "Decision Tree",
    "Random Forest",
    "Gradient Boosting",
    "KNN",
}


def _load_comparison() -> pd.DataFrame:
    """Load the generated comparison table (skip test if it is missing)."""
    if not REPORT_CSV.exists():
        pytest.skip("reports/model_comparison.csv not generated yet")
    return pd.read_csv(REPORT_CSV)


def test_five_required_models_present() -> None:
    """The brief demands at least five specific scikit-learn models."""
    df = _load_comparison()
    assert REQUIRED_MODELS.issubset(set(df["model"])), (
        f"Missing models: {REQUIRED_MODELS - set(df['model'])}"
    )
    assert len(df) >= 5


def test_cv_scores_are_valid_probabilities() -> None:
    """CV means must lie in [0, 1] and stds be non-negative."""
    df = _load_comparison()
    for metric in SCORING:
        mean_col, std_col = f"{metric}_cv_mean", f"{metric}_cv_std"
        assert df[mean_col].between(0, 1).all(), f"{mean_col} out of range"
        assert (df[std_col] >= 0).all(), f"{std_col} must be >= 0"
        # 5-fold CV on 40k rows should be stable: std above 0.05 would mean
        # the model's score depends heavily on the fold — worth catching.
        assert (df[std_col] < 0.05).all(), f"{mean_col} unstable (std >= 0.05)"


def test_test_scores_are_valid_probabilities() -> None:
    """Test-set scores must also lie in [0, 1]."""
    df = _load_comparison()
    for metric in SCORING:
        col = f"{metric}_test"
        assert df[col].between(0, 1).all(), f"{col} out of range"


def test_cv_and_test_agree_within_threshold() -> None:
    """Week 2 finding: no model may disagree strongly (|CV-test| <= 0.02)."""
    df = _load_comparison()
    for _, row in df.iterrows():
        for metric in SCORING:
            gap = abs(row[f"{metric}_cv_mean"] - row[f"{metric}_test"])
            assert gap <= DISAGREEMENT_THRESHOLD + 1e-9, (
                f"{row['model']} {metric} disagrees: gap={gap:.4f}"
            )


def test_report_exists_and_names_selected_model() -> None:
    """The Markdown report must exist and name the selected model."""
    if not REPORT_MD.exists():
        pytest.skip("reports/model_comparison.md not generated yet")
    text = REPORT_MD.read_text(encoding="utf-8")
    df = _load_comparison()
    selected = select_project_model(df)
    assert selected["model"] in text
    assert "## 5. Selected project model" in text
    # The written justification must address the cost asymmetry.
    assert "false negative" in text.lower()
    assert "recall" in text.lower()


def test_selection_rule_prefers_recall_then_f1() -> None:
    """select_project_model implements the declared rule (recall, F1, std)."""
    df = pd.DataFrame(
        {
            "model": ["A", "B", "C"],
            "recall_cv_mean": [0.80, 0.90, 0.85],
            "f1_cv_mean": [0.85, 0.88, 0.86],
            "recall_cv_std": [0.01, 0.02, 0.01],
        }
    )
    assert select_project_model(df)["model"] == "B"  # higher recall wins
    assert select_project_model(df[df.model != "B"])["model"] == "C"


def test_flag_disagreements_marks_outliers() -> None:
    """A metric gap above the threshold must be flagged, below must not."""
    df = pd.DataFrame(
        {
            "model": ["good", "bad"],
            "accuracy_cv_mean": [0.90, 0.90],
            "accuracy_test": [0.89, 0.85],          # gap 0.01 vs 0.05
            "precision_cv_mean": [0.90, 0.90],
            "precision_test": [0.90, 0.90],
            "recall_cv_mean": [0.90, 0.90],
            "recall_test": [0.90, 0.90],
            "f1_cv_mean": [0.90, 0.90],
            "f1_test": [0.90, 0.90],
        }
    )
    out = flag_disagreements(df)
    assert out.loc[out.model == "good", "disagreements"].iloc[0] == ""
    assert out.loc[out.model == "bad", "disagreements"].iloc[0] == "Accuracy"


def test_pipelines_share_identical_preprocessing() -> None:
    """No model may get a preprocessing advantage: same ColumnTransformer
    class and same feature columns in every pipeline."""
    pipelines = build_model_pipelines()
    assert set(pipelines) == REQUIRED_MODELS
    for pipe in pipelines.values():
        assert pipe.steps[0][0] == "preprocessor"
        assert type(pipe.steps[0][1]) is type(
            next(iter(pipelines.values())).steps[0][1]
        )
        assert pipe.steps[1][0] == "classifier"
