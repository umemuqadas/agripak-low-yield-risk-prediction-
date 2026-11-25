"""
train.py
========

Week 1 — Step 4: preprocessing + Logistic Regression baseline.

Design notes
------------
* A single ``ColumnTransformer`` routes each feature group to the right
  transformer:

      region / soil_type / crop / weather_condition -> OneHotEncoder
      rainfall_mm / temperature_c / days_to_harvest -> StandardScaler
      fertilizer_used / irrigation_used             -> passthrough (already 0/1)

* Everything is wrapped in one ``Pipeline``. This is the main *leakage
  defence*: ``pipeline.fit(X_train, y_train)`` learns the scaler statistics
  and the one-hot categories from the **training data only**, and
  ``pipeline.predict(X_test)`` merely transforms. The test set can therefore
  never influence the preprocessing.

* ``handle_unknown="ignore"`` makes the encoder robust if a future test row
  contains a category that was absent during training.
"""

from __future__ import annotations

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from data_loader import CATEGORICAL_COLUMNS, NUMERIC_COLUMNS, TARGET_COLUMN

# The nine predictors allowed by the business brief (target excluded).
FEATURE_COLUMNS: list[str] = [
    "region",
    "soil_type",
    "crop",
    "rainfall_mm",
    "temperature_c",
    "fertilizer_used",
    "irrigation_used",
    "weather_condition",
    "days_to_harvest",
]

# Binary flags that are already encoded as 0/1 — no scaling needed.
BINARY_FEATURES: list[str] = ["fertilizer_used", "irrigation_used"]


def build_preprocessor() -> ColumnTransformer:
    """
    Build the ColumnTransformer used by the baseline pipeline.

    Returns
    -------
    sklearn.compose.ColumnTransformer
        Preprocessing only — safe to fit on training data exclusively.
    """
    preprocessor = ColumnTransformer(
        transformers=[
            # One-hot encode nominal categories; drop="first" is unnecessary
            # for LogisticRegression with regularisation, and keeping all
            # levels makes coefficient names easier to interpret.
            (
                "onehot",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                CATEGORICAL_COLUMNS,
            ),
            # Standardise continuous features so their coefficients are
            # comparable (and so gradient-based optimisation converges faster).
            (
                "scale",
                StandardScaler(),
                NUMERIC_COLUMNS,
            ),
            # Keep the 0/1 flags exactly as they are.
            (
                "binary",
                "passthrough",
                BINARY_FEATURES,
            ),
        ],
        remainder="drop",   # never leak the target or unused columns
        verbose_feature_names_out=False,
    )
    return preprocessor


def build_pipeline(random_state: int = 42) -> Pipeline:
    """
    Build the full baseline pipeline: preprocessing -> Logistic Regression.

    Parameters
    ----------
    random_state : int
        Seed for the solver, keeping training reproducible.

    Returns
    -------
    sklearn.pipeline.Pipeline
        An *unfitted* pipeline ready for ``fit(X_train, y_train)``.
    """
    pipeline = Pipeline(
        steps=[
            ("preprocessor", build_preprocessor()),
            (
                "classifier",
                LogisticRegression(
                    max_iter=1000,       # generous convergence budget
                    random_state=random_state,
                ),
            ),
        ]
    )
    return pipeline


def train_model(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    random_state: int = 42,
) -> Pipeline:
    """
    Fit the baseline pipeline on the **training** data only.

    Raises
    ------
    ValueError
        If the training frame does not contain every required feature.
    """
    missing = [c for c in FEATURE_COLUMNS if c not in X_train.columns]
    if missing:
        raise ValueError(f"Training data is missing required features: {missing}")

    if len(X_train) == 0:
        raise ValueError("Cannot train on an empty dataset.")

    pipeline = build_pipeline(random_state=random_state)
    pipeline.fit(X_train[FEATURE_COLUMNS], y_train)
    return pipeline


def get_coefficients(pipeline: Pipeline) -> pd.DataFrame:
    """
    Extract Logistic Regression coefficients (after preprocessing).

    Because the numeric features are standardised, their coefficients are
    directly comparable: a coefficient of -1.5 means "one standard deviation
    higher rainfall multiplies the odds of low-yield risk by exp(-1.5)".
    """
    if "classifier" not in pipeline.named_steps:
        raise KeyError("Pipeline has no 'classifier' step.")

    feature_names = pipeline.named_steps["preprocessor"].get_feature_names_out()
    coefficients = pipeline.named_steps["classifier"].coef_[0]

    table = pd.DataFrame(
        {
            "feature": feature_names,
            "coefficient": coefficients,
            # exp(coefficient) = multiplicative change in the odds of risk.
            "odds_ratio": [float(2.718281828459045**c) for c in coefficients],
        }
    )
    table["abs_coefficient"] = table["coefficient"].abs()
    return table.sort_values("abs_coefficient", ascending=False).reset_index(drop=True)
