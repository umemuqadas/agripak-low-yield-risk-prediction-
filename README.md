# AgriPak Farms — Low-Yield Risk Prediction

**Week 1: Data Preparation, Baseline Model and Leakage Detection**
**Week 2: Honest Model Comparison with Cross-Validation**

A reproducible, modular machine-learning project that predicts whether an
agricultural field is at risk of low crop yield **before harvest**.

---

## Table of contents

1. [Project overview](#1-project-overview)
2. [Business problem](#2-business-problem)
3. [Dataset description](#3-dataset-description)
4. [Target variable](#4-target-variable)
5. [Technologies used](#5-technologies-used)
6. [Repository structure](#6-repository-structure)
7. [Installation and execution](#7-installation-and-execution)
8. [Pipeline walkthrough (stage by stage)](#8-pipeline-walkthrough-stage-by-stage)
   - [Stage 1 — Data loading](#stage-1--data-loading)
   - [Stage 2 — Data cleaning](#stage-2--data-cleaning)
   - [Stage 3 — Exploratory data analysis](#stage-3--exploratory-data-analysis)
   - [Stage 4 — Train-test split](#stage-4--train-test-split)
   - [Stage 5 — Logistic Regression baseline](#stage-5--logistic-regression-baseline)
   - [Stage 6 — Model evaluation](#stage-6--model-evaluation)
   - [Stage 7 — Leakage sanity check](#stage-7--leakage-sanity-check)
9. [Results summary](#9-results-summary)
10. [Week 2 — Model comparison with cross-validation](#10-week-2--model-comparison-with-cross-validation)
11. [Reproducibility notes](#11-reproducibility-notes)
12. [Roadmap for Weeks 3–7](#12-roadmap-for-weeks-37)

---

## 1. Project overview

This repository contains the Week 1 and Week 2 deliverables of a seven-week
internship project for AgriPak Farms. It takes a raw CSV of 50,000 field
records and produces, through a single command:

1. a validated and documented **cleaned dataset**,
2. a stratified **train/test split** saved to disk,
3. a **Logistic Regression baseline** trained on training data only,
4. a written **evaluation report** with confusion matrix, and
5. a **data-leakage report** proving the features are safe to use.

Week 2 adds `src/model_comparison.py`, which compares five models with
stratified 5-fold cross-validation and selects the project model honestly
(see [section 10](#10-week-2--model-comparison-with-cross-validation)).

Everything is deterministic (`random_state=42`), so re-running the project
produces byte-identical results.

---

## 2. Business problem

AgriPak Farms wants to know **which fields are at risk of low crop yield
before harvest**, so that farmers can intervene in time — by adjusting
irrigation, applying fertilizer, or inspecting a struggling field.

This is framed as **binary classification**:

- **0** = no low-yield risk (field expected to yield normally)
- **1** = low-yield risk (field likely to under-perform)

A false negative (risky field missed) is the most expensive error: the harvest
is lost with no warning. A false positive costs some unnecessary intervention.
Both errors are therefore tracked explicitly in the evaluation.

---

## 3. Dataset description

| Property | Value |
|---|---|
| File | `data/raw/crop_data.csv` |
| Rows | 50,000 |
| Columns | 10 |
| Missing values | 0 |
| Duplicate rows | 0 |
| Class balance | 65% negative / 35% positive |

| Column | Type | Description | Example |
|---|---|---|---|
| `region` | categorical | Farm region (4 values: East, North, South, West) | West |
| `soil_type` | categorical | Soil classification (6 values) | Silt |
| `crop` | categorical | Crop type (6 values) | Cotton |
| `rainfall_mm` | numeric | Rainfall in millimetres | 714.85 |
| `temperature_c` | numeric | Temperature in Celsius | 23.88 |
| `fertilizer_used` | binary | 1 = fertilizer applied | 0 |
| `irrigation_used` | binary | 1 = irrigation applied | 0 |
| `weather_condition` | categorical | Sunny / Rainy / Cloudy | Sunny |
| `days_to_harvest` | numeric | Days until harvest | 120 |
| `low_yield_risk` | binary (target) | 0 = no risk, 1 = low-yield risk | 1 |

**Observed ranges:** `rainfall_mm` 100.01–999.98, `temperature_c` 15.0–40.0,
`days_to_harvest` 60–149. No column required correction.

---

## 4. Target variable

`low_yield_risk`

- `0` — no low-yield risk (32,500 rows, 65%)
- `1` — low-yield risk (17,500 rows, 35%)

The 65/35 split is mildly imbalanced, which is why the model is judged with
**precision, recall and F1** and not accuracy alone — a model that always
predicts "no risk" would already score 0.65 accuracy.

---

## 5. Technologies used

| Tool | Purpose |
|---|---|
| Python 3.12 | Programming language |
| pandas 3.0 | Data loading, cleaning, aggregation |
| NumPy | Numerical operations |
| scikit-learn 1.9 | Pipeline, ColumnTransformer, Logistic Regression, metrics |
| Matplotlib + Seaborn | Visualisations |
| Jupyter Notebook | EDA and baseline walkthroughs |
| joblib (available) | Model persistence for future weeks |

Versions actually used are listed at the bottom of `requirements.txt`.

---

## 6. Repository structure

```
AgriPak-Low-Yield-Risk-Prediction/
│
├── README.md                  <- you are here
├── LICENSE                    <- MIT
├── .gitignore
├── requirements.txt
│
├── data/
│   ├── raw/
│   │   └── crop_data.csv      <- original dataset (never modified)
│   └── processed/             <- generated outputs
│       ├── crop_data_cleaned.csv
│       ├── cleaning_log.json
│       ├── train.csv          <- 40,000 rows
│       └── test.csv           <- 10,000 rows
│
├── src/
│   ├── data_loader.py         <- load + inspect the CSV
│   ├── data_cleaning.py       <- validate, clean, log decisions
│   ├── data_splitting.py      <- stratified 80/20 split
│   ├── train.py               <- ColumnTransformer + Pipeline + model
│   ├── evaluation.py          <- metrics, plots, baseline report
│   ├── leakage_check.py       <- correlation/proxy/separation screens
│   ├── model_comparison.py    <- Week 2: 5-model CV comparison
│   └── main.py                <- runs all stages in order
│
├── models/
│   └── selected_model.joblib  <- selected Week 2 model (git-ignored)
│
├── notebooks/
│   ├── 01_exploratory_data_analysis.ipynb   <- 7 charts, executed
│   └── 02_baseline_model.ipynb              <- full baseline, executed
│
└── reports/
    ├── baseline_results.md    <- metrics + interpretation (generated)
    ├── leakage_report.md      <- leakage findings (generated)
    ├── model_comparison.md    <- Week 2 CV vs test report (generated)
    ├── model_comparison.csv   <- Week 2 comparison table (generated)
    └── confusion_matrix.png   <- test-set confusion matrix
```

---

## 7. Installation and execution

### 7.1 Install

```bash
cd AgriPak-Low-Yield-Risk-Prediction
python -m venv .venv
.venv\Scripts\activate          # Windows
# source .venv/bin/activate     # macOS / Linux
pip install -r requirements.txt
```

### 7.2 Run the whole project (one command)

```bash
python src/main.py
```

This prints every stage to the console and regenerates:

- `data/processed/crop_data_cleaned.csv`
- `data/processed/cleaning_log.json`
- `data/processed/train.csv`, `data/processed/test.csv`
- `reports/baseline_results.md`
- `reports/leakage_report.md`
- `reports/confusion_matrix.png`

Expected last line: `SUCCESS - all Week 1 stages completed` (exit code 0).

### 7.3 Run the Week 2 model comparison

```bash
python src/model_comparison.py
```

Runs stratified 5-fold cross-validation for five models on the frozen
training split, scores each on the held-out test set, and regenerates:

- `reports/model_comparison.md` — full CV vs test report with the written
  selection justification
- `reports/model_comparison.csv` — the machine-readable comparison table
- `models/selected_model.joblib` — the selected model for future weeks
  (git-ignored, like any large artifact)

Expected last line: `SUCCESS - Week 2 model comparison completed`
(≈2 minutes on a laptop; exit code 0).

### 7.4 Run the notebooks

```bash
jupyter notebook notebooks/
```

Both notebooks are shipped **already executed** with their outputs, so they can
be read without running anything. To re-execute them:

```bash
jupyter nbconvert --to notebook --execute --inplace notebooks/01_exploratory_data_analysis.ipynb
jupyter nbconvert --to notebook --execute --inplace notebooks/02_baseline_model.ipynb
```

### 7.5 Quick verification commands

```bash
# Confirm the split really is 40,000 / 10,000 and stratified
python -c "import pandas as pd; tr=pd.read_csv('data/processed/train.csv'); te=pd.read_csv('data/processed/test.csv'); print(len(tr), len(te), round(tr.low_yield_risk.mean(),4), round(te.low_yield_risk.mean(),4))"
# -> 40000 10000 0.35 0.35

# Confirm no test row leaked into training (row counts must add up)
python -c "import pandas as pd; print(pd.read_csv('data/processed/train.csv').shape[0] + pd.read_csv('data/processed/test.csv').shape[0])"
# -> 50000
```

---

## 8. Pipeline walkthrough (stage by stage)

Run everything with `python src/main.py`. Each stage below explains *what the
code does* in plain language, *why* it matters, and *how to verify it*.

### Stage 1 — Data loading

**Code:** `src/data_loader.py`

`load_raw_data()` reads the CSV with pandas and raises a clear error if the
file is missing or empty. `inspect_dataset()` collects the shape, column
names, data types, missing-value counts, duplicate count and statistical
summary — the "does this match the brief?" check.

```bash
python -c "import sys; sys.path.insert(0,'src'); from data_loader import *; df=load_raw_data(); print(inspect_dataset(df)['shape'], inspect_dataset(df)['duplicate_rows'])"
# -> (50000, 10) 0
```

**Verified:** 50,000 × 10, 0 missing values, 0 duplicates — matching the brief
exactly.

### Stage 2 — Data cleaning

**Code:** `src/data_cleaning.py`

The module *validates first and only fixes what is actually broken*:

| Check | Result on this dataset | Action taken |
|---|---|---|
| Schema (10 expected columns) | all present | none |
| Missing values | 0 | none needed |
| Duplicate rows | 0 | none needed |
| Numeric ranges (rainfall ≥ 0, −20 ≤ temp ≤ 60, 0 ≤ days ≤ 365) | all valid | none needed |
| Binary columns ∈ {0,1} | valid | none needed |
| Data types | already correct | none needed |

Every decision is recorded in `data/processed/cleaning_log.json`, and the
console prints the same log. The dataset is saved as
`data/processed/crop_data_cleaned.csv`.

> Deliberately **no** unnecessary cleaning was performed: the data was already
> tidy, so inventing imputation steps would only add risk.

```bash
python -c "import json; print(json.load(open('data/processed/cleaning_log.json'))['output_rows'])"
# -> 50000
```

### Stage 3 — Exploratory data analysis

**Code:** `notebooks/01_exploratory_data_analysis.ipynb` (executed, 7 charts)

**Findings (all measured, not assumed):**

- **Class balance:** 65% / 35% — mild imbalance, so F1 is the headline metric.
- **Rainfall is the dominant signal.** Risk rate by rainfall quintile:

  | Quintile | Risk rate |
  |---|---|
  | Q1 (driest) | **81.5%** |
  | Q2 | 57.2% |
  | Q3 | 27.7% |
  | Q4 | 8.0% |
  | Q5 (wettest) | **0.5%** |

  A clean, monotonic dose-response: dry fields are extremely likely to be at
  risk, wet fields almost never.
- **Fertilizer** cuts the risk rate from **50.9% → 19.0%**.
- **Irrigation** cuts it from **47.7% → 22.3%**.
- **Temperature** shows a weak relationship (corr −0.069).
- **Crop carries no signal at all:** every crop sits at 35.0% risk.
- **Region** (34.6–35.6%), **soil type** (34.2–35.7%) and **weather
  condition** (~35%) differ only marginally from the base rate.
- **Correlation matrix:** no feature exceeds |0.9| against the target.

```bash
jupyter nbconvert --to notebook --execute --inplace notebooks/01_exploratory_data_analysis.ipynb
```

### Stage 4 — Train-test split

**Code:** `src/data_splitting.py`

`train_test_split(..., test_size=0.2, random_state=42, stratify=low_yield_risk)`.

- **80% train (40,000 rows) / 20% test (10,000 rows)**.
- **Stratified** on the target, so both splits keep the exact 35% risk rate —
  otherwise the evaluation would depend on luck.
- **`random_state=42`** freezes the split; every future week reads the same
  `train.csv` and `test.csv`.

```bash
python -c "import pandas as pd; tr=pd.read_csv('data/processed/train.csv'); te=pd.read_csv('data/processed/test.csv'); print('train', tr.shape, 'test', te.shape); print('rates', round(tr.low_yield_risk.mean(),4), round(te.low_yield_risk.mean(),4))"
# -> train (40000, 10) test (10000, 10)
# -> rates 0.35 0.35
```

> **Golden rule:** `test.csv` is read once, at evaluation time. Nothing from
> it is ever used to fit preprocessing or the model.

### Stage 5 — Logistic Regression baseline

**Code:** `src/train.py`

A single scikit-learn `Pipeline` combines preprocessing and the model:

| Feature group | Columns | Transformer |
|---|---|---|
| Categorical | region, soil_type, crop, weather_condition | `OneHotEncoder(handle_unknown="ignore")` |
| Numerical | rainfall_mm, temperature_c, days_to_harvest | `StandardScaler()` |
| Binary | fertilizer_used, irrigation_used | passthrough (already 0/1) |

Why this design:

- **`ColumnTransformer`** routes each column to the right transformer instead
  of applying one-hot encoding to numbers or scaling to flags.
- **Inside a `Pipeline`**, `fit(X_train, y_train)` learns the scaler means and
  the one-hot categories from the **training rows only**. This is the main
  defence against leakage.
- **`handle_unknown="ignore"`** survives unseen categories in future weeks.
- **`remainder="drop"`** guarantees the target can never sneak into the
  features.
- Logistic Regression is used because it is fast, interpretable (coefficients
  = log-odds) and is the standard *baseline* against which later models are
  compared.

```bash
python -c "import sys; sys.path.insert(0,'src'); from train import build_pipeline; print(build_pipeline())"
```

### Stage 6 — Model evaluation

**Code:** `src/evaluation.py`, report in `reports/baseline_results.md`

Measured on the **10,000 untouched test rows**:

| Metric | Score |
|---|---|
| **Accuracy** | **0.9187** |
| **Precision** | **0.8886** |
| **Recall** | **0.8777** |
| **F1-score** | **0.8831** |

Confusion matrix (rows = actual, columns = predicted):

| | Predicted: No risk | Predicted: Low risk |
|---|---|---|
| **Actual: No risk** | 6,115 | 385 |
| **Actual: Low risk** | 428 | 3,072 |

**What each metric means on the farm:**

- **Accuracy (0.9187)** — 91.87% of the 10,000 test fields were labelled
  correctly. Useful as a headline, but the 0.65 majority-class baseline means
  accuracy alone would be misleading.
- **Precision (0.8886)** — when the model raises an alarm, it is right 88.86%
  of the time. Low precision would mean farmers waste effort inspecting
  healthy fields (385 of them here).
- **Recall (0.8777)** — the model caught 87.77% of the fields that really
  were at risk (3,072 of 3,500). The 428 missed fields are the expensive
  errors: low yield with no warning.
- **F1-score (0.8831)** — harmonic mean of precision and recall; the single
  number to use when comparing future models on this 35/65 dataset.

Top coefficients (standardised scale, negative = lowers predicted risk):

| Feature | Coefficient |
|---|---|
| fertilizer_used | −5.4457 |
| rainfall_mm | −4.6941 |
| irrigation_used | −4.2709 |
| temperature_c | −0.5269 |

The model independently re-discovered the EDA story: fertilizer, rainfall and
irrigation are the decisive factors.

```bash
python -c "print(open('reports/baseline_results.md',encoding='utf-8').read()[:400])"
```

### Stage 7 — Leakage sanity check

**Code:** `src/leakage_check.py`, report in `reports/leakage_report.md`

Four independent screens were run:

1. **Numeric correlation screen** — every numeric feature vs the target.
2. **One-hot correlation screen** — all 19 dummy columns vs the target
   (catches leakage hidden inside a category label).
3. **Target-proxy test** — is any column literally identical to the target?
4. **Perfect-separation test** — can any single feature predict the target
   with one threshold at 100% accuracy? (classic signature of a leaked label.)

**Results:**

| Screen | Result |
|---|---|
| Features with \|corr\| > 0.9 | **none** (0 flagged) |
| Columns identical to target | **none** |
| Single-feature perfect separators | **none** |

Strongest correlations with the target:

| Feature | Correlation | Verdict |
|---|---|---|
| rainfall_mm | −0.6364 | genuine signal, below threshold |
| fertilizer_used | −0.3342 | genuine signal |
| irrigation_used | −0.2662 | genuine signal |
| temperature_c | −0.0685 | weak genuine signal |
| days_to_harvest | +0.0027 | no signal |

**Investigation of the strongest candidate — `rainfall_mm` (−0.6364):**

- **Genuine or leakage?** Genuine. Rainfall physically causes crop stress, and
  a dry field really does yield less. The correlation is high because the
  relationship is real, not because the label leaked.
- **Available before harvest?** Yes — rainfall is measured continuously during
  the growing season, while the crop is still in the ground.
- **Action: retained.** No feature met the removal criteria, so nothing was
  removed (the brief forbids automatic deletion of highly correlated
  features).

All nine features were individually assessed for pre-harvest availability and
all nine are known before harvest — exactly what an early-warning system
requires.

**Related finding (not leakage):** the strongest *feature-to-feature*
correlation is `weather_condition_Rainy` vs `weather_condition_Sunny` at about
−0.50. That is the ordinary dummy-variable trap from one-hot encoding a single
column, handled correctly by L2-regularised Logistic Regression.

```bash
python -c "print(open('reports/leakage_report.md',encoding='utf-8').read()[:400])"
```

---

## 9. Results summary

| Item | Result |
|---|---|
| Dataset | 50,000 × 10, 0 missing, 0 duplicates |
| Cleaning | all validations passed — no changes needed |
| Split | 40,000 train / 10,000 test, stratified, `random_state=42` |
| Model | Logistic Regression inside a preprocessing `Pipeline` |
| Accuracy | **0.9187** |
| Precision | **0.8886** |
| Recall | **0.8777** |
| F1-score | **0.8831** |
| Leakage flags | **0** (nothing removed) |
| Reports | `reports/baseline_results.md`, `reports/leakage_report.md` |

Baseline comparison for future weeks: a naive "always predict no risk" model
scores 0.6500 accuracy and **0.0 recall** — the baseline model is a large,
measurable improvement.

---

## 10. Week 2 — Model comparison with cross-validation

**Code:** `src/model_comparison.py` — run with `python src/model_comparison.py`
(≈2 minutes). Full report: `reports/model_comparison.md`, table:
`reports/model_comparison.csv`.

One baseline proves nothing, so Week 2 compares **five scikit-learn models**
behind the *identical* preprocessing pipeline on the *frozen* Week 1 split:

| Model | Estimator |
|---|---|
| Logistic Regression | `LogisticRegression(max_iter=1000, random_state=42)` |
| Decision Tree | `DecisionTreeClassifier(random_state=42)` |
| Random Forest | `RandomForestClassifier(n_estimators=300, random_state=42)` |
| Gradient Boosting | `GradientBoostingClassifier(n_estimators=200, learning_rate=0.1, random_state=42)` |
| KNN | `KNeighborsClassifier(n_neighbors=11)` |

KNN stands in for SVM (the brief allows either) so the full 5-fold run stays
fast on 40,000 rows while still representing the instance-based family.

### 10.1 Cross-validation results — stratified 5-fold, training set only

Every model's preprocessing is re-fit inside each fold (no leakage), and the
test set is never touched during CV.

| Model | Accuracy (CV) | Precision (CV) | Recall (CV) | F1 (CV) |
|---|---|---|---|---|
| **Logistic Regression** | **0.9208 ± 0.0024** | **0.8936 ± 0.0033** | **0.8784 ± 0.0071** | **0.8859 ± 0.0037** |
| Gradient Boosting | 0.9193 ± 0.0027 | 0.8904 ± 0.0060 | 0.8775 ± 0.0069 | 0.8839 ± 0.0040 |
| Random Forest | 0.9156 ± 0.0027 | 0.8915 ± 0.0044 | 0.8640 ± 0.0075 | 0.8775 ± 0.0042 |
| Decision Tree | 0.8829 ± 0.0042 | 0.8294 ± 0.0039 | 0.8379 ± 0.0134 | 0.8336 ± 0.0071 |
| KNN | 0.8823 ± 0.0021 | 0.8594 ± 0.0042 | 0.7935 ± 0.0085 | 0.8251 ± 0.0039 |

### 10.2 Test-set scores (one evaluation after CV)

| Model | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|
| **Logistic Regression** | 0.9187 | 0.8886 | 0.8777 | 0.8831 |
| Gradient Boosting | 0.9181 | 0.8875 | 0.8771 | 0.8823 |
| Random Forest | 0.9171 | 0.8931 | 0.8669 | 0.8798 |
| Decision Tree | 0.8828 | 0.8248 | 0.8446 | 0.8346 |
| KNN | 0.8747 | 0.8456 | 0.7854 | 0.8144 |

### 10.3 CV vs test — do they disagree?

Flagged when |CV mean − test| > 0.02 on any metric: **no model is flagged**.
The largest gap is Decision Tree recall (CV 0.8379 vs test 0.8446) — well
inside the threshold. Two observations worth noting:

- **Decision Tree has the widest CV spread** (recall ± 0.0134, more than
  double any other model): an unpruned tree is high-variance and its score
  depends strongly on which rows land in its fold. Its test score happened
  to land *above* its CV mean this time — the classic "one lucky split"
  signature that CV exists to expose.
- **KNN's test scores sit slightly below its CV means** on every metric
  (e.g. F1 0.8251 → 0.8144): its fixed 10,000-row test set was mildly
  *harsher* than average for an instance-based model. A reminder that a
  single split can flatter or penalise a model by ~0.01 for no reason.

The other three models agree to within ~0.003 on every metric, which
confirms the Week 1 split was fair.

### 10.4 Selected project model — and why

**Selected: Logistic Regression** (selection rule declared before results:
recall first, F1 as tie-break, stability last).

| Criterion | CV mean ± std | Test |
|---|---|---|
| **Recall** | **0.8784 ± 0.0071** | 0.8777 |
| **F1** | **0.8859 ± 0.0037** | 0.8831 |
| Precision | 0.8936 ± 0.0033 | 0.8886 |
| Accuracy | 0.9208 ± 0.0024 | 0.9187 |

**Written justification.** The metric that matters most for AgriPak is
**recall**, because the two errors are not equally expensive: a *missed*
low-yield field means a whole harvest is lost with no warning — the
intervention window (irrigation, fertilizer, inspection) has closed and the
loss is realised — whereas a *false alarm* costs one field visit and some
inputs, which is recoverable and far cheaper than a lost harvest. Recall
counts exactly the share of at-risk fields the model catches, so the model
with the highest cross-validated recall is chosen; F1 serves as the tie-break
so recall cannot be gamed by flagging every field (which would bury the farm
in false alarms and drain precision). Logistic Regression wins both: CV
recall **0.8784** and CV F1 **0.8859**, each with the smallest or
near-smallest standard deviation of the five models — its score does not
depend on which fold it sees. Gradient Boosting is within 0.001 of it and
remains the designated challenger, but its extra complexity buys no
measurable gain, and the decision was made on CV means alone, never on the
test score, so the numbers reflect unseen seasons rather than one lucky
split.

The selected model is persisted to `models/selected_model.joblib`
(git-ignored) for the weeks when the trained model becomes a deliverable.

---

## 11. Reproducibility notes

- **Fixed seed (42)** for the split and the model solver.
- **Stratified** split keeps the 35% risk rate in both partitions.
- **Preprocessing is fit on training data only** — enforced structurally by
  the `Pipeline`, not by discipline.
- **The test set is never used for training**, only for the single evaluation
  step.
- Re-running `python src/main.py` regenerates every report with identical
  numbers (verified: the CLI pipeline and notebook 2 produce the same
  0.9187 / 0.8886 / 0.8777 / 0.8831).
- Re-running `python src/model_comparison.py` regenerates
  `reports/model_comparison.md` / `.csv` with identical CV means and
  standard deviations (fixed seed for the CV fold shuffling too).
- No column was invented and no original column was modified.

---

## 12. Roadmap for Weeks 3–7

The repository is intentionally kept simple and extensible:

- `data/processed/train.csv` / `test.csv` — the frozen split every later week
  reuses (Week 2 already does).
- `src/train.py` exposes `build_pipeline()`; `src/model_comparison.py` shows
  the pattern for adding a new estimator: register it in
  `build_model_pipelines()` and everything (CV, test scoring, report) picks
  it up automatically.
- `src/evaluation.py` already produces the comparison artefacts
  (metrics, confusion matrix, report).
- Model persistence is now in place: `src/model_comparison.py` saves the
  selected model with `joblib` to `models/selected_model.joblib`
  (`.gitignore` excludes `*.joblib`).
- **Week 2 outcome:** Logistic Regression is the project model
  (CV F1 0.8859 ± 0.0037, CV recall 0.8784 ± 0.0071); Gradient Boosting is
  the challenger to beat in later weeks.

---

## License

MIT — see [LICENSE](LICENSE).
