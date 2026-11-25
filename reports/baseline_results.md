# Baseline Model Results — Logistic Regression

_Generated automatically by `src/evaluation.py`. All numbers are measured, not estimated._

## 1. Experiment setup

| Item | Value |
|---|---|
| Model | `LogisticRegression(max_iter=1000, random_state=42)` |
| Preprocessing | `ColumnTransformer` (OneHotEncoder + StandardScaler + passthrough) |
| Split | 80% train / 20% test, stratified, `random_state=42` |
| Training rows | 40,000 |
| Test rows | 10,000 |
| Risk rate in test set | 0.3500 |
| Features | region, soil_type, crop, rainfall_mm, temperature_c, fertilizer_used, irrigation_used, weather_condition, days_to_harvest |
| Target | low_yield_risk (1 = low-yield risk) |

## 2. Headline metrics

| Metric | Score |
|---|---|
| Accuracy | **0.9187** |
| Precision | **0.8886** |
| Recall | **0.8777** |
| F1-score | **0.8831** |

### What these numbers mean on the farm

- **Accuracy (0.9187)** — the share of all 10,000 test fields the model labelled correctly. Useful as a headline, but with a 35% risk rate a model that always predicted 'no risk' would already score 0.65, so accuracy alone is not enough.
- **Precision (0.8886)** — of the fields the model *flagged* as at risk, this share really were. Low precision means farmers waste resources inspecting healthy fields.
- **Recall (0.8777)** — of the fields that really were at risk, this share were caught. Low recall means genuinely failing fields slip through unreported — usually the costliest error in agriculture.
- **F1-score (0.8831)** — the harmonic mean of precision and recall; the single best number to compare models with when the classes are 35/65.

## 3. Confusion matrix

| | Predicted: No risk | Predicted: Low risk |
|---|---|---|
| **Actual: No risk** | 6115 | 385 |
| **Actual: Low risk** | 428 | 3072 |

![Confusion matrix](confusion_matrix.png)

### Reading each cell

- **True negatives (6,115)** — Correctly cleared field — farmer plans normally.
- **True positives (3,072)** — Correctly flagged field — farmer can intervene before harvest.
- **False positives (385)** — Field flagged but would have yielded fine — unnecessary cost of extra fertilizer/irrigation or inspection.
- **False negatives (428)** — Field NOT flagged but suffers low yield — the expensive miss: lost harvest with no warning.

## 4. Classification report

```
              precision    recall  f1-score   support

 No risk (0)       0.93      0.94      0.94      6500
Low risk (1)       0.89      0.88      0.88      3500

    accuracy                           0.92     10000
   macro avg       0.91      0.91      0.91     10000
weighted avg       0.92      0.92      0.92     10000
```

## 5. Top model coefficients

Coefficients are on the standardised scale, so they are directly comparable. Negative = lowers predicted risk.

| Feature | Coefficient | Odds ratio |
|---|---|---|
| fertilizer_used | -5.4457 | 0.0043 |
| rainfall_mm | -4.6941 | 0.0091 |
| irrigation_used | -4.2709 | 0.0140 |
| temperature_c | -0.5269 | 0.5904 |
| weather_condition_Cloudy | +0.4118 | 1.5096 |
| weather_condition_Sunny | +0.3946 | 1.4838 |
| weather_condition_Rainy | +0.3907 | 1.4780 |
| region_North | +0.3473 | 1.4152 |
| region_West | +0.3169 | 1.3728 |
| region_East | +0.3155 | 1.3710 |
