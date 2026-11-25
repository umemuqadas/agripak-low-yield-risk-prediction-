# Data Leakage Report — AgriPak Low-Yield Prediction

_Generated automatically by `src/leakage_check.py`. Every number below is computed from 50,000 dataset rows._

## 1. Verdict

**No data leakage indicators were found.** Zero features exceeded |correlation| > 0.9, no column duplicates the target, and no single feature perfectly separates the classes. All nine features are retained.

## 2. Method

Four independent screens were applied:

1. **Numeric correlation screen** — Pearson correlation between each numeric feature and `low_yield_risk`.
2. **One-hot correlation screen (supplementary)** — categorical features were expanded with `pd.get_dummies` and every dummy column correlated with the target, so leakage hidden inside a category label would still be visible.
3. **Target-proxy test** — direct equality check between each column and the target.
4. **Perfect-separation test** — whether any single feature's values order the classes perfectly (a threshold would predict the target with 100% accuracy).

**Flagging rule:** any feature with |correlation| > **0.9** is flagged for manual investigation. Flagged features are never removed automatically.

## 3. Correlation results

**Columns screened: 5 numeric features + 19 one-hot dummy columns = 24 feature columns** (every feature in the dataset, with the target excluded).

### 3.1 Numeric features vs target

| Feature | Correlation | abs(corr) | Flagged |
|---|---|---|---|
| rainfall_mm | -0.6364 | 0.6364 | no |
| fertilizer_used | -0.3342 | 0.3342 | no |
| irrigation_used | -0.2662 | 0.2662 | no |
| temperature_c | -0.0685 | 0.0685 | no |
| days_to_harvest | +0.0027 | 0.0027 | no |

### 3.2 One-hot encoded categoricals vs target (supplementary)

| Dummy feature | Correlation | abs(corr) | Flagged |
|---|---|---|---|
| soil_type_Chalky | -0.0076 | 0.0076 | no |
| region_West | +0.0068 | 0.0068 | no |
| soil_type_Loam | +0.0061 | 0.0061 | no |
| soil_type_Peaty | -0.0057 | 0.0057 | no |
| soil_type_Clay | +0.0045 | 0.0045 | no |
| region_South | -0.0044 | 0.0044 | no |
| soil_type_Silt | +0.0041 | 0.0041 | no |
| weather_condition_Cloudy | +0.0038 | 0.0038 | no |
| weather_condition_Sunny | -0.0021 | 0.0021 | no |
| weather_condition_Rainy | -0.0017 | 0.0017 | no |
| region_North | -0.0016 | 0.0016 | no |
| soil_type_Sandy | -0.0014 | 0.0014 | no |
| region_East | -0.0008 | 0.0008 | no |
| crop_Barley | +0.0001 | 0.0001 | no |
| crop_Rice | +0.0000 | 0.0000 | no |
| crop_Cotton | -0.0000 | 0.0000 | no |
| crop_Maize | -0.0000 | 0.0000 | no |
| crop_Wheat | -0.0000 | 0.0000 | no |
| crop_Soybean | -0.0000 | 0.0000 | no |

_All 19 dummy columns shown; none exceeded the 0.9 threshold._

## 4. Investigation of flagged features (|corr| > 0.9)

**No feature crossed the threshold, so there is nothing to investigate under the stated rule.**

For diligence, the three strongest correlations were still reviewed manually:

### `rainfall_mm` — -0.6364

- **What it is:** `rainfall_mm`.
- **Strength:** strong correlation (-0.6364).
- **Genuine signal or leakage?** Genuine predictive information. Rainfall and temperature are causal drivers of crop stress: a dry or heat-stressed field really does yield less. The correlation is high because the relationship is physically real, not because the label leaked.
- **Available before harvest?** Yes — Rainfall is measured continuously during the growing season, so it is known while the crop is still in the ground.
- **Action:** retained; no removal warranted.

### `fertilizer_used` — -0.3342

- **What it is:** `fertilizer_used`.
- **Strength:** moderate correlation (-0.3342).
- **Genuine signal or leakage?** Genuine predictive information. These are farmer interventions recorded during the season; fields receiving fertilizer/irrigation tend to have lower risk, which is a plausible management effect, not a leaked label.
- **Available before harvest?** Yes — A management decision made by the farmer during the season.
- **Action:** retained; no removal warranted.

### `irrigation_used` — -0.2662

- **What it is:** `irrigation_used`.
- **Strength:** moderate correlation (-0.2662).
- **Genuine signal or leakage?** Genuine predictive information. These are farmer interventions recorded during the season; fields receiving fertilizer/irrigation tend to have lower risk, which is a plausible management effect, not a leaked label.
- **Available before harvest?** Yes — A management decision made by the farmer during the season.
- **Action:** retained; no removal warranted.

## 5. Target-proxy and perfect-separation tests

- Columns identical to the target: **none**
- Single-feature perfect separators: **none**

Both results being empty means no column is a disguised copy of the label and no feature can reproduce it exactly — the strongest possible evidence that the target was not leaked into the inputs.

## 6. Is each feature available before harvest?

| Feature | Available pre-harvest? | Reasoning |
|---|---|---|
| region | ✅ Yes | Field location is fixed and known before the season starts. |
| soil_type | ✅ Yes | Soil is a property of the field, known before sowing. |
| crop | ✅ Yes | The crop is chosen by the farmer before planting. |
| rainfall_mm | ✅ Yes | Rainfall is measured continuously during the growing season, so it is known while the crop is still in the ground. |
| temperature_c | ✅ Yes | Ambient temperature is observed during the season, before harvest. |
| fertilizer_used | ✅ Yes | A management decision made by the farmer during the season. |
| irrigation_used | ✅ Yes | A management decision made by the farmer during the season. |
| weather_condition | ✅ Yes | Current/forecast weather is known while the crop is growing. |
| days_to_harvest | ✅ Yes | Days remaining until harvest is planned at sowing and known daily. |

All nine predictors describe conditions or decisions that exist while the crop is still in the ground. None require waiting for the final yield measurement, which is exactly what a pre-harvest early warning system needs.

## 7. Related finding: feature–feature correlation

A separate screen between *features* (not against the target) found the strongest pair to be the one-hot weather dummies (`weather_condition_Rainy` vs `weather_condition_Sunny`, ≈ -0.50). This is the ordinary dummy-variable trap caused by one-hot encoding a single categorical column — it is **not leakage**, and it is handled correctly here because Logistic Regression uses L2 regularisation (and dropping a reference level would be redundant). No pair reached a level that would destabilise the model.

## 8. Conclusion and actions

- ✅ No feature removed — no feature met the leakage criteria.
- ✅ Strongest signal is `rainfall_mm` (-0.6364), which is genuine agronomic cause-and-effect: low rainfall stress genuinely drives low yield, and it is observable during the season.
- ✅ Preprocessing is fit on training data only (ColumnTransformer inside the Pipeline), so no statistics leak from the test set.
- ✅ The model is safe to evaluate on the held-out test set.

_This report is re-generated on every run of `python src/main.py` — re-run it if the dataset changes._