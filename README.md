# Heavy Equipment Selling Price Prediction

Predicting the resale price of heavy industrial equipment from operational, transactional, and
technical specification data. Built for the **MLP Project 2026 T2** Kaggle-style competition.

**Metric:** RMSLE (Root Mean Squared Logarithmic Error) between predicted and actual `TargetValue`.

## Problem

Each row is a finalized sale of a piece of heavy equipment, described by ~100 columns spanning
system metadata, geography, machine specs (age, hours, configuration), and dozens of high-cardinality
technical string fields (`col1`–`col30`). The task is to predict `TargetValue` (sale price in USD)
for the held-out test set.

## Approach

1. **EDA** — missing value patterns, target distribution (right-skewed → modeled on `log1p` scale),
   categorical cardinality, price vs. machine age / operational hours / category / utilization tier,
   sales trend over time.
2. **Feature engineering** — date decomposition (sale year/month/day), machine age at sale, and
   cleanup of the raw columns.
3. **Preprocessing** — ordinal encoding for categoricals (fit on train, applied to test — no leakage),
   median imputation for numeric columns.
4. **Modeling** — four models compared on an 80/20 validation split:

   | Model | Validation RMSLE |
   |---|---|
   | Ridge Regression (baseline) | 0.4705 |
   | Random Forest | 0.2254 |
   | LightGBM | 0.2346 |
   | **XGBoost (tuned)** | **0.2074** |

5. **Pushing below 0.20** — 5-fold CV with early stopping for XGBoost and LightGBM, out-of-fold
   (OOF) predictions blended by weight search:

   | Model | OOF RMSLE |
   |---|---|
   | XGBoost (5-fold) | 0.2034 |
   | LightGBM (5-fold) | 0.2201 |
   | **Blend (best weight)** | **0.2034** |

   The final submission uses the blended, 5-fold XGBoost/LightGBM out-of-fold-trained predictions.

## Repo structure

```
.
├── notebook/
│   └── heavy-equipment-price-prediction.ipynb   # full EDA + modeling notebook
├── requirements.txt
├── README.md
├── LICENSE
└── .gitignore
```

> Data files (`train.csv`, `test.csv`, `metadata.csv`, `sample_submission.csv`) are **not** included
> in this repo — download them from the competition page and place them under a local `data/` folder
> (already excluded via `.gitignore`), or point the notebook's file paths to wherever you have them.

## Setup

```bash
pip install -r requirements.txt
jupyter notebook notebook/heavy-equipment-price-prediction.ipynb
```

## Results

Best model: **XGBoost + LightGBM blend**, OOF RMSLE ≈ **0.2034**.

Top predictive features (via XGBoost feature importance): equipment age at sale, operational hours,
inventory category, and sale year — see Section 11 of the notebook for the full plot.
