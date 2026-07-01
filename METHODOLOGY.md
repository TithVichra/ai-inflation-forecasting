# AI Inflation Forecasting — Methodology

## Overview

This project forecasts US inflation using a supervised machine learning pipeline that combines multiple econometric indicators and ensemble modeling. It produces both **short-term (1-quarter-ahead)** and **long-term (4-quarters-ahead)** CPI inflation forecasts.

## Data

### Input Series

| Series ID | Description | Frequency |
|---|---|---|
| CPIAUCSL | Consumer Price Index (All Urban Consumers) | Monthly |
| PCE | Personal Consumption Expenditures Price Index | Monthly |
| A191RI1Q225SBEA | Real GDP (Quarterly Percent Change) | Quarterly |
| POILWTIUSDM | WTI Crude Oil Price | Monthly |
| PPIACO | Producer Price Index (All Commodities) | Monthly |
| CIS1020000000000I | Unit Labor Costs | Quarterly |
| FRBATLWGTUMHWGO | Atlanta Fed Wage Growth Tracker | Monthly |
| UMCSENT | University of Michigan Consumer Sentiment | Monthly |
| IR | Interest Rate (Treasury yield proxy) | Monthly |

All series are resampled to **quarterly frequency** (end-of-quarter values).

### Feature Engineering

1. **Year-over-year transformation:** Price indices (CPI, PCE, PPI, oil, labor costs, interest rates) are converted to annualized percent changes: `(value / value(t-4) - 1) * 100`.
2. **Lagged features:** Each raw series is lagged by 1, 2, and 4 quarters to serve as predictors.
3. **Target variables:**
   - `y_short`: 1-quarter-ahead CPI inflation (t+1)
   - `y_long`: 4-quarters-ahead CPI inflation (t+4)

### Preprocessing

- Missing values are forward-filled (max 2 periods) then backward-filled.
- Features are standardized (z-score) using `StandardScaler`, fit on the training + validation set only.

## Modeling

### Train / Validation / Test Split

| Split | Proportion | Use |
|---|---|---|
| Training | 70% | Model fitting |
| Validation | 15% | Hyperparameter tuning via time-series cross-validation |
| Test | 15% | Final out-of-sample evaluation |

A **time-series split** (`TimeSeriesSplit` with 5 folds) preserves temporal order during cross-validation.

### Short-Term Models (t+1)

| Model | Hyperparameter Tuning |
|---|---|
| **LASSO** (L1-regularized linear regression) | Alpha searched over `logspace(-3, 1, 20)` |
| **ElasticNet** (L1 + L2 regularization) | Alpha × l1_ratio grid search (10 × 5 combinations) |

A **forecast combination** (simple average of LASSO and ElasticNet predictions) serves as the final short-term ensemble.

### Long-Term Models (t+4)

| Model | Hyperparameter Tuning |
|---|---|
| **XGBoost** | Grid search over `max_depth` (2–4), `learning_rate` (0.01–0.1), `subsample` (0.8–1.0), `colsample_bytree` (0.8–1.0) |
| **Random Forest** | Grid search over `n_estimators` (100–300) and `max_depth` (3–7) |

A **forecast combination** (simple average of XGBoost and Random Forest) is used as the final long-term ensemble.

### Baseline

A **Random Walk** model — predicting that next period's inflation equals the current CPI annualized change — is used as the naive benchmark.

## Evaluation Metrics

- **RMSE** (Root Mean Squared Error)
- **MAE** (Mean Absolute Error)
- **R²** (Coefficient of Determination)

All models are evaluated on the held-out test set. The forecast combination is compared against individual models and the random walk baseline.

## Dependencies

```
pandas
numpy
scikit-learn
xgboost
```

See `Requirements.txt` for version constraints.
