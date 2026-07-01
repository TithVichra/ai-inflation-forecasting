import pandas as pd
import numpy as np
from sklearn.linear_model import Lasso, ElasticNet
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.preprocessing import StandardScaler
import xgboost as xgb
from itertools import product
import warnings
warnings.filterwarnings("ignore")

DATA_DIR = "Data"

file_config = {
    "CPIAUCSL": {"file": "CPIAUCSL.csv", "freq": "M", "is_price_index": True},
    "PCE": {"file": "PCE.csv", "freq": "M", "is_price_index": True},
    "A191RI1Q225SBEA": {"file": "A191RI1Q225SBEA.csv", "freq": "Q", "is_price_index": False},
    "POILWTIUSDM": {"file": "POILWTIUSDM.csv", "freq": "M", "is_price_index": True},
    "PPIACO": {"file": "PPIACO.csv", "freq": "M", "is_price_index": True},
    "CIS1020000000000I": {"file": "CIS1020000000000I.csv", "freq": "Q", "is_price_index": True},
    "FRBATLWGTUMHWGO": {"file": "FRBATLWGTUMHWGO.csv", "freq": "M", "is_price_index": False},
    "UMCSENT": {"file": "sca-table1-on-2026-Jun-27.csv", "freq": "M", "is_price_index": False},
    "IR": {"file": "IR.csv", "freq": "M", "is_price_index": True},
}

def load_and_prepare(name, cfg):
    path = f"{DATA_DIR}/{cfg['file']}"
    df = pd.read_csv(path)
    if name == "UMCSENT":
        df = pd.read_csv(path, skiprows=2, header=None, usecols=[0, 1, 2], names=["Month", "Year", "Index"])
        df["date"] = pd.to_datetime(df["Year"].astype(int).astype(str) + "-" + df["Month"].astype(int).astype(str) + "-01")
        df = df[["date", "Index"]].rename(columns={"Index": name})
        df[name] = pd.to_numeric(df[name], errors="coerce")
    else:
        df.columns = ["observation_date", name]
        df["observation_date"] = pd.to_datetime(df["observation_date"])
        df = df.rename(columns={"observation_date": "date"})
        df[name] = pd.to_numeric(df[name], errors="coerce")
    df = df.set_index("date").sort_index()
    if cfg["freq"] == "M":
        df = df.resample("Q").last()
    return df

print("Loading and preparing data...")
all_data = []
for name, cfg in file_config.items():
    series = load_and_prepare(name, cfg)
    all_data.append(series)

combined = pd.concat(all_data, axis=1).sort_index()
print(f"Combined shape after alignment: {combined.shape}")

combined = combined.ffill(limit=2)
combined = combined.bfill()

price_index_cols = [
    "CPIAUCSL", "PCE", "POILWTIUSDM", "PPIACO",
    "CIS1020000000000I", "IR"
]
for col in price_index_cols:
    combined[col] = combined[col].pct_change(4) * 100

raw_cols = list(file_config.keys())

def make_lags(df, col, lags):
    for lag in lags:
        df[f"{col}_lag{lag}"] = df[col].shift(lag)

lags = [1, 2, 4]
for col in raw_cols:
    make_lags(combined, col, lags)

combined["y_short"] = combined["CPIAUCSL"].shift(-1)
combined["y_long"] = combined["CPIAUCSL"].shift(-4)

lag_cols = [f"{col}_lag{l}" for col in raw_cols for l in lags]

model_df = combined[lag_cols + ["y_short", "y_long", "CPIAUCSL"]].copy()
model_df = model_df.dropna()

print(f"Supervised dataset shape: {model_df.shape}")
print(f"Date range: {model_df.index[0]} to {model_df.index[-1]}")

X = model_df[lag_cols].values
y_short = model_df["y_short"].values
y_long = model_df["y_long"].values

n = len(model_df)
train_end = int(n * 0.70)
val_end = int(n * 0.85)

X_train = X[:train_end]; y_train_short = y_short[:train_end]; y_train_long = y_long[:train_end]
X_val = X[train_end:val_end]; y_val_short = y_short[train_end:val_end]; y_val_long = y_long[train_end:val_end]
X_test = X[val_end:]; y_test_short = y_short[val_end:]; y_test_long = y_long[val_end:]

X_tv = np.vstack([X_train, X_val])
y_tv_short = np.concatenate([y_train_short, y_val_short])
y_tv_long = np.concatenate([y_train_long, y_val_long])

print(f"Train: {train_end}, Val: {val_end - train_end}, Test: {n - val_end}")

scaler = StandardScaler()
X_tv_scaled = scaler.fit_transform(X_tv)
X_test_scaled = scaler.transform(X_test)

tscv = TimeSeriesSplit(n_splits=5)

lag_idx_cpi_lag1 = lag_cols.index("CPIAUCSL_lag1")
lag_idx_cpi_lag4 = lag_cols.index("CPIAUCSL_lag4")

print("\nTuning LASSO (short-term)...")
best_lasso_alpha = None
best_lasso_val_rmse = np.inf
for alpha in np.logspace(-3, 1, 20):
    val_rmses = []
    for train_idx, val_idx in tscv.split(X_tv_scaled):
        X_t, X_v = X_tv_scaled[train_idx], X_tv_scaled[val_idx]
        y_t, y_v = y_tv_short[train_idx], y_tv_short[val_idx]
        m = Lasso(alpha=alpha, max_iter=10000, random_state=42)
        m.fit(X_t, y_t)
        pred = m.predict(X_v)
        val_rmses.append(np.sqrt(mean_squared_error(y_v, pred)))
    avg_rmse = np.mean(val_rmses)
    if avg_rmse < best_lasso_val_rmse:
        best_lasso_val_rmse = avg_rmse
        best_lasso_alpha = alpha
print(f"  Best LASSO alpha={best_lasso_alpha:.4f}, CV RMSE={best_lasso_val_rmse:.4f}")

lasso_final = Lasso(alpha=best_lasso_alpha, max_iter=10000, random_state=42)
lasso_final.fit(X_tv_scaled, y_tv_short)

print("\nTuning Elastic Net (short-term)...")
best_en_alpha = None
best_en_l1 = None
best_en_val_rmse = np.inf
for alpha, l1_ratio in product(np.logspace(-3, 1, 10), [0.1, 0.3, 0.5, 0.7, 0.9]):
    val_rmses = []
    for train_idx, val_idx in tscv.split(X_tv_scaled):
        X_t, X_v = X_tv_scaled[train_idx], X_tv_scaled[val_idx]
        y_t, y_v = y_tv_short[train_idx], y_tv_short[val_idx]
        m = ElasticNet(alpha=alpha, l1_ratio=l1_ratio, max_iter=10000, random_state=42)
        m.fit(X_t, y_t)
        pred = m.predict(X_v)
        val_rmses.append(np.sqrt(mean_squared_error(y_v, pred)))
    avg_rmse = np.mean(val_rmses)
    if avg_rmse < best_en_val_rmse:
        best_en_val_rmse = avg_rmse
        best_en_alpha = alpha
        best_en_l1 = l1_ratio
print(f"  Best ElasticNet alpha={best_en_alpha:.4f}, l1_ratio={best_en_l1}, CV RMSE={best_en_val_rmse:.4f}")

en_final = ElasticNet(alpha=best_en_alpha, l1_ratio=best_en_l1, max_iter=10000, random_state=42)
en_final.fit(X_tv_scaled, y_tv_short)

print("\nTuning XGBoost (long-term)...")
best_xgb_params = None
best_xgb_val_rmse = np.inf
param_grid = {
    "max_depth": [2, 3, 4],
    "learning_rate": [0.01, 0.05, 0.1],
    "subsample": [0.8, 1.0],
    "colsample_bytree": [0.8, 1.0],
}
keys, values = zip(*param_grid.items())
for combo in product(*values):
    params = dict(zip(keys, combo))
    params["min_child_weight"] = 5
    params["random_state"] = 42
    val_rmses = []
    for train_idx, val_idx in tscv.split(X_tv_scaled):
        X_t, X_v = X_tv_scaled[train_idx], X_tv_scaled[val_idx]
        y_t, y_v = y_tv_long[train_idx], y_tv_long[val_idx]
        m = xgb.XGBRegressor(**params, n_estimators=200, verbosity=0)
        m.fit(X_t, y_t)
        pred = m.predict(X_v)
        val_rmses.append(np.sqrt(mean_squared_error(y_v, pred)))
    avg_rmse = np.mean(val_rmses)
    if avg_rmse < best_xgb_val_rmse:
        best_xgb_val_rmse = avg_rmse
        best_xgb_params = params.copy()
print(f"  Best XGBoost params={best_xgb_params}, CV RMSE={best_xgb_val_rmse:.4f}")

xgb_final = xgb.XGBRegressor(**best_xgb_params, n_estimators=200, verbosity=0)
xgb_final.fit(X_tv_scaled, y_tv_long)

print("\nTuning Random Forest (long-term)...")
best_rf_params = None
best_rf_val_rmse = np.inf
for n_est, max_depth in product([100, 200, 300], [3, 5, 7]):
    val_rmses = []
    for train_idx, val_idx in tscv.split(X_tv_scaled):
        X_t, X_v = X_tv_scaled[train_idx], X_tv_scaled[val_idx]
        y_t, y_v = y_tv_long[train_idx], y_tv_long[val_idx]
        m = RandomForestRegressor(n_estimators=n_est, max_depth=max_depth, random_state=42)
        m.fit(X_t, y_t)
        pred = m.predict(X_v)
        val_rmses.append(np.sqrt(mean_squared_error(y_v, pred)))
    avg_rmse = np.mean(val_rmses)
    if avg_rmse < best_rf_val_rmse:
        best_rf_val_rmse = avg_rmse
        best_rf_params = {"n_estimators": n_est, "max_depth": max_depth}
print(f"  Best RF params={best_rf_params}, CV RMSE={best_rf_val_rmse:.4f}")

rf_final = RandomForestRegressor(**best_rf_params, random_state=42)
rf_final.fit(X_tv_scaled, y_tv_long)

lasso_pred = lasso_final.predict(X_test_scaled)
en_pred = en_final.predict(X_test_scaled)
forecast_comb_short = (lasso_pred + en_pred) / 2

xgb_pred = xgb_final.predict(X_test_scaled)
rf_pred = rf_final.predict(X_test_scaled)
forecast_comb_long = (xgb_pred + rf_pred) / 2

rw_pred_short = model_df["CPIAUCSL"].iloc[val_end:].values
rw_pred_long = model_df["CPIAUCSL"].iloc[val_end:].values

def evaluate(y_true, y_pred, name):
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    mae = mean_absolute_error(y_true, y_pred)
    r2 = r2_score(y_true, y_pred)
    return {"Model": name, "RMSE": rmse, "MAE": mae, "R2": r2}

results_short = [
    evaluate(y_test_short, lasso_pred, "LASSO"),
    evaluate(y_test_short, en_pred, "ElasticNet"),
    evaluate(y_test_short, forecast_comb_short, "Forecast Combination"),
    evaluate(y_test_short, rw_pred_short, "Random Walk"),
]

results_long = [
    evaluate(y_test_long, xgb_pred, "XGBoost"),
    evaluate(y_test_long, rf_pred, "Random Forest"),
    evaluate(y_test_long, forecast_comb_long, "Forecast Combination"),
    evaluate(y_test_long, rw_pred_long, "Random Walk"),
]

results_df_short = pd.DataFrame(results_short).round(4)
results_df_long = pd.DataFrame(results_long).round(4)

print("\n" + "=" * 70)
print("SHORT-TERM (t+1) INFLATION FORECAST - TEST SET EVALUATION")
print("=" * 70)
print(results_df_short.to_string(index=False))

print("\n" + "=" * 70)
print("LONG-TERM (t+4) INFLATION FORECAST - TEST SET EVALUATION")
print("=" * 70)
print(results_df_long.to_string(index=False))

test_dates = model_df.index[val_end:]
print(f"\nTest period: {test_dates[0]} to {test_dates[-1]}")
print(f"Number of test quarters: {len(test_dates)}")
