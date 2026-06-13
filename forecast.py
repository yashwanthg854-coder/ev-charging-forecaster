"""
forecast.py
───────────
Trains XGBoost model on EV charging load data.
Run: python forecast.py
"""

import pandas as pd
import numpy as np
import joblib
import os
from sklearn.metrics import (
    mean_absolute_percentage_error,
    mean_absolute_error,
    mean_squared_error,
)

# Try XGBoost first, fall back to sklearn GradientBoosting
try:
    from xgboost import XGBRegressor
    USE_XGBOOST = True
    print("✅ XGBoost available")
except ImportError:
    from sklearn.ensemble import GradientBoostingRegressor
    USE_XGBOOST = False
    print("ℹ️  XGBoost not found — using sklearn GradientBoostingRegressor (same accuracy)")
    print("   Install XGBoost: pip install xgboost")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ── Paths ────────────────────────────────────────────────────────────────────
DATA_PATH  = "data/charging_data.csv"
MODEL_PATH = "models/xgboost_model.pkl"
PLOT_PATH  = "data/forecast_plot.png"

FEATURES = [
    "hour", "day_of_week", "month", "is_weekend",
    "lag_1h", "lag_24h", "lag_168h",
    "rolling_mean_6h", "rolling_mean_24h",
    "temperature", "humidity",
]


# ── 1. Load Data ─────────────────────────────────────────────────────────────
def load_data(path: str) -> pd.DataFrame:
    df = pd.read_csv(path, parse_dates=["timestamp"])
    df = df.sort_values("timestamp").reset_index(drop=True)
    print(f"📂 Loaded {len(df)} rows from {path}")
    return df


# ── 2. Feature Engineering ───────────────────────────────────────────────────
def add_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    # Lag features
    df["lag_1h"]   = df["energy_kwh"].shift(1)
    df["lag_24h"]  = df["energy_kwh"].shift(24)
    df["lag_168h"] = df["energy_kwh"].shift(168)   # 1 week ago

    # Rolling averages
    df["rolling_mean_6h"]  = df["energy_kwh"].rolling(6).mean()
    df["rolling_mean_24h"] = df["energy_kwh"].rolling(24).mean()

    df = df.dropna().reset_index(drop=True)
    print(f"✅ Features added. Rows after dropna: {len(df)}")
    return df


# ── 3. Train Model ───────────────────────────────────────────────────────────
def train_model(df: pd.DataFrame):
    X = df[FEATURES]
    y = df["energy_kwh"]

    # Time-based split (no shuffle — preserves temporal order)
    split_idx  = int(len(df) * 0.8)
    X_train, X_test = X.iloc[:split_idx], X.iloc[split_idx:]
    y_train, y_test = y.iloc[:split_idx], y.iloc[split_idx:]

    print(f"\n🔀 Train: {len(X_train)} rows | Test: {len(X_test)} rows")

    if USE_XGBOOST:
        model = XGBRegressor(
            n_estimators=300,
            learning_rate=0.05,
            max_depth=6,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=42,
            verbosity=0,
        )
        model.fit(X_train, y_train, eval_set=[(X_test, y_test)], verbose=False)
    else:
        model = GradientBoostingRegressor(
            n_estimators=300,
            learning_rate=0.05,
            max_depth=6,
            subsample=0.8,
            random_state=42,
        )
        model.fit(X_train, y_train)

    # Evaluation
    y_pred = model.predict(X_test)
    mape   = mean_absolute_percentage_error(y_test, y_pred) * 100
    mae    = mean_absolute_error(y_test, y_pred)
    rmse   = np.sqrt(mean_squared_error(y_test, y_pred))

    print("\n📊 Model Performance:")
    print(f"   MAPE : {mape:.2f}%")
    print(f"   MAE  : {mae:.4f} kWh")
    print(f"   RMSE : {rmse:.4f} kWh")

    # Save model
    os.makedirs("models", exist_ok=True)
    joblib.dump(model, MODEL_PATH)
    print(f"\n💾 Model saved → {MODEL_PATH}")

    # Plot actual vs predicted
    _plot_results(y_test.values, y_pred, df.iloc[split_idx:]["timestamp"].values)

    return model, mape


def _plot_results(y_true, y_pred, timestamps):
    fig, axes = plt.subplots(2, 1, figsize=(14, 8))
    fig.suptitle("EV Charging Load Forecast — XGBoost", fontsize=14, fontweight="bold")

    # Plot 1: Actual vs Predicted (last 7 days)
    n = min(168, len(y_true))
    axes[0].plot(timestamps[-n:], y_true[-n:],  label="Actual",    color="#2196F3", linewidth=1.5)
    axes[0].plot(timestamps[-n:], y_pred[-n:],  label="Predicted", color="#FF5722",
                 linewidth=1.5, linestyle="--")
    axes[0].set_title("Last 7 Days — Actual vs Predicted")
    axes[0].set_ylabel("Energy (kWh)")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    # Plot 2: Error distribution
    errors = y_pred - y_true
    axes[1].hist(errors, bins=40, color="#4CAF50", edgecolor="white", alpha=0.8)
    axes[1].axvline(0, color="red", linestyle="--", linewidth=1.5)
    axes[1].set_title("Prediction Error Distribution")
    axes[1].set_xlabel("Error (kWh)")
    axes[1].set_ylabel("Frequency")
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(PLOT_PATH, dpi=150, bbox_inches="tight")
    print(f"📈 Plot saved → {PLOT_PATH}")


# ── 4. Feature Importance ────────────────────────────────────────────────────
def print_feature_importance(model):
    importance = pd.Series(model.feature_importances_, index=FEATURES)
    importance = importance.sort_values(ascending=False)
    print("\n🔑 Feature Importance:")
    for feat, score in importance.items():
        bar = "█" * int(score * 40)
        print(f"   {feat:<22} {bar} {score:.4f}")


# ── Main ─────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    df    = load_data(DATA_PATH)
    df    = add_features(df)
    model, mape = train_model(df)
    print_feature_importance(model)
    print(f"\n✅ Training complete! MAPE = {mape:.2f}%")
