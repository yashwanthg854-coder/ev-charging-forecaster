"""
generate_data.py
────────────────
Generates synthetic EV charging station load data for training.
Run this first: python generate_data.py
"""

import pandas as pd
import numpy as np

np.random.seed(42)

# ── Config ──────────────────────────────────────────────────────────────────
DAYS        = 120          # 4 months of hourly data
STATIONS    = 5            # number of charging stations
START_DATE  = "2024-01-01"
OUTPUT_PATH = "data/charging_data.csv"

# ── Generate timestamps ──────────────────────────────────────────────────────
timestamps = pd.date_range(start=START_DATE, periods=DAYS * 24, freq="h")

rows = []
for ts in timestamps:
    hour       = ts.hour
    dow        = ts.dayofweek        # 0=Mon … 6=Sun
    is_weekend = int(dow >= 5)
    month      = ts.month

    # Simulate realistic load pattern
    # Morning peak (8–10), Evening peak (18–21), low at night
    base = 2.0
    morning_peak = 4.0 * np.exp(-0.5 * ((hour - 9) / 1.5) ** 2)
    evening_peak = 6.0 * np.exp(-0.5 * ((hour - 19) / 2.0) ** 2)
    weekend_boost = 1.5 if is_weekend else 1.0
    summer_boost  = 1.2 if month in [4, 5, 6, 7] else 1.0

    load = (base + morning_peak + evening_peak) * weekend_boost * summer_boost
    load += np.random.normal(0, 0.5)   # random noise
    load  = max(0.1, load)             # no negative load

    # Weather simulation (Bengaluru climate)
    temp     = 25 + 8 * np.sin((month - 4) * np.pi / 6) + np.random.normal(0, 1.5)
    humidity = 60 + 20 * np.sin((month - 6) * np.pi / 6) + np.random.normal(0, 5)
    humidity = np.clip(humidity, 30, 95)

    rows.append({
        "timestamp":   ts,
        "energy_kwh":  round(load, 3),
        "temperature": round(temp, 1),
        "humidity":    round(humidity, 1),
        "hour":        hour,
        "day_of_week": dow,
        "month":       month,
        "is_weekend":  is_weekend,
    })

df = pd.DataFrame(rows)
df.to_csv(OUTPUT_PATH, index=False)
print(f"✅ Dataset saved → {OUTPUT_PATH}")
print(f"   Rows: {len(df)} | Columns: {list(df.columns)}")
print(df.head())
