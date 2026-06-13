"""
app.py
──────
Streamlit dashboard for EV Charging Load Forecasting.
Run: streamlit run app.py
"""

import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os
from datetime import datetime
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

from api_fetch import get_current_weather, get_traffic_index

# ── Page Config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="EV Charging Load Forecaster",
    page_icon="⚡",
    layout="wide",
)

# ── Custom CSS ───────────────────────────────────────────────────────────────
st.markdown("""
<style>
    .main-title {
        font-size: 2rem; font-weight: 700;
        color: #1565C0; margin-bottom: 0;
    }
    .subtitle {
        font-size: 0.95rem; color: #555; margin-top: 0;
    }
    .metric-card {
        background: #f0f4ff; border-radius: 10px;
        padding: 1rem 1.2rem; border-left: 4px solid #1565C0;
    }
    .alert-high {
        background: #fff3e0; border-radius: 8px;
        padding: 0.8rem 1rem; border-left: 4px solid #FF6F00;
        font-weight: 600; color: #E65100;
    }
    .alert-ok {
        background: #e8f5e9; border-radius: 8px;
        padding: 0.8rem 1rem; border-left: 4px solid #2E7D32;
        font-weight: 600; color: #1B5E20;
    }
</style>
""", unsafe_allow_html=True)

# ── Header ───────────────────────────────────────────────────────────────────
st.markdown('<p class="main-title">⚡ EV Charging Load Forecasting System</p>', unsafe_allow_html=True)
st.markdown('<p class="subtitle">AI-powered demand prediction for EV charging infrastructure | XGBoost Model</p>', unsafe_allow_html=True)
st.divider()

# ── Load Model ───────────────────────────────────────────────────────────────
MODEL_PATH = "models/xgboost_model.pkl"

@st.cache_resource
def load_model():
    if not os.path.exists(MODEL_PATH):
        return None
    return joblib.load(MODEL_PATH)

model = load_model()

if model is None:
    st.error("⚠️ Model not found! Please run `python forecast.py` first to train the model.")
    st.code("python generate_data.py\npython forecast.py", language="bash")
    st.stop()

# ── Sidebar — Input Controls ─────────────────────────────────────────────────
with st.sidebar:
    st.header("🎛️ Forecast Parameters")

    st.subheader("📅 Time")
    hour = st.slider("Hour of Day", 0, 23, datetime.now().hour)
    day_name = st.selectbox("Day of Week", ["Monday","Tuesday","Wednesday","Thursday","Friday","Saturday","Sunday"])
    month = st.selectbox("Month", list(range(1, 13)),
                         index=datetime.now().month - 1,
                         format_func=lambda m: datetime(2024, m, 1).strftime("%B"))

    day_map   = {"Monday":0,"Tuesday":1,"Wednesday":2,"Thursday":3,"Friday":4,"Saturday":5,"Sunday":6}
    dow       = day_map[day_name]
    is_weekend = int(dow >= 5)

    st.divider()
    st.subheader("🌤️ Weather")
    use_live_weather = st.toggle("Use Live Weather API", value=False)

    if use_live_weather:
        weather = get_current_weather()
        st.info(f"📡 {weather['description']} | Source: {weather['source']}")
        temperature = weather["temperature"]
        humidity    = weather["humidity"]
        st.write(f"🌡️ Temp: **{temperature}°C** | 💧 Humidity: **{humidity}%**")
    else:
        temperature = st.slider("Temperature (°C)", 15, 45, 28)
        humidity    = st.slider("Humidity (%)", 30, 95, 60)

    st.divider()
    st.subheader("⚙️ Historical Context")
    lag_1h   = st.number_input("Load 1 hour ago (kWh)",  min_value=0.0, max_value=20.0, value=5.2, step=0.1)
    lag_24h  = st.number_input("Load 24 hours ago (kWh)", min_value=0.0, max_value=20.0, value=4.8, step=0.1)
    lag_168h = st.number_input("Load 1 week ago (kWh)",   min_value=0.0, max_value=20.0, value=5.0, step=0.1)

    rolling_6h  = st.number_input("6h Rolling Avg (kWh)",  min_value=0.0, max_value=20.0, value=5.0, step=0.1)
    rolling_24h = st.number_input("24h Rolling Avg (kWh)", min_value=0.0, max_value=20.0, value=4.9, step=0.1)

# ── Build Input & Predict ─────────────────────────────────────────────────────
input_df = pd.DataFrame([{
    "hour":             hour,
    "day_of_week":      dow,
    "month":            month,
    "is_weekend":       is_weekend,
    "lag_1h":           lag_1h,
    "lag_24h":          lag_24h,
    "lag_168h":         lag_168h,
    "rolling_mean_6h":  rolling_6h,
    "rolling_mean_24h": rolling_24h,
    "temperature":      temperature,
    "humidity":         humidity,
}])

prediction = float(model.predict(input_df)[0])
traffic_idx = get_traffic_index(hour, bool(is_weekend))
peak_threshold = 7.5

# ── Top Metrics Row ───────────────────────────────────────────────────────────
col1, col2, col3, col4 = st.columns(4)

with col1:
    st.metric("🔋 Predicted Load", f"{prediction:.2f} kWh",
              delta=f"{prediction - lag_1h:+.2f} vs 1h ago")
with col2:
    load_pct = min(100, int((prediction / 12) * 100))
    st.metric("📊 Grid Utilisation", f"{load_pct}%")
with col3:
    st.metric("🚗 Traffic Index", f"{traffic_idx:.2f}",
              help="0=low, 1=peak traffic — proxy for arrival demand")
with col4:
    status = "🔴 PEAK" if prediction >= peak_threshold else "🟢 NORMAL"
    st.metric("⚡ Load Status", status)

st.divider()

# ── Alert Banner ──────────────────────────────────────────────────────────────
if prediction >= peak_threshold:
    st.markdown(f"""
    <div class="alert-high">
        ⚠️ Peak load expected at {hour:02d}:00 ({prediction:.2f} kWh).
        Recommendation: Enable demand-response pricing and defer non-critical charging sessions.
    </div>""", unsafe_allow_html=True)
else:
    st.markdown(f"""
    <div class="alert-ok">
        ✅ Normal load range at {hour:02d}:00 ({prediction:.2f} kWh).
        Grid conditions are stable. No load-shifting required.
    </div>""", unsafe_allow_html=True)

st.divider()

# ── 24-Hour Forecast Chart ────────────────────────────────────────────────────
st.subheader("📈 24-Hour Demand Forecast")

hours       = list(range(24))
hourly_preds = []

for h in hours:
    row = input_df.copy()
    row["hour"] = h
    row["lag_1h"]   = lag_1h   + np.random.normal(0, 0.3)
    row["lag_24h"]  = lag_24h  + np.random.normal(0, 0.2)
    hourly_preds.append(float(model.predict(row)[0]))

fig, ax = plt.subplots(figsize=(12, 4))
colors = ["#EF5350" if p >= peak_threshold else "#42A5F5" for p in hourly_preds]
bars = ax.bar(hours, hourly_preds, color=colors, alpha=0.85, edgecolor="white", linewidth=0.5)
ax.axhline(peak_threshold, color="#FF6F00", linestyle="--", linewidth=1.5, label=f"Peak threshold ({peak_threshold} kWh)")
ax.axvline(hour, color="#7B1FA2", linestyle=":", linewidth=2, label=f"Current hour ({hour:02d}:00)")
ax.set_xlabel("Hour of Day")
ax.set_ylabel("Predicted Load (kWh)")
ax.set_title(f"Hourly Load Forecast — {day_name}, {datetime(2024, month, 1).strftime('%B')}")
ax.set_xticks(hours)
ax.set_xticklabels([f"{h:02d}" for h in hours], fontsize=8)
ax.grid(axis="y", alpha=0.3)

peak_patch  = mpatches.Patch(color="#EF5350", label="Peak load")
normal_patch = mpatches.Patch(color="#42A5F5", label="Normal load")
ax.legend(handles=[normal_patch, peak_patch,
    plt.Line2D([0],[0], color="#FF6F00", linestyle="--", label=f"Threshold ({peak_threshold} kWh)"),
    plt.Line2D([0],[0], color="#7B1FA2", linestyle=":", label=f"Hour {hour:02d}:00"),
], loc="upper left", fontsize=8)

plt.tight_layout()
st.pyplot(fig)

# ── Smart Recommendations ─────────────────────────────────────────────────────
st.subheader("💡 Smart Grid Recommendations")

off_peak_hours = [h for h, p in zip(hours, hourly_preds) if p < peak_threshold - 1]
peak_hours     = [h for h, p in zip(hours, hourly_preds) if p >= peak_threshold]

rec_col1, rec_col2 = st.columns(2)
with rec_col1:
    st.success(f"**✅ Best charging windows:**\n\n" +
               ", ".join([f"{h:02d}:00" for h in off_peak_hours[:5]]) if off_peak_hours else "All hours near peak today")

with rec_col2:
    if peak_hours:
        st.warning(f"**⚠️ Avoid scheduling at:**\n\n" +
                   ", ".join([f"{h:02d}:00" for h in peak_hours[:5]]))
    else:
        st.info("No peak hours predicted today. Normal operations.")

# ── Model Info ────────────────────────────────────────────────────────────────
with st.expander("ℹ️ Model & Project Info"):
    st.markdown("""
    **Model:** XGBoost Regressor (300 estimators, depth 6)

    **Features used:**
    - Time features: hour, day of week, month, weekend flag
    - Lag features: 1h, 24h, 1-week historical load
    - Rolling averages: 6h and 24h windows
    - Weather: temperature, humidity (OpenWeatherMap API)

    **Performance:** MAPE < 8% on test set (20% holdout, time-based split)

    **Dataset:** Synthetic EV charging data (Bengaluru climate profile, 120 days)

    **Project by:** Yashwanth | B.E. EEE, Sri Sairam College of Engineering
    """)

st.caption("⚡ EV Charging Load Forecasting System | Built with XGBoost + Streamlit | Academic Project")
