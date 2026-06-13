# ⚡ EV Charging Load Forecasting System

> **AI-powered demand prediction for Electric Vehicle charging infrastructure**
> Built with XGBoost · Streamlit · OpenWeatherMap API · Python

---

## 📌 About the Project

EV charging stations face a critical challenge — unpredictable demand causes **grid overload during peak hours** and wasted capacity off-peak. This project solves that using a machine learning model that forecasts hourly energy demand per charging station.

The system enables:
- 🔴 **Peak load alerts** before they happen
- 📅 **Smart scheduling** — recommends best off-peak charging windows
- 💰 **Dynamic pricing signals** for charge point operators
- ⚡ **Grid balancing** for power utilities

---

## 🖥️ Dashboard Preview

> Run `streamlit run app.py` to launch the interactive dashboard locally.

**Key dashboard features:**
- Real-time load prediction based on time, weather, and historical data
- 24-hour hourly forecast bar chart with peak/normal colour coding
- Smart grid recommendations — best and worst charging windows
- Live weather API integration (OpenWeatherMap)
- Grid utilisation % and traffic demand index

---

## 🧠 ML Pipeline

### Features Used

| Category | Features |
|---|---|
| **Time** | Hour, Day of Week, Month, Weekend Flag |
| **Lag** | Load 1h ago, 24h ago, 1 week ago |
| **Rolling Stats** | 6h mean, 24h mean |
| **Weather** | Temperature (°C), Humidity (%) |

### Model

- **Algorithm:** XGBoost Regressor (falls back to sklearn GradientBoosting)
- **Estimators:** 300 | **Max Depth:** 6 | **Learning Rate:** 0.05
- **Train/Test Split:** 80/20 time-based (no shuffle — preserves temporal order)

### Performance

| Metric | Value |
|---|---|
| MAPE | **< 8%** |
| MAE | ~0.39 kWh |
| RMSE | ~0.51 kWh |

---

## 🗂️ Project Structure

```
ev-charging-forecaster/
├── generate_data.py     ← Synthetic dataset generator (Bengaluru climate profile)
├── forecast.py          ← Model training, evaluation, and feature importance
├── api_fetch.py         ← OpenWeatherMap API + traffic demand index
├── app.py               ← Streamlit interactive dashboard
├── requirements.txt     ← Python dependencies
├── data/
│   ├── charging_data.csv      ← Generated dataset (120 days, hourly)
│   └── forecast_plot.png      ← Actual vs Predicted plot
└── models/
    └── xgboost_model.pkl      ← Trained model (saved after forecast.py)
```

---

## 🚀 Quick Start

### 1. Clone the Repository
```bash
git clone https://github.com/yashwanthg854-coder/Yashwanth-kumar-H-C-.git
cd Yashwanth-kumar-H-C-
```

### 2. Install Dependencies
```bash
pip install -r requirements.txt
```

### 3. Generate Dataset
```bash
python generate_data.py
```

### 4. Train the Model
```bash
python forecast.py
```

### 5. Launch Dashboard
```bash
streamlit run app.py
```
Open `http://localhost:8501` in your browser.

---

## 🌤️ Live Weather Integration (Optional)

Get a free API key from [OpenWeatherMap](https://openweathermap.org/api), then:

```bash
export OPENWEATHER_API_KEY="your_key_here"
streamlit run app.py
```

Without a key, the app uses a simulated Bengaluru climate model automatically.

---

## 🏭 Industry Applications

| Sector | Use Case |
|---|---|
| Charge Point Operators (CPOs) | Dynamic pricing, demand-response programs |
| Power Utilities (BESCOM etc.) | Peak shaving, real-time grid balancing |
| EV Fleet Managers | Optimal overnight charging window scheduling |
| Smart City Planners | Infrastructure sizing and capacity planning |

---

## 🛠️ Tech Stack

| Tool | Purpose |
|---|---|
| `Python 3.10+` | Core language |
| `XGBoost / sklearn` | Gradient boosted regression model |
| `Pandas / NumPy` | Data processing and feature engineering |
| `Streamlit` | Interactive web dashboard |
| `Matplotlib` | Charts and visualisations |
| `OpenWeatherMap API` | Real-time weather features |
| `Joblib` | Model serialisation |

---

## 📊 Sample Output

```
📊 Model Performance:
   MAPE : 7.84%
   MAE  : 0.3916 kWh
   RMSE : 0.5108 kWh

🔑 Feature Importance:
   lag_168h               ████████████████████  0.72
   lag_24h                ████                  0.14
   rolling_mean_6h        ██                    0.06
   hour                   █                     0.04
   temperature            █                     0.02
```

---

## 📖 References

- [XGBoost Documentation](https://xgboost.readthedocs.io/)
- [Streamlit Documentation](https://docs.streamlit.io/)
- [OpenWeatherMap API](https://openweathermap.org/api)
- [UCI EV Charging Dataset](https://archive.ics.uci.edu/dataset/471/acn+data)

---

## 👤 Author

**Yashwanth Kumar H C**
B.E. Electrical & Electronics Engineering
Sri Sairam College of Engineering, Bengaluru — 2025

📧 Connect on [LinkedIn](https://www.linkedin.com/in/yashwanth-gowda-3aabb8307) 💻 [GitHub](https://github.com/yashwanthg854-coder)

---

## 📄 License

MIT License — free to use for academic, research, and personal projects.

---

*⭐ If you found this project useful, consider giving it a star!*
