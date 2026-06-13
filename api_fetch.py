"""
api_fetch.py
────────────
Fetches live weather data from OpenWeatherMap API.
Used by app.py for real-time feature injection.

Usage:
    from api_fetch import get_current_weather
    weather = get_current_weather("Bengaluru")
"""

import requests
import os
from datetime import datetime

# ── Config ──────────────────────────────────────────────────────────────────
# Set your API key here OR export as environment variable:
#   export OPENWEATHER_API_KEY="your_key_here"
API_KEY   = os.getenv("OPENWEATHER_API_KEY", "YOUR_API_KEY_HERE")
BASE_URL  = "http://api.openweathermap.org/data/2.5/weather"
CITY      = "Bengaluru"


def get_current_weather(city: str = CITY, api_key: str = API_KEY) -> dict:
    """
    Fetch current weather for a city.
    Returns dict with temperature, humidity, weather_condition.
    Falls back to defaults if API key not set.
    """
    if api_key == "YOUR_API_KEY_HERE":
        # Return simulated weather if no API key provided
        now = datetime.now()
        return _simulate_weather(now.month, now.hour)

    try:
        params   = {"q": city, "appid": api_key, "units": "metric"}
        response = requests.get(BASE_URL, params=params, timeout=5)
        response.raise_for_status()
        data = response.json()

        return {
            "temperature":       round(data["main"]["temp"], 1),
            "humidity":          data["main"]["humidity"],
            "weather_condition": data["weather"][0]["main"],
            "description":       data["weather"][0]["description"].title(),
            "city":              data["name"],
            "source":            "live_api",
        }

    except requests.exceptions.RequestException as e:
        print(f"⚠️  Weather API error: {e}. Using simulated data.")
        return _simulate_weather(datetime.now().month, datetime.now().hour)


def _simulate_weather(month: int, hour: int) -> dict:
    """Simulate Bengaluru weather based on month and hour."""
    import math

    # Seasonal temperature (Bengaluru range: ~18–35°C)
    base_temp = 27 + 6 * math.sin((month - 4) * math.pi / 6)
    # Diurnal variation: cooler at night, hotter at noon
    diurnal   = 4 * math.sin((hour - 6) * math.pi / 12)
    temp      = round(base_temp + diurnal, 1)

    # Humidity: higher in monsoon months (Jun–Sep)
    base_hum  = 55 + 25 * math.sin((month - 3) * math.pi / 6)
    humidity  = round(min(95, max(30, base_hum)), 1)

    conditions = {
        range(6, 11):  "Clear",
        range(11, 16): "Clouds" if month in [6, 7, 8, 9] else "Clear",
        range(16, 20): "Rain"   if month in [6, 7, 8, 9] else "Clear",
        range(20, 24): "Clouds",
        range(0, 6):   "Clear",
    }
    condition = "Clear"
    for hour_range, cond in conditions.items():
        if hour in hour_range:
            condition = cond
            break

    return {
        "temperature":       temp,
        "humidity":          humidity,
        "weather_condition": condition,
        "description":       f"Simulated ({condition})",
        "city":              "Bengaluru (simulated)",
        "source":            "simulated",
    }


def get_traffic_index(hour: int, is_weekend: bool) -> float:
    """
    Returns a traffic congestion index (0–1).
    Higher traffic → more EVs arriving → higher charging demand.
    """
    if is_weekend:
        # Weekend: mild mid-day peak
        peaks = {10: 0.5, 11: 0.6, 12: 0.7, 13: 0.65, 17: 0.6, 18: 0.55}
    else:
        # Weekday: sharp morning and evening peaks
        peaks = {8: 0.85, 9: 0.95, 10: 0.7, 17: 0.9, 18: 1.0, 19: 0.8}

    return peaks.get(hour, 0.3)


# ── Test ─────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    weather = get_current_weather()
    print("🌤️  Current Weather:")
    for k, v in weather.items():
        print(f"   {k:<22}: {v}")

    print("\n🚗 Traffic Index (sample):")
    for h in [8, 12, 18, 22]:
        idx = get_traffic_index(h, is_weekend=False)
        bar = "█" * int(idx * 20)
        print(f"   Hour {h:02d}:00  {bar:<20} {idx:.2f}")
