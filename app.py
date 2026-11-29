import datetime as dt

import joblib
import pandas as pd
import requests
import streamlit as st

GEOCODE_URL = "https://geocoding-api.open-meteo.com/v1/search"
FORECAST_URL = "https://api.open-meteo.com/v1/forecast"
DAILY_VARS = [
    "temperature_2m_max", "temperature_2m_min", "relative_humidity_2m_mean",
    "pressure_msl_mean", "cloud_cover_mean", "wind_speed_10m_max",
    "precipitation_sum", "precipitation_hours",
]

st.set_page_config(page_title="Will it rain tomorrow?", page_icon="🌧️")


@st.cache_resource
def load_model():
    saved = joblib.load("models/rain_model.joblib")
    return saved["model"], saved["features"]


def find_city(name):
    """Turn a city name into coordinates with the Open-Meteo geocoding API."""
    response = requests.get(GEOCODE_URL, params={"name": name, "count": 1, "language": "en"}, timeout=10)
    response.raise_for_status()
    results = response.json().get("results")
    return results[0] if results else None


def get_weather(lat, lon):
    """Yesterday's and today's daily weather for one place."""
    params = {
        "latitude": lat, "longitude": lon, "daily": ",".join(DAILY_VARS),
        "past_days": 1, "forecast_days": 1, "timezone": "auto",
    }
    response = requests.get(FORECAST_URL, params=params, timeout=10)
    response.raise_for_status()
    return pd.DataFrame(response.json()["daily"])


def build_features(days):
    """Same features as in the notebook, built from yesterday (row 0) and today (row 1)."""
    yesterday, today = days.iloc[0], days.iloc[1]
    row = {col: today[col] for col in DAILY_VARS}
    row["temp_range"] = today["temperature_2m_max"] - today["temperature_2m_min"]
    row["pressure_change"] = today["pressure_msl_mean"] - yesterday["pressure_msl_mean"]
    row["humidity_change"] = today["relative_humidity_2m_mean"] - yesterday["relative_humidity_2m_mean"]
    row["month"] = dt.date.fromisoformat(today["time"]).month
    return row


model, features = load_model()

st.title("🌧️ Will it rain tomorrow?")
st.write(
    "Type a city and press Enter. The app gets today's weather from Open-Meteo and asks a "
    "Random Forest trained on 12 years of Lahore weather whether it will rain tomorrow."
)

city_name = st.text_input("City", value="Lahore")

if city_name.strip():
    try:
        place = find_city(city_name.strip())
    except requests.RequestException:
        st.error("Could not reach the weather service. Please try again in a minute.")
        st.stop()

    if place is None:
        st.warning("City not found. Try another spelling.")
        st.stop()

    try:
        days = get_weather(place["latitude"], place["longitude"])
    except requests.RequestException:
        st.error("Could not load the weather for this city. Please try again in a minute.")
        st.stop()

    row = build_features(days)
    chance = model.predict_proba(pd.DataFrame([row])[features])[0, 1]

    st.subheader(f"{place['name']}, {place.get('country', '')}")
    col1, col2, col3 = st.columns(3)
    col1.metric("Max / min today", f"{row['temperature_2m_max']:.0f}° / {row['temperature_2m_min']:.0f}°C")
    col2.metric("Humidity", f"{row['relative_humidity_2m_mean']:.0f}%")
    col3.metric("Cloud cover", f"{row['cloud_cover_mean']:.0f}%")

    if chance >= 0.5:
        st.info(f"☔ **Rain likely tomorrow** (model score {chance:.0%})")
    else:
        st.success(f"☀️ **Probably dry tomorrow** (model score {chance:.0%})")

    if place["name"].lower() != "lahore":
        st.caption("The model was trained on Lahore only, so for other cities this is a rough guess.")
    st.caption("A learning project, not an official forecast. On 2023 to 2025 data it caught 3 of 4 rainy days, "
               "but about half of its rain warnings were false alarms.")
