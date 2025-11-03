import streamlit as st
import pandas as pd
import numpy as np
import requests
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, r2_score
import os

# ----------------------------
# 1️⃣ Load API Keys (Optional)
# ----------------------------
ORS_API_KEY = st.secrets.get("ORS_API_KEY", None)
OPENWEATHER_API_KEY = st.secrets.get("OPENWEATHER_API_KEY", None)

# ----------------------------
# 2️⃣ Generate Synthetic Dataset
# ----------------------------
def generate_enhanced_dataset(n=500):
    np.random.seed(42)
    modes = ["Car", "Bike", "Bus", "Metro", "Walk"]
    weather_conditions = ["Clear", "Rain", "Fog", "Snow", "Cloudy"]
    traffic_levels = ["Low", "Medium", "High"]
    day_types = ["Weekday", "Weekend"]

    data = {
        "distance_km": np.random.uniform(1, 50, n),
        "mode": np.random.choice(modes, n),
        "weather": np.random.choice(weather_conditions, n),
        "traffic": np.random.choice(traffic_levels, n),
        "day_type": np.random.choice(day_types, n),
    }

    df = pd.DataFrame(data)

    base_time = df["distance_km"] * np.random.uniform(1.2, 2.0, n)
    traffic_factor = df["traffic"].map({"Low": 0.9, "Medium": 1.2, "High": 1.5})
    weather_factor = df["weather"].map({"Clear": 1.0, "Cloudy": 1.1, "Rain": 1.3, "Fog": 1.4, "Snow": 1.6})
    mode_factor = df["mode"].map({"Car": 1.0, "Bike": 0.9, "Bus": 1.3, "Metro": 0.8, "Walk": 2.5})

    df["duration_min"] = base_time * traffic_factor * weather_factor * mode_factor
    return df

# ----------------------------
# 3️⃣ Train Models
# ----------------------------
@st.cache_resource
def train_models():
    df = generate_enhanced_dataset()
    X = pd.get_dummies(df.drop("duration_min", axis=1), drop_first=True)
    y = df["duration_min"]

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # Gradient Boosting
    gb_model = GradientBoostingRegressor()
    gb_model.fit(X_train, y_train)
    gb_pred = gb_model.predict(X_test)

    # Random Forest
    rf_model = RandomForestRegressor()
    rf_model.fit(X_train, y_train)
    rf_pred = rf_model.predict(X_test)

    # Metrics
    results = {
        "Gradient Boosting": {
            "MAE": mean_absolute_error(y_test, gb_pred),
            "R2": r2_score(y_test, gb_pred),
            "Model": gb_model
        },
        "Random Forest": {
            "MAE": mean_absolute_error(y_test, rf_pred),
            "R2": r2_score(y_test, rf_pred),
            "Model": rf_model
        }
    }

    return df, results

df, results = train_models()

# ----------------------------
# 4️⃣ Streamlit UI
# ----------------------------
st.title("🚦 Smart Commute Predictor")
st.write("Predict travel time, analyze routes, and get insights based on traffic & weather conditions.")

# Sidebar Mode
mode_choice = st.sidebar.radio("Choose Mode", ["Offline ML Prediction", "Live API Integration", "Visual Insights", "Model Comparison"])

# ----------------------------
# 5️⃣ Offline ML Mode
# ----------------------------
if mode_choice == "Offline ML Prediction":
    st.subheader("🧠 Offline Prediction (Using ML Model)")

    model = results["Gradient Boosting"]["Model"]
    distance = st.number_input("Enter distance (km)", 1.0, 100.0, 10.0)
    mode = st.selectbox("Transport Mode", ["Car", "Bike", "Bus", "Metro", "Walk"])
    traffic = st.selectbox("Traffic Level", ["Low", "Medium", "High"])
    weather = st.selectbox("Weather", ["Clear", "Cloudy", "Rain", "Fog", "Snow"])
    day_type = st.selectbox("Day Type", ["Weekday", "Weekend"])

    if st.button("Predict Commute Time"):
        user_df = pd.DataFrame([{
            "distance_km": distance,
            "mode": mode,
            "traffic": traffic,
            "weather": weather,
            "day_type": day_type
        }])
        X_input = pd.get_dummies(user_df)
        X_input = X_input.reindex(columns=model.feature_names_in_, fill_value=0)
        prediction = model.predict(X_input)[0]

        st.success(f"Estimated Commute Duration: ⏱️ {prediction:.2f} minutes")

# ----------------------------
# 6️⃣ Visual Insights
# ----------------------------
elif mode_choice == "Visual Insights":
    st.subheader("📊 Commute Visual Analytics")

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("### 🚗 Mode Distribution")
        fig1, ax1 = plt.subplots()
        df["mode"].value_counts().plot(kind="pie", autopct="%1.1f%%", ax=ax1)
        ax1.set_ylabel("")
        st.pyplot(fig1)

    with col2:
        st.markdown("### 🌤️ Weather vs Commute Duration")
        fig2, ax2 = plt.subplots()
        sns.boxplot(x="weather", y="duration_min", data=df, ax=ax2, palette="coolwarm")
        st.pyplot(fig2)

    st.markdown("### 🚦 Traffic Impact on Travel Time")
    fig3, ax3 = plt.subplots()
    sns.barplot(x="traffic", y="duration_min", data=df, ax=ax3, ci=None)
    st.pyplot(fig3)

# ----------------------------
# 7️⃣ Model Comparison
# ----------------------------
elif mode_choice == "Model Comparison":
    st.subheader("🤖 Model Performance Comparison")

    comp_df = pd.DataFrame({
        "Model": ["Gradient Boosting", "Random Forest"],
        "MAE": [results["Gradient Boosting"]["MAE"], results["Random Forest"]["MAE"]],
        "R2": [results["Gradient Boosting"]["R2"], results["Random Forest"]["R2"]]
    })

    st.dataframe(comp_df.style.highlight_max(axis=0, color="lightgreen"))

    fig, ax = plt.subplots()
    comp_df.plot(x="Model", y=["MAE", "R2"], kind="bar", ax=ax)
    st.pyplot(fig)

# ----------------------------
# 8️⃣ Live API Integration
# ----------------------------
elif mode_choice == "Live API Integration":
    st.subheader("🌍 Real-Time Route & Weather Prediction")

    if not ORS_API_KEY or not OPENWEATHER_API_KEY:
        st.warning("⚠️ Please add ORS_API_KEY and OPENWEATHER_API_KEY to your `.streamlit/secrets.toml` file.")
    else:
        origin = st.text_input("Origin", "Connaught Place, Delhi")
        destination = st.text_input("Destination", "Noida Sector 62")

        if st.button("Get Real-Time Info"):
            try:
                # Geocode origin & destination
                geo_url = "https://api.openrouteservice.org/geocode/search"
                params_o = {"api_key": ORS_API_KEY, "text": origin}
                params_d = {"api_key": ORS_API_KEY, "text": destination}

                res_o = requests.get(geo_url, params=params_o).json()
                res_d = requests.get(geo_url, params=params_d).json()

                coords_o = res_o["features"][0]["geometry"]["coordinates"]
                coords_d = res_d["features"][0]["geometry"]["coordinates"]

                # Route info
                route_url = "https://api.openrouteservice.org/v2/directions/driving-car"
                route_params = {
                    "api_key": ORS_API_KEY,
                    "start": f"{coords_o[0]},{coords_o[1]}",
                    "end": f"{coords_d[0]},{coords_d[1]}"
                }
                route_data = requests.get(route_url, params=route_params).json()
                dist_km = route_data["features"][0]["properties"]["segments"][0]["distance"] / 1000
                dur_min = route_data["features"][0]["properties"]["segments"][0]["duration"] / 60

                # Weather info
                lon, lat = coords_d
                weather_url = f"https://api.openweathermap.org/data/2.5/weather?lat={lat}&lon={lon}&appid={OPENWEATHER_API_KEY}&units=metric"
                weather_data = requests.get(weather_url).json()
                temp = weather_data["main"]["temp"]
                cond = weather_data["weather"][0]["description"]

                st.success(f"🚗 Distance: {dist_km:.2f} km\n⏱️ Duration: {dur_min:.2f} min\n🌡️ Temp: {temp}°C\n🌦️ Weather: {cond}")

            except Exception as e:
                st.error(f"Error: {e}")
