import streamlit as st
import pandas as pd
import numpy as np
import pickle

# ===============================
# STREAMLIT PAGE CONFIG
# ===============================
st.set_page_config(
    page_title="Delivery Time Prediction",
    page_icon="🚚",
    layout="centered"
)

# ===============================
# LOAD MODEL & PREPROCESSING
# ===============================
@st.cache_resource
def load_artifacts():
    with open("linear_regression_model.pkl", "rb") as f:
        model = pickle.load(f)

    with open("scaler.pkl", "rb") as f:
        scaler = pickle.load(f)

    with open("onehot_encoder.pkl", "rb") as f:
        encoder = pickle.load(f)

    return model, scaler, encoder


model, scaler, encoder = load_artifacts()

# ===============================
# APP TITLE
# ===============================
st.title("🚚 Delivery Time Prediction App")
st.write(
    "Aplikasi ini memprediksi **waktu pengiriman (menit)** "
    "berdasarkan kondisi operasional."
)

# ===============================
# USER INPUT
# ===============================
st.header("📥 Input Data")

distance_km = st.number_input(
    "Distance (km)",
    min_value=0.1,
    max_value=100.0,
    value=5.0
)

preparation_time_min = st.number_input(
    "Preparation Time (minutes)",
    min_value=1,
    max_value=120,
    value=20
)

courier_experience = st.number_input(
    "Courier Experience (years)",
    min_value=0,
    max_value=30,
    value=2
)

traffic_level = st.selectbox(
    "Traffic Level",
    ["Low", "Medium", "High"]
)

weather = st.selectbox(
    "Weather Condition",
    ["Clear", "Rainy", "Foggy", "Snowy"]
)

time_of_day = st.selectbox(
    "Time of Day",
    ["Morning", "Afternoon", "Evening", "Night"]
)

vehicle_type = st.selectbox(
    "Vehicle Type",
    ["Bike", "Car", "Truck"]
)

# ===============================
# CREATE INPUT DATAFRAME
# ===============================
input_df = pd.DataFrame({
    "Distance_km": [distance_km],
    "Weather": [weather],
    "Traffic_Level": [traffic_level],
    "Time_of_Day": [time_of_day],
    "Vehicle_Type": [vehicle_type],
    "Preparation_Time_min": [preparation_time_min],
    "Courier_Experience_yrs": [courier_experience]
})

# ===============================
# PREPROCESSING FUNCTION
# ===============================
def preprocess_input(df):
    num_cols = [
        "Distance_km",
        "Preparation_Time_min",
        "Courier_Experience_yrs"
    ]

    cat_cols = [
        "Weather",
        "Traffic_Level",
        "Time_of_Day",
        "Vehicle_Type"
    ]

    # Scaling numerical features
    num_scaled = scaler.transform(df[num_cols])
    num_scaled_df = pd.DataFrame(
        num_scaled,
        columns=num_cols
    )

    # Encoding categorical features
    cat_encoded = encoder.transform(df[cat_cols])
    cat_encoded_df = pd.DataFrame(
        cat_encoded,
        columns=encoder.get_feature_names_out(cat_cols)
    )

    # Combine all features
    final_df = pd.concat(
        [num_scaled_df, cat_encoded_df],
        axis=1
    )

    return final_df

# ===============================
# PREDICTION
# ===============================
st.markdown("---")

if st.button("🔍 Predict Delivery Time"):
    processed_input = preprocess_input(input_df)

    # Use numpy array to avoid feature name mismatch
    prediction = model.predict(processed_input.values)

    st.success(
        f"⏱️ **Estimated Delivery Time: {prediction[0]:.2f} minutes**"
    )

# ===============================
# FOOTER
# ===============================
st.markdown("---")
st.caption("📊 Machine Learning Model | Linear Regression")
