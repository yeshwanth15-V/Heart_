import streamlit as st
import pandas as pd
import pickle
import os

# ==========================================
# Page Configuration
# ==========================================
st.set_page_config(
    page_title="Heart Disease Predictor",
    page_icon="❤️",
    layout="wide"
)

# ==========================================
# Load Model
# ==========================================
try:
    with open("heart_model.pkl", "rb") as f:
        model = pickle.load(f)
except FileNotFoundError:
    st.error("❌ heart_model.pkl not found. Please place it in the same folder as app.py")
    st.stop()

# ==========================================
# Load Scaler (Optional)
# ==========================================
scaler = None
if os.path.exists("scaler.pkl"):
    with open("scaler.pkl", "rb") as f:
        scaler = pickle.load(f)

# ==========================================
# Title
# ==========================================
st.title("❤️ Heart Disease Prediction")
st.markdown("### Enter the patient's medical details")

st.divider()

col1, col2 = st.columns(2)

# ==========================================
# Left Side Inputs
# ==========================================
with col1:

    age = st.number_input(
        "Age",
        min_value=1,
        max_value=120,
        value=45
    )

    sex = st.selectbox(
        "Gender",
        [0, 1],
        format_func=lambda x: "Female" if x == 0 else "Male"
    )

    cp = st.selectbox(
        "Chest Pain Type",
        [0, 1, 2, 3],
        format_func=lambda x: [
            "Typical Angina",
            "Atypical Angina",
            "Non-anginal Pain",
            "Asymptomatic"
        ][x]
    )

    trestbps = st.number_input(
        "Resting Blood Pressure",
        value=120
    )

    chol = st.number_input(
        "Cholesterol",
        value=200
    )

    fbs = st.selectbox(
        "Fasting Blood Sugar > 120 mg/dL",
        [0, 1],
        format_func=lambda x: "No" if x == 0 else "Yes"
    )

    restecg = st.selectbox(
        "Rest ECG",
        [0, 1, 2]
    )

# ==========================================
# Right Side Inputs
# ==========================================
with col2:

    thalach = st.number_input(
        "Maximum Heart Rate",
        value=150
    )

    exang = st.selectbox(
        "Exercise Induced Angina",
        [0, 1],
        format_func=lambda x: "No" if x == 0 else "Yes"
    )

    oldpeak = st.number_input(
        "Old Peak",
        value=1.0,
        step=0.1
    )

    slope = st.selectbox(
        "Slope",
        [0, 1, 2]
    )

    ca = st.selectbox(
        "Number of Major Vessels",
        [0, 1, 2, 3, 4]
    )

    thal = st.selectbox(
        "Thal",
        [0, 1, 2, 3]
    )

st.divider()

# ==========================================
# Predict Button
# ==========================================
if st.button("❤️ Predict Heart Disease", use_container_width=True):

    input_df = pd.DataFrame([[
        age,
        sex,
        cp,
        trestbps,
        chol,
        fbs,
        restecg,
        thalach,
        exang,
        oldpeak,
        slope,
        ca,
        thal
    ]], columns=[
        "age",
        "sex",
        "cp",
        "trestbps",
        "chol",
        "fbs",
        "restecg",
        "thalach",
        "exang",
        "oldpeak",
        "slope",
        "ca",
        "thal"
    ])

    # Apply scaler only if available
    if scaler is not None:
        input_df = scaler.transform(input_df)

    prediction = model.predict(input_df)[0]

    st.divider()

    if prediction == 1:
        st.error("❤️ High Risk of Heart Disease")
    else:
        st.success("💚 No Heart Disease Detected")

    # Show confidence if supported
    if hasattr(model, "predict_proba"):
        probability = model.predict_proba(input_df)

        confidence = probability[0][prediction] * 100

        st.progress(float(confidence / 100))

        st.info(f"Prediction Confidence: {confidence:.2f}%")