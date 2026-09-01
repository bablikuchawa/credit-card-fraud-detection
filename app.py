import streamlit as st
import numpy as np
import joblib

# Load model and scaler
model = joblib.load("fraud_detection_model.pkl")
scaler = joblib.load("fraud_detection_scaler.pkl")

st.set_page_config(
    page_title="Credit Card Fraud Detection",
    page_icon="💳",
    layout="centered"
)

st.title("💳 Credit Card Fraud Detection System")
st.write("AI-powered system to predict whether a transaction is legitimate or fraudulent.")

st.divider()

st.subheader("Transaction Details")

time = st.number_input(
    "Transaction Time",
    min_value=0.0,
    value=0.0
)

amount = st.number_input(
    "Transaction Amount",
    min_value=0.0,
    value=100.0
)

st.info("Enter the V1–V28 transaction features below. Default values are 0.")

features = []

for i in range(1, 29):
    value = st.number_input(
        f"V{i}",
        value=0.0,
        format="%.6f"
    )
    features.append(value)

if st.button("🔍 Predict Transaction", use_container_width=True):

    input_data = np.array(
        [time] + features + [amount]
    ).reshape(1, -1)

    input_scaled = scaler.transform(input_data)

    prediction = model.predict(input_scaled)[0]

    probability = model.predict_proba(input_scaled)[0][1]

    st.divider()

    if prediction == 1:
        st.error("🚨 FRAUDULENT TRANSACTION")
        st.write(f"Fraud Probability: **{probability:.2%}**")
    else:
        st.success("✅ LEGITIMATE TRANSACTION")
        st.write(f"Fraud Probability: **{probability:.2%}**")

st.divider()

st.caption("AI-Based Credit Card Fraud Detection | Machine Learning Project")