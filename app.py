import streamlit as st
import pandas as pd
import joblib

# Load trained model and scaler
model = joblib.load("fraud_detection_model.pkl")
scaler = joblib.load("fraud_detection_scaler.pkl")

# Feature names used during training
features = [
    "Time", "V1", "V2", "V3", "V4", "V5", "V6", "V7", "V8",
    "V9", "V10", "V11", "V12", "V13", "V14", "V15", "V16",
    "V17", "V18", "V19", "V20", "V21", "V22", "V23", "V24",
    "V25", "V26", "V27", "V28", "Amount"
]

# Demo transactions
demo_transactions = {
    "Legitimate Transaction": [
        0.0,
        -1.359807134, -0.072781173, 2.536346738, 1.378155224,
        -0.33832077, 0.462387778, 0.239598554, 0.098697901,
        0.36378697, 0.090794172, -0.551599533, -0.617800856,
        -0.991389847, -0.311169354, 1.468176972, -0.470400525,
        0.207971242, 0.02579058, 0.40399296, 0.251412098,
        -0.018306778, 0.277837576, -0.11047391, 0.066928075,
        0.128539358, -0.189114844, 0.133558377, -0.021053053,
        149.62
    ],

    "Fraudulent Transaction": [
        406.0,
        -2.312226542, 1.951992011, -1.609850732, 3.997905588,
        -0.522187865, -1.426545319, -2.537387306, 1.391657248,
        -2.770089277, -2.772272145, 3.202033207, -2.899907388,
        -0.595221881, -4.289253782, 0.38972412, -1.14074718,
        -2.830055675, -0.016822468, 0.416955705, 0.126910559,
        0.517232371, -0.035049369, -0.465211076, 0.320198199,
        0.044519167, 0.177839798, 0.261145003, -0.143275875,
        0.0
    ]
}

# Page settings
st.set_page_config(
    page_title="Credit Card Fraud Detection",
    page_icon="💳",
    layout="wide"
)

st.title("💳 Credit Card Fraud Detection")
st.write(
    "This machine learning application predicts whether a credit card "
    "transaction is legitimate or potentially fraudulent."
)

st.divider()

# Select demo transaction
st.subheader("🔎 Select a Transaction")

selected_transaction = st.selectbox(
    "Choose a transaction to test:",
    list(demo_transactions.keys())
)

# Get selected transaction
values = demo_transactions[selected_transaction]

transaction = pd.DataFrame(
    [values],
    columns=features
)

# Show transaction details
st.subheader("📋 Transaction Details")

st.dataframe(
    transaction.T.rename(columns={0: "Value"}),
    use_container_width=True
)

# Prediction
if st.button("🔍 Check Transaction", type="primary"):

    scaled_data = scaler.transform(transaction)

    prediction = model.predict(scaled_data)[0]

    st.divider()

    if prediction == 1:
        st.error("🚨 FRAUDULENT TRANSACTION")
        st.write(
            "The machine learning model predicts that this transaction "
            "may be fraudulent."
        )

    else:
        st.success("✅ LEGITIMATE TRANSACTION")
        st.write(
            "The machine learning model predicts that this transaction "
            "appears to be legitimate."
        )
