"""
Streamlit web app for Customer Churn Prediction.

Run with:
    streamlit run src/app.py
"""

from __future__ import annotations

from pathlib import Path

import joblib
import pandas as pd
import streamlit as st


PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = PROJECT_ROOT / "model" / "churn_model.joblib"


def load_model_bundle() -> dict:
    """Load the saved model bundle from disk."""
    return joblib.load(MODEL_PATH)


def build_customer_input() -> pd.DataFrame:
    """Collect customer details from Streamlit widgets and return one row."""
    st.sidebar.header("Customer Details")

    gender = st.sidebar.selectbox("Gender", ["Female", "Male"])
    senior_citizen = st.sidebar.selectbox("Senior Citizen", [0, 1], format_func=lambda x: "Yes" if x == 1 else "No")
    partner = st.sidebar.selectbox("Partner", ["Yes", "No"])
    dependents = st.sidebar.selectbox("Dependents", ["Yes", "No"])
    tenure = st.sidebar.slider("Tenure (months)", min_value=0, max_value=72, value=12)
    phone_service = st.sidebar.selectbox("Phone Service", ["Yes", "No"])
    multiple_lines = st.sidebar.selectbox("Multiple Lines", ["No", "Yes", "No phone service"])
    internet_service = st.sidebar.selectbox("Internet Service", ["DSL", "Fiber optic", "No"])
    online_security = st.sidebar.selectbox("Online Security", ["No", "Yes", "No internet service"])
    online_backup = st.sidebar.selectbox("Online Backup", ["No", "Yes", "No internet service"])
    device_protection = st.sidebar.selectbox("Device Protection", ["No", "Yes", "No internet service"])
    tech_support = st.sidebar.selectbox("Tech Support", ["No", "Yes", "No internet service"])
    streaming_tv = st.sidebar.selectbox("Streaming TV", ["No", "Yes", "No internet service"])
    streaming_movies = st.sidebar.selectbox("Streaming Movies", ["No", "Yes", "No internet service"])
    contract = st.sidebar.selectbox("Contract", ["Month-to-month", "One year", "Two year"])
    paperless_billing = st.sidebar.selectbox("Paperless Billing", ["Yes", "No"])
    payment_method = st.sidebar.selectbox(
        "Payment Method",
        [
            "Electronic check",
            "Mailed check",
            "Bank transfer (automatic)",
            "Credit card (automatic)",
        ],
    )
    monthly_charges = st.sidebar.number_input("Monthly Charges", min_value=0.0, max_value=200.0, value=70.0, step=1.0)
    total_charges = st.sidebar.number_input("Total Charges", min_value=0.0, max_value=10000.0, value=840.0, step=10.0)

    customer = {
        "gender": gender,
        "SeniorCitizen": senior_citizen,
        "Partner": partner,
        "Dependents": dependents,
        "tenure": tenure,
        "PhoneService": phone_service,
        "MultipleLines": multiple_lines,
        "InternetService": internet_service,
        "OnlineSecurity": online_security,
        "OnlineBackup": online_backup,
        "DeviceProtection": device_protection,
        "TechSupport": tech_support,
        "StreamingTV": streaming_tv,
        "StreamingMovies": streaming_movies,
        "Contract": contract,
        "PaperlessBilling": paperless_billing,
        "PaymentMethod": payment_method,
        "MonthlyCharges": monthly_charges,
        "TotalCharges": total_charges,
    }

    return pd.DataFrame([customer])


def main() -> None:
    st.set_page_config(page_title="Customer Churn Prediction", layout="centered")

    st.title("Customer Churn Prediction")
    st.write("Enter customer details in the sidebar to predict whether the customer is likely to churn.")

    if not MODEL_PATH.exists():
        st.error("Trained model not found. Please run `python src/train_model.py` first.")
        st.stop()

    model_bundle = load_model_bundle()
    pipeline = model_bundle["pipeline"]
    model_name = model_bundle["model_name"]
    input_columns = model_bundle["input_columns"]

    customer_df = build_customer_input()
    customer_df = customer_df[input_columns]

    st.subheader("Customer Input")
    st.dataframe(customer_df, use_container_width=True)

    if st.button("Predict Churn", type="primary"):
        prediction = pipeline.predict(customer_df)[0]
        churn_probability = pipeline.predict_proba(customer_df)[0][1]

        st.subheader("Prediction Result")
        if prediction == 1:
            st.error("Likely to Churn")
        else:
            st.success("Not Likely to Churn")

        st.metric("Churn Probability", f"{churn_probability * 100:.2f}%")
        st.caption(f"Prediction generated using the best saved model: {model_name}.")


if __name__ == "__main__":
    main()