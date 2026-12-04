



  """Telco Customer Churn Predictor - Streamlit app.

Files expected in the SAME folder as this script:
    churn_rf_model.pkl, feature_columns.json
(scaler.pkl is NOT needed: the Random Forest was trained on unscaled data.)
"""
import json
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "churn_rf_model.pkl"
COLUMNS_PATH = BASE_DIR / "feature_columns.json"

st.set_page_config(page_title="Customer Churn Predictor", page_icon="📉", layout="wide")


@st.cache_resource
def load_artifacts():
    model = joblib.load(MODEL_PATH)
    with open(COLUMNS_PATH, encoding="utf-8") as f:
        columns = json.load(f)
    return model, columns


def build_features(raw: dict, columns: list) -> pd.DataFrame:
    """Turn the form inputs into the exact 30-column layout used in training."""
    row = dict.fromkeys(columns, 0)

    # numeric / binary columns
    row["gender"] = 1 if raw["gender"] == "Male" else 0
    row["SeniorCitizen"] = int(raw["SeniorCitizen"] == "Yes")
    for col in ["Partner", "Dependents", "PhoneService", "PaperlessBilling"]:
        row[col] = int(raw[col] == "Yes")
    row["tenure"] = raw["tenure"]
    row["MonthlyCharges"] = raw["MonthlyCharges"]
    row["TotalCharges"] = raw["TotalCharges"]

    # one-hot columns (training used get_dummies(drop_first=True))
    for col in ["MultipleLines", "InternetService", "OnlineSecurity", "OnlineBackup",
                "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies",
                "Contract", "PaymentMethod"]:
        dummy = f"{col}_{raw[col]}"
        if dummy in row:  # the dropped baseline category has no column -> stays all 0
            row[dummy] = 1

    return pd.DataFrame([row], columns=columns)


# ---------------------------------------------------------------- UI
st.title("📉 Customer Churn Predictor")
st.caption("Random Forest model trained on the Telco Customer Churn dataset.")

try:
    model, FEATURE_COLUMNS = load_artifacts()
except FileNotFoundError as e:
    st.error(f"Missing file: {e.filename}. Keep the .pkl and .json files next to app.py.")
    st.stop()
except Exception as e:  # version mismatch etc.
    st.error(f"Could not load the model: {e}")
    st.info("Make sure requirements.txt pins scikit-learn==1.6.1 (the version the model was saved with).")
    st.stop()

with st.form("churn_form"):
    c1, c2, c3 = st.columns(3)

    with c1:
        st.subheader("Customer")
        gender = st.selectbox("Gender", ["Female", "Male"])
        SeniorCitizen = st.selectbox("Senior citizen", ["No", "Yes"])
        Partner = st.selectbox("Has partner", ["No", "Yes"])
        Dependents = st.selectbox("Has dependents", ["No", "Yes"])
        tenure = st.number_input("Tenure (months)", 0, 72, 12)

    with c2:
        st.subheader("Services")
        PhoneService = st.selectbox("Phone service", ["Yes", "No"])
        MultipleLines = st.selectbox("Multiple lines", ["No", "Yes", "No phone service"])
        InternetService = st.selectbox("Internet service", ["DSL", "Fiber optic", "No"])
        addon_opts = ["No", "Yes", "No internet service"]
        OnlineSecurity = st.selectbox("Online security", addon_opts)
        OnlineBackup = st.selectbox("Online backup", addon_opts)
        DeviceProtection = st.selectbox("Device protection", addon_opts)

    with c3:
        st.subheader("Billing")
        TechSupport = st.selectbox("Tech support", addon_opts)
        StreamingTV = st.selectbox("Streaming TV", addon_opts)
        StreamingMovies = st.selectbox("Streaming movies", addon_opts)
        Contract = st.selectbox("Contract", ["Month-to-month", "One year", "Two year"])
        PaperlessBilling = st.selectbox("Paperless billing", ["Yes", "No"])
        PaymentMethod = st.selectbox(
            "Payment method",
            ["Electronic check", "Mailed check",
             "Bank transfer (automatic)", "Credit card (automatic)"],
        )
        MonthlyCharges = st.number_input("Monthly charges", 0.0, 200.0, 65.0, step=0.5)
        TotalCharges = st.number_input(
            "Total charges", 0.0, 10000.0, float(round(65.0 * 12, 2)), step=10.0
        )

    submitted = st.form_submit_button("Predict churn", type="primary")

if submitted:
    # keep inputs consistent with how the training data was coded
    if PhoneService == "No":
        MultipleLines = "No phone service"
    if InternetService == "No":
        OnlineSecurity = OnlineBackup = DeviceProtection = "No internet service"
        TechSupport = StreamingTV = StreamingMovies = "No internet service"

    raw = dict(
        gender=gender, SeniorCitizen=SeniorCitizen, Partner=Partner, Dependents=Dependents,
        tenure=tenure, PhoneService=PhoneService, MultipleLines=MultipleLines,
        InternetService=InternetService, OnlineSecurity=OnlineSecurity,
        OnlineBackup=OnlineBackup, DeviceProtection=DeviceProtection,
        TechSupport=TechSupport, StreamingTV=StreamingTV, StreamingMovies=StreamingMovies,
        Contract=Contract, PaperlessBilling=PaperlessBilling, PaymentMethod=PaymentMethod,
        MonthlyCharges=MonthlyCharges, TotalCharges=TotalCharges,
    )
    X = build_features(raw, FEATURE_COLUMNS)
    prob = float(model.predict_proba(X)[0, 1])

    st.divider()
    m1, m2 = st.columns(2)
    m1.metric("Churn probability", f"{prob:.1%}")
    if prob >= 0.6:
        m2.error("🔴 High churn risk")
    elif prob >= 0.4:
        m2.warning("🟠 Medium churn risk")
    else:
        m2.success("🟢 Low churn risk")
    st.progress(min(max(prob, 0.0), 1.0))

    with st.expander("Model input (30 features)"):
        st.dataframe(X.T.rename(columns={0: "value"}))
