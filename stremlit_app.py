
import streamlit as st
import pandas as pd
import joblib

st.set_page_config(
    page_title="Telco Customer Churn Prediction",
    layout="wide"
)

st.title("Telco Customer Churn Prediction")
st.write("Predict customer churn using Machine Learning")

# Load trained model
@st.cache_resource
def load_model():
    model = joblib.load("churn_model.pkl")
    return model

model = load_model()

st.success("Machine Learning model loaded successfully!")

