

import streamlit as st
import sys
import importlib.util

st.title("Telco Churn - Package Test")

st.write("Python version:", sys.version)

packages = ["streamlit", "pandas", "joblib", "sklearn", "numpy"]

for package in packages:
    installed = importlib.util.find_spec(package) is not None
    st.write(f"{package}: {installed}")
