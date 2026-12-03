


import streamlit as st
import subprocess
import sys
import importlib.util

st.title("Telco Churn - Installation Test")

result = subprocess.run(
    [
        sys.executable, "-m", "pip",
        "install", "joblib", "scikit-learn"
    ],
    capture_output=True,
    text=True
)

st.write("Installation return code:", result.returncode)
st.code(result.stdout)

if result.stderr:
    st.code(result.stderr)

st.write(
    "Joblib installed:",
    importlib.util.find_spec("joblib") is not None
)

st.write(
    "Sklearn installed:",
    importlib.util.find_spec("sklearn") is not None
)
