# Churn Predictor - Streamlit deployment

Files (all in the repo root, same folder as app.py):
- app.py
- requirements.txt   (pins scikit-learn==1.6.1 - REQUIRED, model was saved with 1.6.1)
- churn_rf_model.pkl
- feature_columns.json
- scaler.pkl         (not used by the app)

Run locally:  pip install -r requirements.txt  &&  streamlit run app.py
Streamlit Community Cloud: push these files to GitHub, set main file = app.py.
