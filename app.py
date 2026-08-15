import streamlit as st
import pandas as pd
import numpy as np
import joblib
import json
import os
from sklearn.metrics import accuracy_score, roc_auc_score, precision_score, recall_score, f1_score, matthews_corrcoef, confusion_matrix, classification_report
import matplotlib.pyplot as plt
import seaborn as sns

st.set_page_config(page_title="ML Assignment 2", layout="wide")

st.title("Machine Learning Classification App")
st.markdown("### BITS Pilani M.Tech (AIML/DSE) - Assignment 2")

st.markdown("""
This app demonstrates the performance of 5 different classification models on the Breast Cancer Wisconsin (Diagnostic) Dataset.
Upload the `test_data.csv` to see how each model performs!
""")

# Load the saved metrics
metrics_path = os.path.join(os.path.dirname(__file__), 'model', 'metrics.json')
try:
    with open(metrics_path, 'r') as f:
        precomputed_metrics = json.load(f)
except FileNotFoundError:
    precomputed_metrics = {}

# Sidebar for Model Selection and Upload
st.sidebar.header("Configuration")
uploaded_file = st.sidebar.file_uploader("Upload test_data.csv", type=["csv"])

model_options = [
    'Logistic Regression',
    'Decision Tree',
    'kNN',
    'Naive Bayes',
    'Random Forest (Ensemble)'
]
selected_model_name = st.sidebar.selectbox("Select Model", model_options)

if uploaded_file is not None:
    # Load Test Data
    test_data = pd.read_csv(uploaded_file)
    
    st.markdown("### Test Data Preview")
    st.dataframe(test_data.head())
    
    # Split features and target
    if 'target' not in test_data.columns:
        st.error("Uploaded CSV must contain a 'target' column.")
    else:
        X_test = test_data.drop('target', axis=1)
        y_test = test_data['target']
        
        # Load scaler and scale data
        scaler_path = os.path.join(os.path.dirname(__file__), 'model', 'scaler.joblib')
        if os.path.exists(scaler_path):
            scaler = joblib.load(scaler_path)
            X_test_scaled = scaler.transform(X_test)
        else:
            st.warning("Scaler not found. Proceeding without scaling, which might affect some models.")
            X_test_scaled = X_test
            
        # Load Model
        model_filename = f"{selected_model_name.replace(' ', '_').replace('(', '').replace(')', '').lower()}.joblib"
        model_path = os.path.join(os.path.dirname(__file__), 'model', model_filename)
        
        if os.path.exists(model_path):
            model = joblib.load(model_path)
            
            # Predictions
            y_pred = model.predict(X_test_scaled)
            y_prob = model.predict_proba(X_test_scaled)[:, 1] if hasattr(model, 'predict_proba') else y_pred
            
            st.markdown(f"### Results for {selected_model_name}")
            
            # Metrics
            col1, col2, col3 = st.columns(3)
            col4, col5, col6 = st.columns(3)
            
            acc = accuracy_score(y_test, y_pred)
            auc = roc_auc_score(y_test, y_prob)
            prec = precision_score(y_test, y_pred)
            rec = recall_score(y_test, y_pred)
            f1 = f1_score(y_test, y_pred)
            mcc = matthews_corrcoef(y_test, y_pred)
            
            col1.metric("Accuracy", round(acc, 4))
            col2.metric("AUC", round(auc, 4))
            col3.metric("Precision", round(prec, 4))
            col4.metric("Recall", round(rec, 4))
            col5.metric("F1 Score", round(f1, 4))
            col6.metric("MCC", round(mcc, 4))
            
            st.markdown("---")
            
            col_a, col_b = st.columns(2)
            
            with col_a:
                st.markdown("#### Confusion Matrix")
                cm = confusion_matrix(y_test, y_pred)
                fig, ax = plt.subplots(figsize=(4, 3))
                sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax, cbar=False)
                ax.set_xlabel('Predicted labels')
                ax.set_ylabel('True labels')
                st.pyplot(fig)
                
            with col_b:
                st.markdown("#### Classification Report")
                report = classification_report(y_test, y_pred, output_dict=True)
                report_df = pd.DataFrame(report).transpose()
                st.dataframe(report_df.style.format(precision=2))
            
        else:
            st.error(f"Model file {model_filename} not found in model/ directory. Please train models first.")
else:
    st.info("Please upload `test_data.csv` to evaluate models.")
    if precomputed_metrics:
        st.markdown("### Pre-computed Metrics Overview")
        metrics_df = pd.DataFrame.from_dict(precomputed_metrics, orient='index')
        st.dataframe(metrics_df)
