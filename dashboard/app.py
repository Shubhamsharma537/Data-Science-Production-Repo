import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import mlflow
from src.pipeline.data_processor import DataProcessor

st.set_page_config(page_title="Customer Churn Dashboard", layout="wide")

st.title("📊 Customer Churn Analysis Dashboard")

@st.cache_data
def load_mock_data():
    df = pd.DataFrame({
        'Tenure': np.random.randint(1, 72, 100),
        'MonthlyCharges': np.random.uniform(20, 120, 100),
        'TotalCharges': np.random.uniform(100, 8000, 100),
        'Churn': np.random.choice([0, 1], 100)
    })
    return df

data = load_mock_data()

# Sidebar
st.sidebar.header("Settings")
experiment_name = st.sidebar.text_input("MLflow Experiment", "customer_churn")

# Main Content
col1, col2 = st.columns(2)

with col1:
    st.subheader("Data Overview")
    st.write(data.head())
    
with col2:
    st.subheader("Churn Distribution")
    fig, ax = plt.subplots()
    sns.countplot(data=data, x='Churn', ax=ax)
    st.pyplot(fig)

st.divider()

st.subheader("Model Performance (MLflow)")
try:
    runs = mlflow.search_runs(experiment_names=[experiment_name])
    if not runs.empty:
        st.write(runs[['run_id', 'params.n_estimators', 'metrics.accuracy', 'metrics.f1_score']])
    else:
        st.info("No MLflow runs found for this experiment.")
except Exception as e:
    st.error(f"Error fetching MLflow runs: {e}")
