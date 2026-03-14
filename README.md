# Data-Science-Production-Repo

End-to-end Data Science production pipeline for Customer Churn Prediction.

## 📈 Business Problem: Customer Churn

Customer churn is a critical metric for subscription-based businesses. This repository provides a production-grade framework to predict churn, understand key drivers, and monitor model performance over time.

## 🛠️ Methodology: CRISP-DM

1. **Business Understanding**: Predict which customers are likely to leave within the next 30 days.
2. **Data Understanding**: Analysis of tenure, contract types, and financial metrics.
3. **Data Preparation**: Automated feature engineering and preprocessing pipeline.
4. **Modeling**: XGBoost with Optuna hyperparameter optimization.
5. **Evaluation**: F1-Score and Precision-Recall metrics tracked via MLflow.
6. **Deployment**: Streamlit dashboard for business stakeholders.

## 🏗️ Project Structure

- `src/pipeline/`: Preprocessing and training logic.
- `src/monitoring/`: Data drift detection using Evidently AI.
- `dashboard/`: Streamlit app for visualization.
- `notebooks/`: EDA and experimental modeling.

## 🚀 Key Features

- **Automated Hyperparameter Tuning**: Integrated Optuna for maximizing model performance.
- **Experiment Tracking**: MLflow integration for logging parameters, metrics, and model artifacts.
- **Drift Detection**: Automated monitoring of data and target drift to ensure model reliability.
- **Business Dashboard**: Real-time visualization of model predictions and feature importance.

## 🛠️ Setup Instructions

1. **Install Dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

2. **Run MLflow Server**:
   ```bash
   mlflow ui
   ```

3. **Run Dashboard**:
   ```bash
   streamlit run dashboard/app.py
   ```

## 🧪 Testing

```bash
pytest tests/
```
