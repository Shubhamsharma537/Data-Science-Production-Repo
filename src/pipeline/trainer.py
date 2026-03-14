import mlflow
import optuna
import xgboost as xgb
import logging
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from typing import Dict, Any

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class ModelTrainer:
    """
    Model Training with Optuna hyperparameter tuning and MLflow logging.
    """
    def __init__(self, experiment_name: str = "customer_churn"):
        self.experiment_name = experiment_name
        mlflow.set_experiment(self.experiment_name)

    def train_with_tuning(self, X_train, y_train, X_val, y_val, n_trials: int = 10):
        def objective(trial):
            params = {
                'n_estimators': trial.suggest_int('n_estimators', 100, 1000),
                'max_depth': trial.suggest_int('max_depth', 3, 10),
                'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.3),
                'subsample': trial.suggest_float('subsample', 0.5, 1.0),
                'colsample_bytree': trial.suggest_float('colsample_bytree', 0.5, 1.0),
                'use_label_encoder': False,
                'eval_metric': 'logloss'
            }

            model = xgb.XGBClassifier(**params)
            model.fit(X_train, y_train)
            
            preds = model.predict(X_val)
            f1 = f1_score(y_val, preds)
            return f1

        study = optuna.create_study(direction='maximize')
        study.optimize(objective, n_trials=n_trials)
        
        logger.info(f"Best parameters: {study.best_params}")
        self._log_final_model(study.best_params, X_train, y_train, X_val, y_val)

    def _log_final_model(self, best_params: Dict[str, Any], X_train, y_train, X_val, y_val):
        with mlflow.start_run():
            model = xgb.XGBClassifier(**best_params)
            model.fit(X_train, y_train)
            
            preds = model.predict(X_val)
            metrics = {
                "accuracy": accuracy_score(y_val, preds),
                "f1_score": f1_score(y_val, preds),
                "precision": precision_score(y_val, preds),
                "recall": recall_score(y_val, preds)
            }
            
            mlflow.log_params(best_params)
            mlflow.log_metrics(metrics)
            mlflow.sklearn.log_model(model, "model")
            
            logger.info(f"Final model metrics: {metrics}")
