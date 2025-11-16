import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score, precision_recall_curve
import joblib
from typing import Dict, Tuple

class LightGBMRiskScorer:
    def __init__(self, params: Dict = None):
        default_params = {
            'objective': 'binary',
            'metric': 'auc',
            'boosting_type': 'gbdt',
            'num_leaves': 31,
            'learning_rate': 0.05,
            'feature_fraction': 0.9,
            'bagging_fraction': 0.8,
            'bagging_freq': 5,
            'verbose': -1
        }
        
        self.params = params if params else default_params
        self.model = None
        self.feature_importance = None
    
    def train(self, X: pd.DataFrame, y: np.ndarray, categorical_features: List[str] = None):
        X_train, X_val, y_train, y_val = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
        
        train_data = lgb.Dataset(
            X_train, 
            label=y_train,
            categorical_feature=categorical_features
        )
        val_data = lgb.Dataset(
            X_val, 
            label=y_val,
            categorical_feature=categorical_features,
            reference=train_data
        )
        
        self.model = lgb.train(
            self.params,
            train_data,
            num_boost_round=1000,
            valid_sets=[train_data, val_data],
            valid_names=['train', 'valid'],
            callbacks=[
                lgb.early_stopping(stopping_rounds=50),
                lgb.log_evaluation(period=100)
            ]
        )
        
        self.feature_importance = pd.DataFrame({
            'feature': X.columns,
            'importance': self.model.feature_importance(importance_type='gain')
        }).sort_values('importance', ascending=False)
        
        y_pred = self.model.predict(X_val, num_iteration=self.model.best_iteration)
        auc_score = roc_auc_score(y_val, y_pred)
        
        return auc_score
    
    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        if self.model is None:
            raise ValueError("Model not trained yet")
        
        return self.model.predict(X, num_iteration=self.model.best_iteration)
    
    def predict(self, X: pd.DataFrame, threshold: float = 0.5) -> np.ndarray:
        probas = self.predict_proba(X)
        return (probas >= threshold).astype(int)
    
    def get_risk_score(self, X: pd.DataFrame) -> np.ndarray:
        probas = self.predict_proba(X)
        risk_scores = (probas * 100).astype(int)
        return np.clip(risk_scores, 0, 100)
    
    def get_feature_importance(self, top_n: int = 20) -> pd.DataFrame:
        if self.feature_importance is None:
            raise ValueError("Model not trained yet")
        
        return self.feature_importance.head(top_n)
    
    def save(self, path: str):
        self.model.save_model(path)
        
        joblib.dump({
            'params': self.params,
            'feature_importance': self.feature_importance
        }, path + '.meta')
    
    def load(self, path: str):
        self.model = lgb.Booster(model_file=path)
        
        meta = joblib.load(path + '.meta')
        self.params = meta['params']
        self.feature_importance = meta['feature_importance']

class EnsembleRiskScorer:
    def __init__(self, models: List):
        self.models = models
        self.weights = [1.0 / len(models)] * len(models)
    
    def set_weights(self, weights: List[float]):
        if len(weights) != len(self.models):
            raise ValueError("Weights length must match models length")
        
        total = sum(weights)
        self.weights = [w / total for w in weights]
    
    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        predictions = []
        
        for model in self.models:
            pred = model.predict_proba(X)
            predictions.append(pred)
        
        weighted_pred = sum(
            pred * weight 
            for pred, weight in zip(predictions, self.weights)
        )
        
        return weighted_pred
    
    def get_risk_score(self, X: pd.DataFrame) -> np.ndarray:
        probas = self.predict_proba(X)
        risk_scores = (probas * 100).astype(int)
        return np.clip(risk_scores, 0, 100)