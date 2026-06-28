"""
Baseline classification models for comparison.

Implements standard ML models that do NOT account for strategic behavior:
- Logistic Regression
- Linear SVM
- Random Forest
- XGBoost
"""

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.base import BaseEstimator, ClassifierMixin
from typing import Dict, Any


def _has_gpu() -> bool:
    """Check if CUDA GPU is available for XGBoost."""
    try:
        import torch
        return torch.cuda.is_available()
    except (ImportError, RuntimeError):
        return False


def create_baseline_models(random_state: int = 42) -> Dict[str, BaseEstimator]:
    """
    Create all baseline models with consistent hyperparameters.
    
    Args:
        random_state: Random seed for reproducibility
        
    Returns:
        Dictionary of baseline models
    """
    models = {
        "Logistic Regression": LogisticRegression(
            random_state=random_state,
            max_iter=1000,
            solver='lbfgs',
        ),
        "Linear SVM": LinearSVC(
            random_state=random_state,
            max_iter=5000,
            dual=False,
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=100,
            random_state=random_state,
            max_depth=10,
            n_jobs=-1,
        ),
        "XGBoost": XGBClassifier(
            n_estimators=100,
            max_depth=6,
            learning_rate=0.1,
            random_state=random_state,
            verbosity=0,
            eval_metric='logloss',
            tree_method='gpu_hist' if _has_gpu() else 'hist',
            device='cuda' if _has_gpu() else 'cpu',
        ),
    }
    
    return models


class UnthresholdedClassifier(BaseEstimator, ClassifierMixin):
    """
    Wrapper for classifiers that don't naturally support thresholds.
    Converts to binary classification using a threshold on probability/score.
    """
    
    def __init__(self, base_classifier: BaseEstimator, threshold: float = 0.5):
        """
        Initialize wrapper.
        
        Args:
            base_classifier: Underlying classifier
            threshold: Classification threshold
        """
        self.base_classifier = base_classifier
        self.threshold = threshold
    
    def fit(self, X, y):
        """Fit the base classifier."""
        self.base_classifier.fit(X, y)
        return self
    
    def predict_proba(self, X):
        """Get probability predictions."""
        if hasattr(self.base_classifier, 'predict_proba'):
            return self.base_classifier.predict_proba(X)
        elif hasattr(self.base_classifier, 'decision_function'):
            scores = self.base_classifier.decision_function(X)
            # Normalize to [0, 1]
            scores_norm = (scores - scores.min()) / (scores.max() - scores.min() + 1e-10)
            proba = np.column_stack([1 - scores_norm, scores_norm])
            return proba
        else:
            raise ValueError("Classifier must have predict_proba or decision_function")
    
    def predict(self, X):
        """Predict class labels."""
        proba = self.predict_proba(X)
        return (proba[:, 1] >= self.threshold).astype(int)
    
    def decision_function(self, X):
        """Get decision scores."""
        if hasattr(self.base_classifier, 'decision_function'):
            return self.base_classifier.decision_function(X)
        else:
            return self.predict_proba(X)[:, 1]


def get_model_hyperparameters(model_name: str) -> Dict[str, Any]:
    """
    Get hyperparameters for a model by name.
    
    Args:
        model_name: Name of the model
        
    Returns:
        Dictionary of hyperparameters
    """
    params = {
        "Logistic Regression": {
            "C": 1.0,
            "max_iter": 1000,
            "solver": "lbfgs",
        },
        "Linear SVM": {
            "C": 1.0,
            "kernel": "linear",
        },
        "Random Forest": {
            "n_estimators": 100,
            "max_depth": 10,
        },
        "XGBoost": {
            "n_estimators": 100,
            "max_depth": 6,
            "learning_rate": 0.1,
        },
    }
    
    return params.get(model_name, {})
