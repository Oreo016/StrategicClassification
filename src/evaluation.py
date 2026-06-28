"""
Evaluation metrics for strategic classification experiments.

Computes both standard ML metrics and strategic-specific metrics.
"""

import numpy as np
from typing import Tuple, Dict, List
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
from .strategic_agent import ModificationResult


def compute_standard_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    """
    Compute standard classification metrics.
    
    Args:
        y_true: True labels
        y_pred: Predicted labels
        
    Returns:
        Dictionary of metrics
    """
    metrics = {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
    }
    
    return metrics


def compute_roc_auc(y_true: np.ndarray, y_scores: np.ndarray) -> float:
    """
    Compute ROC-AUC score.
    
    Args:
        y_true: True labels
        y_scores: Prediction scores (probabilities or decision scores)
        
    Returns:
        ROC-AUC score
    """
    try:
        return roc_auc_score(y_true, y_scores)
    except ValueError:
        # Happens if only one class present
        return np.nan


def compute_gaming_metrics(
    modification_results: List[ModificationResult],
    y_original: np.ndarray,
) -> Dict[str, float]:
    """
    Compute strategic gaming-specific metrics.
    
    Args:
        modification_results: List of ModificationResult from strategic agents
        y_original: Original labels (before gaming)
        
    Returns:
        Dictionary of strategic metrics
    """
    if not modification_results:
        return {}
    
    # Gaming success rate
    num_successful = sum(1 for r in modification_results if r.successful)
    gaming_success_rate = num_successful / len(modification_results)
    
    # Average modification cost
    avg_cost = np.mean([r.total_cost for r in modification_results])
    
    # Average number of feature changes
    avg_num_features_changed = np.mean([
        len([c for c in r.feature_changes.values() if abs(c) > 1e-6])
        for r in modification_results
    ])
    
    # Average magnitude of changes
    avg_change_magnitude = np.mean([
        np.mean([abs(c) for c in r.feature_changes.values()])
        for r in modification_results
        if len(r.feature_changes) > 0
    ])
    
    # For rejected samples (where gaming occurs)
    rejected_mask = np.array([r.total_cost > 0 for r in modification_results])
    gaming_on_rejected = num_successful / np.sum(rejected_mask) if np.sum(rejected_mask) > 0 else 1.0
    
    return {
        "gaming_success_rate": gaming_success_rate,
        "avg_modification_cost": avg_cost,
        "avg_num_features_changed": avg_num_features_changed,
        "avg_change_magnitude": avg_change_magnitude,
        "success_rate_on_rejected": gaming_on_rejected,
    }


def compute_comprehensive_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_scores: np.ndarray = None,
    modification_results: List[ModificationResult] = None,
) -> Dict[str, float]:
    """
    Compute comprehensive set of metrics.
    
    Args:
        y_true: True labels
        y_pred: Predicted labels
        y_scores: Prediction scores (optional)
        modification_results: Strategic modification results (optional)
        
    Returns:
        Comprehensive metrics dictionary
    """
    metrics = compute_standard_metrics(y_true, y_pred)
    
    if y_scores is not None:
        metrics["roc_auc"] = compute_roc_auc(y_true, y_scores)
    
    if modification_results is not None:
        gaming_metrics = compute_gaming_metrics(modification_results, y_true)
        metrics.update(gaming_metrics)
    
    return metrics


class EvaluationReport:
    """Structured evaluation report for experiments."""
    
    def __init__(self, model_name: str, dataset_name: str = "Adult"):
        """
        Initialize evaluation report.
        
        Args:
            model_name: Name of the model being evaluated
            dataset_name: Name of the dataset
        """
        self.model_name = model_name
        self.dataset_name = dataset_name
        
        self.before_gaming = {}
        self.after_gaming = {}
        self.gaming_metrics = {}
    
    def add_before_gaming(self, metrics: Dict[str, float]) -> None:
        """Add metrics before strategic gaming."""
        self.before_gaming = metrics.copy()
    
    def add_after_gaming(self, metrics: Dict[str, float]) -> None:
        """Add metrics after strategic gaming."""
        self.after_gaming = metrics.copy()
    
    def add_gaming_metrics(self, metrics: Dict[str, float]) -> None:
        """Add gaming-specific metrics."""
        self.gaming_metrics = metrics.copy()
    
    def robustness_degradation(self) -> Dict[str, float]:
        """
        Compute degradation in performance due to gaming.
        
        Returns:
            Dictionary of metric degradations
        """
        degradation = {}
        
        for key in self.before_gaming:
            if key in self.after_gaming:
                diff = self.before_gaming[key] - self.after_gaming[key]
                degradation[f"Δ_{key}"] = diff
        
        return degradation
    
    def to_dict(self) -> Dict:
        """Convert report to dictionary."""
        return {
            "model": self.model_name,
            "dataset": self.dataset_name,
            "before_gaming": self.before_gaming,
            "after_gaming": self.after_gaming,
            "gaming_metrics": self.gaming_metrics,
            "degradation": self.robustness_degradation(),
        }
    
    def __str__(self) -> str:
        """String representation of report."""
        lines = [
            f"Model: {self.model_name}",
            f"Dataset: {self.dataset_name}",
            "",
            "Before Gaming:",
            str(self.before_gaming),
            "",
            "After Gaming:",
            str(self.after_gaming),
            "",
            "Gaming Metrics:",
            str(self.gaming_metrics),
            "",
            "Robustness Degradation:",
            str(self.robustness_degradation()),
        ]
        return "\n".join(lines)
