"""
Strategic classifier implementing Algorithm 1 from the paper.

The strategic classifier learns to anticipate adversarial feature modifications
and selects a classification threshold that is robust to strategic gaming.
"""

import numpy as np
from typing import Callable, Tuple, Dict, Optional, List
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.utils.validation import check_X_y, check_array, check_is_fitted
from scipy.stats import norm

from .cost_functions import CostFunction, LinearCostFunction
from .strategic_agent import StrategicAgent, ModificationResult


class StrategicThresholdClassifier(BaseEstimator, ClassifierMixin):
    """
    Strategic threshold classifier from the paper.
    
    Implements Algorithm 1:
    1. Train a base classifier (e.g., logistic regression)
    2. For each potential threshold, compute strategic error
    3. Select threshold minimizing strategic error
    
    The classifier anticipates that rejected samples will attempt
    strategic feature modification within a given cost budget.
    """
    
    def __init__(
        self,
        base_classifier: BaseEstimator,
        cost_function: Optional[CostFunction] = None,
        manipulable_features: Optional[np.ndarray] = None,
        budget: float = 1.0,
        n_thresholds: int = 100,
        agent_step_size: float = 0.1,
        agent_max_iterations: int = 1000,
        random_state: int = 42,
    ):
        """
        Initialize the strategic classifier.
        
        Args:
            base_classifier: Underlying classifier with predict_proba method
            cost_function: Cost model for feature modifications (default: uniform cost)
            manipulable_features: Indices of features that can be modified
            budget: Cost budget for strategic modifications
            n_thresholds: Number of thresholds to evaluate
            agent_step_size: Step size for strategic agent
            agent_max_iterations: Max iterations for agent optimization
            random_state: Random seed
        """
        self.base_classifier = base_classifier
        self.cost_function = cost_function
        self.manipulable_features = manipulable_features
        self.budget = budget
        self.n_thresholds = n_thresholds
        self.agent_step_size = agent_step_size
        self.agent_max_iterations = agent_max_iterations
        self.random_state = random_state
        
        self.threshold_ = 0.5
        self.is_fitted_ = False
    
    def fit(self, X: np.ndarray, y: np.ndarray) -> "StrategicThresholdClassifier":
        """
        Fit the strategic classifier.
        
        Algorithm:
        1. Train base classifier
        2. Compute scores on training data
        3. For each threshold candidate:
            a. Classify samples (using threshold)
            b. For rejected samples, simulate strategic modifications
            c. Compute misclassification rate
        4. Select threshold with lowest strategic error
        
        Args:
            X: Training features (shape: n_samples, n_features)
            y: Training labels (shape: n_samples,)
            
        Returns:
            self
        """
        X, y = check_X_y(X, y, accept_sparse=False)
        self.n_features_in_ = X.shape[1]
        
        # Initialize cost function if not provided
        if self.cost_function is None:
            alpha = np.ones(self.n_features_in_)
            self.cost_function = LinearCostFunction(alpha)
        
        # Train base classifier
        self.base_classifier.fit(X, y)
        
        # Get scores
        if hasattr(self.base_classifier, 'predict_proba'):
            scores = self.base_classifier.predict_proba(X)[:, 1]
        else:
            scores = self.base_classifier.decision_function(X)
            # Normalize to [0, 1]
            scores = (scores - scores.min()) / (scores.max() - scores.min() + 1e-10)
        
        # Evaluate different thresholds
        threshold_candidates = np.linspace(0, 1, self.n_thresholds + 2)[1:-1]
        strategic_errors = []
        
        for threshold in threshold_candidates:
            # Classify using this threshold
            base_preds = (scores >= threshold).astype(int)
            
            # Count errors on negative predictions (those that would be rejected)
            rejected_mask = base_preds == 0
            
            if not np.any(rejected_mask):
                # No rejections with this threshold
                error = np.sum(y[~rejected_mask] == 1) / len(y)
            else:
                # Create prediction function that returns raw score values
                def classify_with_threshold(x: np.ndarray) -> np.ndarray:
                    if len(x.shape) == 1:
                        x = x.reshape(1, -1)
                    if hasattr(self.base_classifier, 'predict_proba'):
                        scores_local = self.base_classifier.predict_proba(x)[:, 1]
                    else:
                        scores_local = self.base_classifier.decision_function(x)
                        scores_local = (scores_local - scores_local.min()) / (scores_local.max() - scores_local.min() + 1e-10)
                    return scores_local
                
                # For rejected samples, simulate strategic modification
                rejected_indices = np.where(rejected_mask)[0]
                positive_rejected_indices = rejected_indices[y[rejected_mask] == 1]
                false_negatives = len(positive_rejected_indices)
                
                # Sample positive rejected examples if too many
                if len(positive_rejected_indices) > 200:
                    rng = np.random.default_rng(self.random_state)
                    positive_rejected_indices = rng.choice(
                        positive_rejected_indices, size=200, replace=False
                    )
                
                # Create strategic agent
                agent = StrategicAgent(
                    cost_function=self.cost_function,
                    budget=self.budget,
                    manipulable_features=self.manipulable_features,
                    step_size=self.agent_step_size,
                    max_iterations=self.agent_max_iterations,
                )
                
                # For sampled rejected positive samples, count how many can force acceptance
                successfully_modified = 0
                for idx in positive_rejected_indices:
                    # Try to modify using the candidate threshold
                    result = agent.modify_for_acceptance(
                        X[idx],
                        classify_with_threshold,
                        threshold=threshold,
                    )
                    if result.successful:
                        successfully_modified += 1
                
                # Scale the estimated successes to the full set of false negatives
                if len(positive_rejected_indices) > 0 and false_negatives > len(positive_rejected_indices):
                    estimated_successes = successfully_modified * (
                        false_negatives / len(positive_rejected_indices)
                    )
                else:
                    estimated_successes = successfully_modified
                
                # Strategic error: false negatives that can't be avoided
                strategic_fn = false_negatives - min(false_negatives, int(round(estimated_successes)))
                
                # Also count false positives
                true_negatives_mask = y == 0
                false_positives = np.sum((base_preds[true_negatives_mask] == 1))
                
                error = (strategic_fn + false_positives) / len(y)
            
            strategic_errors.append(error)
        
        # Select threshold with minimum error
        best_idx = np.argmin(strategic_errors)
        self.threshold_ = threshold_candidates[best_idx]
        self.threshold_candidates_ = threshold_candidates
        self.strategic_errors_ = strategic_errors
        
        self.is_fitted_ = True
        return self
    
    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """
        Predict class probabilities.
        
        Args:
            X: Feature matrix
            
        Returns:
            Probability matrix (n_samples, 2)
        """
        check_is_fitted(self, 'is_fitted_')
        X = check_array(X, accept_sparse=False)
        
        return self.base_classifier.predict_proba(X)
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        Predict class labels using the learned threshold.
        
        Args:
            X: Feature matrix
            
        Returns:
            Predicted labels (0 or 1)
        """
        check_is_fitted(self, 'is_fitted_')
        X = check_array(X, accept_sparse=False)
        
        proba = self.predict_proba(X)
        scores = proba[:, 1]
        
        return (scores >= self.threshold_).astype(int)
    
    def decision_function(self, X: np.ndarray) -> np.ndarray:
        """
        Compute decision scores.
        
        Args:
            X: Feature matrix
            
        Returns:
            Decision scores
        """
        check_is_fitted(self, 'is_fitted_')
        X = check_array(X, accept_sparse=False)
        
        if hasattr(self.base_classifier, 'decision_function'):
            return self.base_classifier.decision_function(X)
        else:
            return self.base_classifier.predict_proba(X)[:, 1]
