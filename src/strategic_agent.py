"""
Strategic agent that modifies features to achieve positive classification.

Implements contestant best-response behavior: when rejected, the agent
iteratively modifies features with minimal cost until acceptance or budget exhaustion.
"""

import numpy as np
from typing import Tuple, Dict, Callable, Optional, List
from dataclasses import dataclass
from .cost_functions import CostFunction, LinearCostFunction


@dataclass
class ModificationResult:
    """Result of attempting to modify features for strategic advantage."""
    original_features: np.ndarray      # Original feature vector
    modified_features: np.ndarray      # Modified feature vector after strategy
    total_cost: float                  # Total cost incurred
    successful: bool                   # Whether modification led to acceptance
    num_iterations: int                # Number of modification iterations
    feature_changes: Dict[int, float]  # Per-feature changes made


class StrategicAgent:
    """
    Implements best-response strategic behavior for contestants.
    
    When a classifier predicts rejection, the agent attempts to minimally
    modify features to achieve acceptance, constrained by a budget and
    feature manipulability.
    """
    
    def __init__(
        self,
        cost_function: CostFunction,
        budget: float = np.inf,
        manipulable_features: Optional[np.ndarray] = None,
        step_size: float = 0.1,
        max_iterations: int = 1000,
        tolerance: float = 1e-6,
    ):
        """
        Initialize the strategic agent.
        
        Args:
            cost_function: Function to compute modification costs
            budget: Maximum cost budget for modifications (default: unlimited)
            manipulable_features: Indices of features that can be modified.
                                 If None, all features are manipulable.
            step_size: Step size for greedy modification
            max_iterations: Maximum number of modification steps
            tolerance: Convergence tolerance
        """
        self.cost_function = cost_function
        self.budget = budget
        self.step_size = step_size
        self.max_iterations = max_iterations
        self.tolerance = tolerance
        
        if manipulable_features is None:
            # If not specified, assume all features are manipulable
            self.manipulable_features = None
        else:
            self.manipulable_features = np.array(manipulable_features)
    
    def can_modify_feature(self, feature_idx: int) -> bool:
        """Check if a feature can be modified."""
        if self.manipulable_features is None:
            return True
        return feature_idx in self.manipulable_features
    
    def modify_for_acceptance(
        self,
        x: np.ndarray,
        classifier_fn: Callable[[np.ndarray], np.ndarray],
        debug: bool = False,
        threshold: float = 0.5,
    ) -> ModificationResult:
        """
        Attempt to modify features to achieve positive classification.
        
        Uses a greedy approach: iteratively modify the feature that provides
        the best cost-benefit ratio for moving towards the decision boundary.
        
        Args:
            x: Original feature vector
            classifier_fn: Function that returns classifier predictions/scores
            debug: If True, print debugging information
            threshold: Decision threshold for acceptance
            
        Returns:
            ModificationResult with the outcome
        """
        x = x.copy().astype(np.float64)
        y = x.copy()
        total_cost = 0.0
        feature_changes = {}
        iteration = 0
        
        # Check if already accepted
        initial_pred = classifier_fn(x.reshape(1, -1))[0]
        if initial_pred > threshold:  # Already accepted
            return ModificationResult(
                original_features=x,
                modified_features=y,
                total_cost=0.0,
                successful=True,
                num_iterations=0,
                feature_changes={},
            )
        
        # Greedy modification loop
        for iteration in range(self.max_iterations):
            # Check if current point is accepted
            pred = classifier_fn(y.reshape(1, -1))[0]
            if pred > threshold:
                if debug:
                    print(f"Success at iteration {iteration}, cost={total_cost:.6f}")
                break
            
            best_feature = None
            best_step = None
            best_score = pred
            best_value = -np.inf
            best_cost = np.inf
            
            for feat_idx in range(len(y)):
                if not self.can_modify_feature(feat_idx):
                    continue
                
                for direction in [1.0, -1.0]:
                    y_trial = y.copy()
                    y_trial[feat_idx] += direction * self.step_size
                    
                    incremental_cost = max(0.0, self.cost_function(y, y_trial))
                    if total_cost + incremental_cost > self.budget:
                        continue
                    
                    score_trial = classifier_fn(y_trial.reshape(1, -1))[0]
                    score_gain = score_trial - pred
                    if score_gain <= 0:
                        continue
                    
                    if incremental_cost <= self.tolerance:
                        value = score_gain / (self.tolerance)
                    else:
                        value = score_gain / incremental_cost
                    
                    if value > best_value or (np.isclose(value, best_value) and incremental_cost < best_cost):
                        best_value = value
                        best_cost = incremental_cost
                        best_feature = feat_idx
                        best_step = direction * self.step_size
                        best_score = score_trial
            
            if best_feature is None:
                if debug:
                    print(f"No valid improvement at iteration {iteration}, cost={total_cost:.6f}")
                break
            
            y[best_feature] += best_step
            total_cost = max(0.0, self.cost_function(x, y))
            
            if best_feature not in feature_changes:
                feature_changes[best_feature] = 0.0
            feature_changes[best_feature] += best_step
            
            if debug and iteration % 100 == 0:
                print(f"Iteration {iteration}: modified feature {best_feature}, "
                      f"cost={total_cost:.6f}, score={best_score:.4f}")
        
        # Final prediction
        final_pred = classifier_fn(y.reshape(1, -1))[0]
        successful = final_pred > 0.5
        
        return ModificationResult(
            original_features=x,
            modified_features=y,
            total_cost=total_cost,
            successful=successful,
            num_iterations=iteration + 1,
            feature_changes=feature_changes,
        )
    
    def apply_modifications_to_batch(
        self,
        X: np.ndarray,
        classifier_fn: Callable[[np.ndarray], np.ndarray],
        only_rejected: bool = True,
    ) -> Tuple[np.ndarray, List[ModificationResult]]:
        """
        Apply strategic modifications to a batch of samples.
        
        Args:
            X: Batch of feature vectors (shape: n_samples, n_features)
            classifier_fn: Classifier function
            only_rejected: If True, only modify samples predicted as rejected
            
        Returns:
            Tuple of (modified_X, modification_results)
        """
        n_samples = X.shape[0]
        X_modified = X.copy()
        results = []
        
        # Get initial predictions
        preds = classifier_fn(X)
        
        for i in range(n_samples):
            # Skip if only_rejected and sample is already accepted
            if only_rejected and preds[i] > 0.5:
                results.append(ModificationResult(
                    original_features=X[i],
                    modified_features=X[i],
                    total_cost=0.0,
                    successful=True,
                    num_iterations=0,
                    feature_changes={},
                ))
                continue
            
            # Attempt modification
            result = self.modify_for_acceptance(
                X[i],
                classifier_fn,
                debug=False,
            )
            
            X_modified[i] = result.modified_features
            results.append(result)
        
        return X_modified, results
