"""
Cost functions for strategic feature modification.

Implements the separable cost function from the paper:
    c(x, y) = max(0, α^T(y - x))

where α is a cost vector specifying the cost per unit change for each feature.
"""

import numpy as np
from typing import Dict, List
from abc import ABC, abstractmethod


class CostFunction(ABC):
    """Abstract base class for cost functions."""
    
    @abstractmethod
    def __call__(self, x: np.ndarray, y: np.ndarray) -> float:
        """
        Compute the cost of moving from features x to features y.
        
        Args:
            x: Original features
            y: Modified features
            
        Returns:
            Cost value (scalar)
        """
        raise NotImplementedError("CostFunction subclasses must implement __call__")


class LinearCostFunction(CostFunction):
    """
    Separable linear cost function: c(x, y) = max(0, α^T(y - x))
    
    This implements the cost model from the paper where each feature has
    an associated cost coefficient α, and the total cost is the sum of
    weighted feature changes.
    """
    
    def __init__(self, alpha: np.ndarray):
        """
        Initialize the cost function with a cost vector.
        
        Args:
            alpha: Cost coefficient vector (shape: n_features,)
        """
        self.alpha = alpha.astype(np.float64)
    
    def __call__(self, x: np.ndarray, y: np.ndarray) -> float:
        """
        Compute separable linear cost: max(0, α^T(y - x))
        
        Args:
            x: Original features (shape: n_features,)
            y: Modified features (shape: n_features,)
            
        Returns:
            Cost of modification (float)
        """
        if x.shape != y.shape:
            raise ValueError(f"Shape mismatch: x {x.shape} vs y {y.shape}")
        
        diff = y - x
        cost = np.dot(self.alpha, diff)
        
        # Only positive costs are incurred
        return max(0.0, cost)
    
    def partial_cost(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        """
        Compute per-feature contribution to cost.
        
        Args:
            x: Original features
            y: Modified features
            
        Returns:
            Per-feature costs (shape: n_features,)
        """
        diff = y - x
        return self.alpha * diff
    
    def max_benefit_direction(self) -> np.ndarray:
        """
        Get the direction that reduces cost most per unit change.
        
        Returns:
            Normalized direction vector
        """
        # Direction of minimum cost is opposite to alpha
        direction = -self.alpha
        norm = np.linalg.norm(direction)
        if norm > 0:
            direction = direction / norm
        return direction


def create_uniform_costs(n_features: int, cost_value: float = 1.0) -> np.ndarray:
    """
    Create a uniform cost vector where all features have the same cost.
    
    Args:
        n_features: Number of features
        cost_value: Cost per unit for each feature
        
    Returns:
        Uniform cost vector
    """
    return np.full(n_features, cost_value)


def create_selective_costs(
    n_features: int,
    strategic_indices: List[int],
    strategic_cost: float = 1.0,
    other_cost: float = 0.0
) -> np.ndarray:
    """
    Create a cost vector where only certain features are modifiable.
    
    Args:
        n_features: Total number of features
        strategic_indices: Indices of manipulable features
        strategic_cost: Cost for manipulable features
        other_cost: Cost for non-manipulable features (typically 0)
        
    Returns:
        Selective cost vector
    """
    alpha = np.full(n_features, other_cost)
    alpha[strategic_indices] = strategic_cost
    return alpha


def create_heterogeneous_costs(
    n_features: int,
    cost_dict: Dict[int, float]
) -> np.ndarray:
    """
    Create a cost vector with feature-specific costs.
    
    Args:
        n_features: Total number of features
        cost_dict: Dictionary mapping feature indices to costs
        
    Returns:
        Heterogeneous cost vector
    """
    alpha = np.zeros(n_features)
    for idx, cost in cost_dict.items():
        if 0 <= idx < n_features:
            alpha[idx] = cost
    return alpha
