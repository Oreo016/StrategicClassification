"""
Utility functions for the Strategic Classification project.
"""

import os
import numpy as np
from pathlib import Path
from typing import Union


def ensure_dir(path: Union[str, Path]) -> Path:
    """
    Ensure a directory exists, creating it if necessary.
    
    Args:
        path: Path to directory
        
    Returns:
        Path object for the directory
    """
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    return path


def set_seed(seed: int = 42) -> None:
    """
    Set random seeds for reproducibility.
    
    Args:
        seed: Random seed value
    """
    np.random.seed(seed)
    import random
    random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
    except ImportError:
        pass


def get_project_root() -> Path:
    """Get the root directory of the project."""
    return Path(__file__).parent.parent


def get_data_dir() -> Path:
    """Get the data directory path."""
    return ensure_dir(get_project_root() / "data")


def get_results_dir() -> Path:
    """Get the results directory path."""
    return ensure_dir(get_project_root() / "results")


def get_figures_dir() -> Path:
    """Get the figures directory path."""
    return ensure_dir(get_results_dir() / "figures")
