"""Strategic Classification package."""

from .data_loader import load_adult_dataset
from .preprocessing import (
    preprocess_data,
    get_manipulable_feature_indices,
    get_strategic_feature_costs,
    NON_MANIPULABLE_FEATURES,
    STRATEGIC_FEATURES,
)
from .cost_functions import LinearCostFunction, create_uniform_costs
from .strategic_agent import StrategicAgent
from .strategic_classifier import StrategicThresholdClassifier
from .baseline_models import create_baseline_models
from .evaluation import compute_comprehensive_metrics, EvaluationReport
from .utils import set_seed, ensure_dir, get_data_dir, get_results_dir, get_figures_dir

__all__ = [
    'load_adult_dataset',
    'preprocess_data',
    'get_manipulable_feature_indices',
    'get_strategic_feature_costs',
    'NON_MANIPULABLE_FEATURES',
    'STRATEGIC_FEATURES',
    'LinearCostFunction',
    'create_uniform_costs',
    'StrategicAgent',
    'StrategicThresholdClassifier',
    'create_baseline_models',
    'compute_comprehensive_metrics',
    'EvaluationReport',
    'set_seed',
    'ensure_dir',
    'get_data_dir',
    'get_results_dir',
    'get_figures_dir',
]
