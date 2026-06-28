"""
Visualization utilities for strategic classification experiments.

Generates publication-quality plots using matplotlib.
"""

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from typing import Dict, List, Tuple, Optional
from pathlib import Path


def setup_plotting_style():
    """Configure matplotlib for publication-quality plots."""
    plt.rcParams.update({
        'figure.figsize': (10, 6),
        'font.size': 11,
        'font.family': 'sans-serif',
        'axes.labelsize': 12,
        'axes.titlesize': 13,
        'xtick.labelsize': 10,
        'ytick.labelsize': 10,
        'legend.fontsize': 10,
        'lines.linewidth': 2,
        'lines.markersize': 6,
        'axes.grid': True,
        'grid.alpha': 0.3,
    })


def plot_metrics_comparison(
    metrics_dict: Dict[str, Dict[str, float]],
    before_label: str = "Before Gaming",
    after_label: str = "After Gaming",
    save_path: Optional[Path] = None,
    title: str = "Model Performance: Before vs After Strategic Gaming",
) -> None:
    """
    Plot metrics comparison for all models.
    
    Args:
        metrics_dict: Dictionary mapping model names to metric dictionaries
        before_label: Label for before gaming
        after_label: Label for after gaming
        save_path: Path to save figure
        title: Plot title
    """
    setup_plotting_style()
    
    # Collect all metrics
    metric_names = set()
    for model_metrics in metrics_dict.values():
        if isinstance(model_metrics, dict):
            if "before_gaming" in model_metrics:
                metric_names.update(model_metrics["before_gaming"].keys())
            elif "after_gaming" in model_metrics:
                metric_names.update(model_metrics["after_gaming"].keys())
    
    metric_names = sorted([m for m in metric_names if m != "roc_auc"])
    
    if not metric_names:
        print("No metrics to plot")
        return
    
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    axes = axes.flatten()
    
    x = np.arange(len(metrics_dict))
    width = 0.35
    
    for idx, metric in enumerate(metric_names):
        if idx >= len(axes):
            break
        
        ax = axes[idx]
        before_vals = []
        after_vals = []
        
        for model_name, model_metrics in metrics_dict.items():
            if isinstance(model_metrics, dict):
                if "before_gaming" in model_metrics:
                    before_vals.append(model_metrics["before_gaming"].get(metric, 0))
                    after_vals.append(model_metrics["after_gaming"].get(metric, 0))
                else:
                    before_vals.append(model_metrics.get(metric, 0))
                    after_vals.append(0)
        
        ax.bar(x - width/2, before_vals, width, label=before_label, alpha=0.8)
        ax.bar(x + width/2, after_vals, width, label=after_label, alpha=0.8)
        
        ax.set_xlabel("Model")
        ax.set_ylabel(metric.capitalize())
        ax.set_title(f"{metric.capitalize()} Comparison")
        ax.set_xticks(x)
        ax.set_xticklabels(metrics_dict.keys(), rotation=45, ha='right')
        ax.legend()
        ax.set_ylim([0, 1.1])
        ax.grid(True, alpha=0.3)
    
    plt.suptitle(title, fontsize=14, fontweight='bold')
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Saved figure: {save_path}")
    
    plt.close(fig)


def plot_budget_impact(
    budgets: List[float],
    accuracy_by_budget: Dict[str, List[float]],
    f1_by_budget: Dict[str, List[float]],
    gaming_rate_by_budget: Dict[str, List[float]],
    save_dir: Optional[Path] = None,
) -> None:
    """
    Plot performance metrics vs budget for all models.
    
    Args:
        budgets: List of budget values tested
        accuracy_by_budget: Dict mapping model names to accuracy lists
        f1_by_budget: Dict mapping model names to F1 lists
        gaming_rate_by_budget: Dict mapping model names to gaming success rate lists
        save_dir: Directory to save figures
    """
    setup_plotting_style()
    
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    
    models = list(accuracy_by_budget.keys())
    colors = plt.cm.tab10(np.linspace(0, 1, len(models)))
    
    # Accuracy vs Budget
    ax = axes[0]
    for model, color in zip(models, colors):
        ax.plot(budgets, accuracy_by_budget[model], marker='o', label=model, color=color)
    ax.set_xlabel("Cost Budget")
    ax.set_ylabel("Accuracy")
    ax.set_title("Accuracy vs Budget")
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # F1 vs Budget
    ax = axes[1]
    for model, color in zip(models, colors):
        ax.plot(budgets, f1_by_budget[model], marker='s', label=model, color=color)
    ax.set_xlabel("Cost Budget")
    ax.set_ylabel("F1 Score")
    ax.set_title("F1 Score vs Budget")
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # Gaming Success Rate vs Budget
    ax = axes[2]
    for model, color in zip(models, colors):
        ax.plot(budgets, gaming_rate_by_budget[model], marker='^', label=model, color=color)
    ax.set_xlabel("Cost Budget")
    ax.set_ylabel("Gaming Success Rate")
    ax.set_title("Gaming Success Rate vs Budget")
    ax.legend()
    ax.grid(True, alpha=0.3)
    ax.set_ylim([0, 1.05])
    
    plt.suptitle("Model Robustness to Strategic Gaming", fontsize=14, fontweight='bold')
    plt.tight_layout()
    
    if save_dir:
        save_path = Path(save_dir) / "budget_impact.png"
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Saved figure: {save_path}")
    
    plt.close(fig)


def plot_robustness_to_noise(
    noise_levels: List[float],
    accuracy_by_noise: Dict[str, List[float]],
    save_dir: Optional[Path] = None,
) -> None:
    """
    Plot robustness to cost uncertainty (noise in alpha estimates).
    
    Args:
        noise_levels: Standard deviations of Gaussian noise
        accuracy_by_noise: Dict mapping model names to accuracy lists
        save_dir: Directory to save figure
    """
    setup_plotting_style()
    
    fig, ax = plt.subplots(figsize=(10, 6))
    
    models = list(accuracy_by_noise.keys())
    colors = plt.cm.tab10(np.linspace(0, 1, len(models)))
    
    for model, color in zip(models, colors):
        ax.plot(noise_levels, accuracy_by_noise[model], marker='o', 
                label=model, color=color, linewidth=2)
    
    ax.set_xlabel("Noise Level (σ)")
    ax.set_ylabel("Accuracy After Gaming")
    ax.set_title("Classifier Robustness to Cost Function Uncertainty")
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_dir:
        save_path = Path(save_dir) / "robustness_to_noise.png"
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Saved figure: {save_path}")
    
    plt.close(fig)


def plot_feature_modifications(
    feature_names: List[str],
    modification_frequencies: Dict[int, float],
    save_dir: Optional[Path] = None,
) -> None:
    """
    Plot which features are most commonly modified.
    
    Args:
        feature_names: Names of features
        modification_frequencies: Dict mapping feature indices to modification frequencies
        save_dir: Directory to save figure
    """
    setup_plotting_style()
    
    fig, ax = plt.subplots(figsize=(12, 6))
    
    indices = sorted(modification_frequencies.keys())
    frequencies = [modification_frequencies[i] for i in indices]
    labels = [feature_names[i] if i < len(feature_names) else f"Feature {i}" for i in indices]
    
    ax.barh(labels, frequencies, color='steelblue', alpha=0.8)
    
    ax.set_xlabel("Modification Frequency")
    ax.set_title("Feature Modification Frequency by Strategic Agents")
    ax.grid(True, alpha=0.3, axis='x')
    
    plt.tight_layout()
    
    if save_dir:
        save_path = Path(save_dir) / "feature_modifications.png"
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Saved figure: {save_path}")
    
    plt.close(fig)


def plot_roc_curves(
    models: Dict[str, Tuple[np.ndarray, np.ndarray]],
    save_dir: Optional[Path] = None,
) -> None:
    """
    Plot ROC curves for multiple models.
    
    Args:
        models: Dict mapping model names to (y_true, y_scores) tuples
        save_dir: Directory to save figure
    """
    from sklearn.metrics import roc_curve, auc
    
    setup_plotting_style()
    
    fig, ax = plt.subplots(figsize=(10, 8))
    
    colors = plt.cm.tab10(np.linspace(0, 1, len(models)))
    
    for (model_name, (y_true, y_scores)), color in zip(models.items(), colors):
        fpr, tpr, _ = roc_curve(y_true, y_scores)
        roc_auc = auc(fpr, tpr)
        ax.plot(fpr, tpr, color=color, lw=2, label=f"{model_name} (AUC = {roc_auc:.3f})")
    
    # Diagonal line
    ax.plot([0, 1], [0, 1], 'k--', lw=1, label='Random Classifier')
    
    ax.set_xlabel('False Positive Rate')
    ax.set_ylabel('True Positive Rate')
    ax.set_title('ROC Curves: Model Comparison')
    ax.legend(loc='lower right')
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_dir:
        save_path = Path(save_dir) / "roc_curves.png"
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Saved figure: {save_path}")
    
    plt.close(fig)
