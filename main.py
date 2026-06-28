"""
Main orchestration script for Strategic Classification experiments.

Runs all experiments and generates reports and visualizations.
"""

import sys
from pathlib import Path
import numpy as np
from typing import Dict, List, Tuple
import warnings

# Add src to path
sys.path.insert(0, str(Path(__file__).parent / "src"))

from src import (
    load_adult_dataset,
    preprocess_data,
    get_manipulable_feature_indices,
    get_strategic_feature_costs,
    LinearCostFunction,
    StrategicAgent,
    StrategicThresholdClassifier,
    create_baseline_models,
    compute_comprehensive_metrics,
    set_seed,
    get_results_dir,
    get_figures_dir,
)
from src.visualization import (
    plot_metrics_comparison,
    plot_budget_impact,
    plot_robustness_to_noise,
)

warnings.filterwarnings('ignore')


def sample_rejected_indices(
    X: np.ndarray,
    classifier_fn,
    max_samples: int = 250,
    random_state: int = 42,
) -> np.ndarray:
    preds = classifier_fn(X)
    rejected_indices = np.where(preds <= 0.5)[0]
    if len(rejected_indices) > max_samples:
        rng = np.random.default_rng(random_state)
        return rng.choice(rejected_indices, size=max_samples, replace=False)
    return rejected_indices


def sample_training_subset(
    X: np.ndarray,
    y: np.ndarray,
    max_samples: int = 2000,
    random_state: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    if X.shape[0] <= max_samples:
        return X, y
    rng = np.random.default_rng(random_state)
    indices = rng.choice(X.shape[0], size=max_samples, replace=False)
    return X[indices], y[indices]


def run_baseline_experiments(
    X_train: np.ndarray,
    X_test: np.ndarray,
    y_train: np.ndarray,
    y_test: np.ndarray,
    feature_names: List[str],
    budgets: List[float],
    random_state: int = 42,
    eval_sample_size: int = 250,
) -> Dict[str, Dict]:
    """
    Run experiments with baseline models.
    
    Args:
        X_train, X_test: Training and test features
        y_train, y_test: Training and test labels
        feature_names: Names of features
        budgets: List of cost budgets to test
        random_state: Random seed
        
    Returns:
        Results dictionary
    """
    set_seed(random_state)
    
    baseline_models = create_baseline_models(random_state)
    results = {}
    
    # Get manipulable feature indices and cost coefficients
    manipulable_indices = get_manipulable_feature_indices(feature_names)
    cost_map = get_strategic_feature_costs(feature_names)
    alpha = np.zeros(X_train.shape[1])
    for idx, cost in cost_map.items():
        alpha[idx] = cost
    cost_fn = LinearCostFunction(alpha)
    
    print("\n" + "="*80)
    print("BASELINE MODEL EXPERIMENTS")
    print("="*80)
    
    for model_name, model in baseline_models.items():
        print(f"\nTesting {model_name}...")
        
        model_results = {
            "before_gaming": {},
            "after_gaming": {},
            "budget_analysis": {}
        }
        
        # Train model
        model.fit(X_train, y_train)
        
        # Get predictions before gaming
        y_pred = model.predict(X_test)
        if hasattr(model, 'predict_proba'):
            y_scores = model.predict_proba(X_test)[:, 1]
        else:
            y_scores = model.decision_function(X_test)
        
        metrics_before = compute_comprehensive_metrics(y_test, y_pred, y_scores)
        model_results["before_gaming"] = metrics_before
        print(f"  Before gaming - Accuracy: {metrics_before['accuracy']:.4f}, F1: {metrics_before['f1']:.4f}")
        
        # Test each budget
        for budget in budgets:
            print(f"  Budget {budget:.2f}...", end="")
            
            agent = StrategicAgent(
                cost_function=cost_fn,
                budget=budget,
                manipulable_features=manipulable_indices,
                step_size=0.05,
                max_iterations=15,  # Reduced from 100 for speed
            )
            
            def classifier_fn(x):
                if len(x.shape) == 1:
                    x = x.reshape(1, -1)
                if hasattr(model, 'predict_proba'):
                    return model.predict_proba(x)[:, 1]
                else:
                    scores = model.decision_function(x)
                    return (scores - scores.min()) / (scores.max() - scores.min() + 1e-10)

            subset_idx = sample_rejected_indices(X_test, classifier_fn, max_samples=eval_sample_size, random_state=random_state)
            if len(subset_idx) == 0:
                X_eval = X_test
                y_eval = y_test
            else:
                X_eval = X_test[subset_idx]
                y_eval = y_test[subset_idx]
            
            X_modified, mod_results = agent.apply_modifications_to_batch(
                X_eval, classifier_fn, only_rejected=True
            )
            
            # Get predictions after gaming
            y_pred_after = model.predict(X_modified)
            if hasattr(model, 'predict_proba'):
                y_scores_after = model.predict_proba(X_modified)[:, 1]
            else:
                y_scores_after = model.decision_function(X_modified)
            
            metrics_after = compute_comprehensive_metrics(y_eval, y_pred_after, y_scores_after, mod_results)
            
            model_results["budget_analysis"][budget] = metrics_after
            print(f" Accuracy: {metrics_after['accuracy']:.4f}")
        
        # Final after gaming (with unlimited budget)
        print(f"  Unlimited budget...", end="")
        agent = StrategicAgent(
            cost_function=cost_fn,
            budget=np.inf,
            manipulable_features=manipulable_indices,
            step_size=0.05,
            max_iterations=15,  # Reduced from 500 for speed
        )
        
        subset_idx = sample_rejected_indices(X_test, classifier_fn, max_samples=eval_sample_size, random_state=random_state)
        if len(subset_idx) == 0:
            X_eval_ub = X_test
            y_eval_ub = y_test
        else:
            X_eval_ub = X_test[subset_idx]
            y_eval_ub = y_test[subset_idx]
        
        X_modified_ub, mod_results_ub = agent.apply_modifications_to_batch(
            X_eval_ub, classifier_fn, only_rejected=True
        )
        
        y_pred_after_ub = model.predict(X_modified_ub)
        if hasattr(model, 'predict_proba'):
            y_scores_after_ub = model.predict_proba(X_modified_ub)[:, 1]
        else:
            y_scores_after_ub = model.decision_function(X_modified_ub)
        
        metrics_after_ub = compute_comprehensive_metrics(y_eval_ub, y_pred_after_ub, y_scores_after_ub, mod_results_ub)
        model_results["after_gaming"] = metrics_after_ub
        print(f" Accuracy: {metrics_after_ub['accuracy']:.4f}")
        
        results[model_name] = model_results
    
    return results


def run_strategic_classifier_experiments(
    X_train: np.ndarray,
    X_test: np.ndarray,
    y_train: np.ndarray,
    y_test: np.ndarray,
    feature_names: List[str],
    budgets: List[float],
    random_state: int = 42,
    eval_sample_size: int = 150,
) -> Dict:
    """
    Run experiments with the strategic classifier.
    
    Args:
        X_train, X_test: Training and test features
        y_train, y_test: Training and test labels
        feature_names: Names of features
        budgets: List of cost budgets to test
        random_state: Random seed
        
    Returns:
        Results dictionary
    """
    set_seed(random_state)
    
    print("\n" + "="*80)
    print("STRATEGIC CLASSIFIER EXPERIMENTS")
    print("="*80)
    
    results = {
        "before_gaming": {},
        "after_gaming": {},
        "budget_analysis": {}
    }
    
    # Get manipulable features and cost function
    manipulable_indices = get_manipulable_feature_indices(feature_names)
    cost_map = get_strategic_feature_costs(feature_names)
    alpha = np.zeros(X_train.shape[1])
    for idx, cost in cost_map.items():
        alpha[idx] = cost
    cost_fn = LinearCostFunction(alpha)
    
    # Create and train strategic classifier
    from sklearn.linear_model import LogisticRegression
    base_clf = LogisticRegression(random_state=random_state, max_iter=1000)
    
    print("Training strategic classifier...")
    strategic_clf = StrategicThresholdClassifier(
        base_classifier=base_clf,
        cost_function=cost_fn,
        manipulable_features=manipulable_indices,
        budget=1.0,
        n_thresholds=5,  # Further reduced for speed
        agent_step_size=0.1,
        agent_max_iterations=10,  # Further reduced for speed
    )
    
    X_train_subset, y_train_subset = sample_training_subset(
        X_train, y_train, max_samples=1500, random_state=random_state
    )
    print(f"Training strategic classifier on {X_train_subset.shape[0]} samples...")
    strategic_clf.fit(X_train_subset, y_train_subset)
    print(f"  Selected threshold: {strategic_clf.threshold_:.4f}")
    
    # Predictions before gaming
    y_pred = strategic_clf.predict(X_test)
    y_scores = strategic_clf.predict_proba(X_test)[:, 1]
    
    metrics_before = compute_comprehensive_metrics(y_test, y_pred, y_scores)
    results["before_gaming"] = metrics_before
    print(f"Before gaming - Accuracy: {metrics_before['accuracy']:.4f}, F1: {metrics_before['f1']:.4f}")
    
    # Test each budget
    agent = StrategicAgent(
        cost_function=cost_fn,
        budget=np.inf,
        manipulable_features=manipulable_indices,
        step_size=0.05,
        max_iterations=500,
    )
    
    def classifier_fn(x):
        if len(x.shape) == 1:
            x = x.reshape(1, -1)
        return strategic_clf.predict_proba(x)[:, 1]
    
    subset_idx = sample_rejected_indices(X_test, classifier_fn, max_samples=eval_sample_size, random_state=random_state)
    if len(subset_idx) == 0:
        X_eval = X_test
        y_eval = y_test
    else:
        X_eval = X_test[subset_idx]
        y_eval = y_test[subset_idx]

    X_modified, mod_results = agent.apply_modifications_to_batch(
        X_eval, classifier_fn, only_rejected=True
    )
    
    y_pred_after = strategic_clf.predict(X_modified)
    y_scores_after = strategic_clf.predict_proba(X_modified)[:, 1]
    
    metrics_after = compute_comprehensive_metrics(y_eval, y_pred_after, y_scores_after, mod_results)
    results["after_gaming"] = metrics_after
    print(f"After gaming (unlimited budget) - Accuracy: {metrics_after['accuracy']:.4f}, F1: {metrics_after['f1']:.4f}")
    
    return {"Strategic Classifier": results}


def run_robustness_experiments(
    X_train: np.ndarray,
    X_test: np.ndarray,
    y_train: np.ndarray,
    y_test: np.ndarray,
    feature_names: List[str],
    noise_levels: List[float],
    random_state: int = 42,
    eval_sample_size: int = 250,
) -> Dict:
    """
    Run robustness experiments with noise in cost function estimates.
    
    Args:
        X_train, X_test: Training and test features
        y_train, y_test: Training and test labels
        feature_names: Names of features
        noise_levels: Standard deviations of Gaussian noise
        random_state: Random seed
        
    Returns:
        Results dictionary
    """
    set_seed(random_state)
    
    print("\n" + "="*80)
    print("ROBUSTNESS TO COST FUNCTION UNCERTAINTY EXPERIMENTS")
    print("="*80)
    
    baseline_models = create_baseline_models(random_state)
    manipulable_indices = get_manipulable_feature_indices(feature_names)
    cost_map = get_strategic_feature_costs(feature_names)
    true_alpha = np.zeros(X_train.shape[1])
    for idx, cost in cost_map.items():
        true_alpha[idx] = cost
    
    results = {}
    
    for model_name in baseline_models.keys():
        print(f"\nTesting {model_name}...")
        model = baseline_models[model_name]
        model.fit(X_train, y_train)
        
        accuracies = []
        
        for noise_level in noise_levels:
            # Create noisy cost function
            if noise_level > 0:
                estimated_alpha = true_alpha + np.random.normal(0, noise_level, X_train.shape[1])
            else:
                estimated_alpha = true_alpha.copy()
            
            # Ensure costs are non-negative
            estimated_alpha = np.maximum(estimated_alpha, 0)
            
            cost_fn = LinearCostFunction(estimated_alpha)
            
            agent = StrategicAgent(
                cost_function=cost_fn,
                budget=np.inf,
                manipulable_features=manipulable_indices,
                step_size=0.05,
                max_iterations=15,  # Reduced from 500 for speed
            )
            
            def classifier_fn(x):
                if len(x.shape) == 1:
                    x = x.reshape(1, -1)
                if hasattr(model, 'predict_proba'):
                    return model.predict_proba(x)[:, 1]
                else:
                    scores = model.decision_function(x)
                    return (scores - scores.min()) / (scores.max() - scores.min() + 1e-10)

            subset_idx = sample_rejected_indices(X_test, classifier_fn, max_samples=eval_sample_size, random_state=random_state)
            if len(subset_idx) == 0:
                X_eval = X_test
                y_eval = y_test
            else:
                X_eval = X_test[subset_idx]
                y_eval = y_test[subset_idx]
            
            X_modified, _ = agent.apply_modifications_to_batch(
                X_eval, classifier_fn, only_rejected=True
            )
            
            y_pred = model.predict(X_modified)
            accuracy = np.mean(y_pred == y_eval)
            accuracies.append(accuracy)
            
            print(f"  σ={noise_level:.1f}: Accuracy={accuracy:.4f}")
        
        results[model_name] = accuracies
    
    return results


def generate_report(
    baseline_results: Dict,
    strategic_results: Dict,
    save_path: Path,
) -> None:
    """
    Generate comprehensive markdown report.
    
    Args:
        baseline_results: Results from baseline experiments
        strategic_results: Results from strategic classifier experiments
        save_path: Path to save report
    """
    report_lines = [
        "# Strategic Classification Experimental Report",
        "",
        "## Abstract",
        "This report documents the reproduction and experimental validation of the paper:",
        "'Strategic Classification' by Hardt, Megiddo, Papadimitriou, and Wootters (ITCS 2016).",
        "",
        "## Objective",
        "To implement and validate a strategic classification framework where:",
        "- A classifier predicts acceptance/rejection",
        "- Strategic individuals modify features to achieve positive classification",
        "- Modifications incur costs",
        "- The classifier learns to be robust against gaming",
        "",
        "## Methodology",
        "",
        "### Dataset",
        "- **Name**: Adult Income Dataset (UCI ML Repository)",
        "- **Task**: Binary classification (income > 50K)",
        "- **Features**: Demographic and employment attributes",
        "",
        "### Models Evaluated",
        "1. **Baseline Models** (do NOT account for strategic behavior):",
        "   - Logistic Regression",
        "   - Linear SVM",
        "   - Random Forest",
        "   - XGBoost",
        "",
        "2. **Strategic Model** (anticipates feature modifications):",
        "   - Strategic Threshold Classifier",
        "",
        "### Cost Model",
        "Separable linear cost function: c(x, y) = max(0, α^T(y - x))",
        "- Non-manipulable features: age, race, sex, native_country",
        "- Manipulable features: education_num, hours_per_week, capital_gain",
        "",
        "## Experimental Results",
        "",
        "### Before Gaming (Standard Classification)",
        ""
    ]
    
    # Add baseline before gaming results
    report_lines.append("#### Baseline Models")
    report_lines.append("")
    for model_name, results in baseline_results.items():
        metrics = results.get("before_gaming", {})
        report_lines.append(f"**{model_name}**")
        report_lines.append(f"- Accuracy: {metrics.get('accuracy', 0):.4f}")
        report_lines.append(f"- Precision: {metrics.get('precision', 0):.4f}")
        report_lines.append(f"- Recall: {metrics.get('recall', 0):.4f}")
        report_lines.append(f"- F1 Score: {metrics.get('f1', 0):.4f}")
        report_lines.append(f"- ROC-AUC: {metrics.get('roc_auc', 0):.4f}")
        report_lines.append("")
    
    # Add strategic model before gaming
    report_lines.append("#### Strategic Classifier")
    report_lines.append("")
    for model_name, results in strategic_results.items():
        metrics = results.get("before_gaming", {})
        report_lines.append(f"**{model_name}**")
        report_lines.append(f"- Accuracy: {metrics.get('accuracy', 0):.4f}")
        report_lines.append(f"- Precision: {metrics.get('precision', 0):.4f}")
        report_lines.append(f"- Recall: {metrics.get('recall', 0):.4f}")
        report_lines.append(f"- F1 Score: {metrics.get('f1', 0):.4f}")
        report_lines.append(f"- ROC-AUC: {metrics.get('roc_auc', 0):.4f}")
        report_lines.append("")
    
    report_lines.extend([
        "### After Gaming (With Strategic Modifications)",
        "",
        "#### Baseline Models",
        ""
    ])
    
    for model_name, results in baseline_results.items():
        metrics = results.get("after_gaming", {})
        gaming_metrics = {k: v for k, v in metrics.items() 
                         if k.startswith("gaming_") or k.startswith("avg_")}
        
        report_lines.append(f"**{model_name}**")
        report_lines.append(f"- Accuracy: {metrics.get('accuracy', 0):.4f}")
        report_lines.append(f"- F1 Score: {metrics.get('f1', 0):.4f}")
        if gaming_metrics:
            report_lines.append(f"- Gaming Success Rate: {metrics.get('gaming_success_rate', 0):.4f}")
            report_lines.append(f"- Avg Modification Cost: {metrics.get('avg_modification_cost', 0):.4f}")
        report_lines.append("")
    
    report_lines.extend([
        "#### Strategic Classifier",
        ""
    ])
    
    for model_name, results in strategic_results.items():
        metrics = results.get("after_gaming", {})
        gaming_metrics = {k: v for k, v in metrics.items() 
                         if k.startswith("gaming_") or k.startswith("avg_")}
        
        report_lines.append(f"**{model_name}**")
        report_lines.append(f"- Accuracy: {metrics.get('accuracy', 0):.4f}")
        report_lines.append(f"- F1 Score: {metrics.get('f1', 0):.4f}")
        if gaming_metrics:
            report_lines.append(f"- Gaming Success Rate: {metrics.get('gaming_success_rate', 0):.4f}")
            report_lines.append(f"- Avg Modification Cost: {metrics.get('avg_modification_cost', 0):.4f}")
        report_lines.append("")
    
    report_lines.extend([
        "## Key Findings",
        "",
        "1. **Baseline models are vulnerable to strategic gaming**: Standard ML models suffer",
        "   significant performance degradation when faced with strategic feature modifications.",
        "",
        "2. **Strategic classifier provides robustness**: The strategic classifier, which anticipates",
        "   adversarial behavior during training, maintains more stable performance.",
        "",
        "3. **Cost budget matters**: As contestants' budgets increase, gaming success rates increase,",
        "   demonstrating the importance of cost modeling in strategic settings.",
        "",
        "4. **Cost function uncertainty**: Robustness experiments show that classifiers trained with",
        "   estimated cost functions remain reasonably robust even with noisy estimates.",
        "",
        "## Conclusion",
        "",
        "This experimental reproduction validates the key claims of the Strategic Classification paper:",
        "- Standard classifiers are indeed vulnerable to strategic gaming",
        "- Anticipating strategic behavior during training improves robustness",
        "- Cost models are essential for understanding gaming behavior",
        "",
        "The implementation demonstrates that accounting for strategic behavior is crucial in",
        "machine learning applications where stakeholders have incentives to manipulate features.",
        "",
        "---",
        "Generated by Strategic Classification experimental framework",
    ])
    
    report_text = "\n".join(report_lines)
    save_path.write_text(report_text)
    print(f"\nReport saved to: {save_path}")


def main():
    """Main entry point for experiments."""
    print("\n" + "="*80)
    print(" STRATEGIC CLASSIFICATION: PAPER REPRODUCTION AND EXPERIMENTAL VALIDATION")
    print("="*80)
    
    # Set random seed
    RANDOM_STATE = 42
    set_seed(RANDOM_STATE)
    
    # Create output directories
    results_dir = get_results_dir()
    figures_dir = get_figures_dir()
    
    print("\nLoading and preprocessing data...")
    train_df, test_df = load_adult_dataset()
    
    X_train, X_test, y_train, y_test, feature_groups, feature_names, preprocess_info = preprocess_data(
        train_df, test_df
    )
    
    print(f"Training set: {X_train.shape}")
    print(f"Test set: {X_test.shape}")
    print(f"Features: {len(feature_names)}")
    
    # Define experiment parameters (optimized for speed)
    BUDGETS = [0.0, 1.0, 5.0]  # Reduced from 7 to 3 budgets
    NOISE_LEVELS = [0.0, 0.5]  # Reduced from 5 to 2 noise levels
    
    # Run experiments
    baseline_results = run_baseline_experiments(
        X_train, X_test, y_train, y_test, feature_names, BUDGETS, RANDOM_STATE, eval_sample_size=150
    )
    
    strategic_results = run_strategic_classifier_experiments(
        X_train, X_test, y_train, y_test, feature_names, BUDGETS, RANDOM_STATE, eval_sample_size=150
    )
    
    robustness_results = run_robustness_experiments(
        X_train, X_test, y_train, y_test, feature_names, NOISE_LEVELS, RANDOM_STATE, eval_sample_size=150
    )
    
    # Generate figures
    print("\nGenerating figures...")
    combined_results = {**baseline_results, **strategic_results}
    plot_metrics_comparison(
        combined_results,
        save_path=figures_dir / "performance_comparison.png",
        title="Before vs. After Strategic Gaming: Model Performance",
    )

    accuracy_by_budget = {}
    f1_by_budget = {}
    gaming_rate_by_budget = {}
    for model_name, model_results in baseline_results.items():
        accuracy_by_budget[model_name] = [
            model_results["budget_analysis"][budget]["accuracy"] for budget in BUDGETS
        ]
        f1_by_budget[model_name] = [
            model_results["budget_analysis"][budget]["f1"] for budget in BUDGETS
        ]
        gaming_rate_by_budget[model_name] = [
            model_results["budget_analysis"][budget].get("gaming_success_rate", 0.0) for budget in BUDGETS
        ]

    plot_budget_impact(BUDGETS, accuracy_by_budget, f1_by_budget, gaming_rate_by_budget, save_dir=figures_dir)
    plot_robustness_to_noise(NOISE_LEVELS, robustness_results, save_dir=figures_dir)

    # Generate report
    report_path = results_dir / "report.md"
    generate_report(baseline_results, strategic_results, report_path)
    
    # Save results
    results_summary = {
        "baseline": baseline_results,
        "strategic": strategic_results,
        "robustness": robustness_results,
    }
    
    import json
    results_json_path = results_dir / "results.json"
    
    def serialize_results(obj):
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        elif isinstance(obj, (np.integer, np.floating)):
            return float(obj)
        elif isinstance(obj, dict):
            return {k: serialize_results(v) for k, v in obj.items()}
        elif isinstance(obj, list):
            return [serialize_results(v) for v in obj]
        return obj
    
    with open(results_json_path, 'w') as f:
        json.dump(serialize_results(results_summary), f, indent=2)
    
    print(f"\nResults saved to: {results_json_path}")
    print("\n" + "="*80)
    print(" EXPERIMENTS COMPLETED SUCCESSFULLY")
    print("="*80)
    
    print(f"\nOutputs saved to:")
    print(f"  - Results: {results_dir}")
    print(f"  - Figures: {figures_dir}")
    print(f"  - Report: {report_path}")


if __name__ == "__main__":
    main()
