import json
from pathlib import Path
import numpy as np
from sklearn.linear_model import LogisticRegression

import sys
sys.path.insert(0, str(Path(__file__).parent / 'src'))
from src import (
    load_adult_dataset,
    preprocess_data,
    get_strategic_feature_costs,
    get_manipulable_feature_indices,
    LinearCostFunction,
    StrategicAgent,
    StrategicThresholdClassifier,
    create_baseline_models,
    compute_comprehensive_metrics,
    set_seed,
    get_results_dir,
)


def build_cost_function(feature_names):
    costs = get_strategic_feature_costs(feature_names)
    alpha = np.zeros(len(feature_names), dtype=np.float64)
    for idx, cost in costs.items():
        alpha[idx] = cost
    return LinearCostFunction(alpha)


def run_experiments():
    set_seed(42)
    train_df, test_df = load_adult_dataset()
    X_train, X_test, y_train, y_test, feature_groups, feature_names, info = preprocess_data(train_df, test_df)
    results_dir = get_results_dir()
    results_dir.mkdir(parents=True, exist_ok=True)

    budgets = [0.0, 0.5, 1.0, 2.0, np.inf]
    summary = {
        'baseline': {},
        'strategic': {},
        'budget_analysis': {},
    }

    cost_fn = build_cost_function(feature_names)
    manipulable_indices = get_manipulable_feature_indices(feature_names)

    baseline_models = create_baseline_models(42)
    for model_name, model in baseline_models.items():
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        y_scores = model.predict_proba(X_test)[:, 1] if hasattr(model, 'predict_proba') else model.decision_function(X_test)
        before = compute_comprehensive_metrics(y_test, y_pred, y_scores)
        summary['baseline'][model_name] = {'before_gaming': before, 'budgets': {}}

        def classifier_fn(x):
            if len(x.shape) == 1:
                x = x.reshape(1, -1)
            if hasattr(model, 'predict_proba'):
                return model.predict_proba(x)[:, 1]
            else:
                scores = model.decision_function(x)
                return (scores - scores.min()) / (scores.max() - scores.min() + 1e-10)

        for budget in budgets:
            agent = StrategicAgent(
                cost_function=cost_fn,
                budget=budget,
                manipulable_features=manipulable_indices,
                step_size=0.05,
                max_iterations=200,
            )
            X_mod, mod_results = agent.apply_modifications_to_batch(X_test, classifier_fn, only_rejected=True)
            y_pred_mod = model.predict(X_mod)
            y_scores_mod = model.predict_proba(X_mod)[:, 1] if hasattr(model, 'predict_proba') else model.decision_function(X_mod)
            summary['baseline'][model_name]['budgets'][str(budget)] = compute_comprehensive_metrics(y_test, y_pred_mod, y_scores_mod, mod_results)

    base_clf = LogisticRegression(random_state=42, max_iter=1000)
    strategic_clf = StrategicThresholdClassifier(
        base_classifier=base_clf,
        cost_function=cost_fn,
        manipulable_features=manipulable_indices,
        budget=1.0,
        n_thresholds=20,
        agent_step_size=0.1,
        agent_max_iterations=200,
    )
    strategic_clf.fit(X_train, y_train)
    y_pred = strategic_clf.predict(X_test)
    y_scores = strategic_clf.predict_proba(X_test)[:, 1]
    before = compute_comprehensive_metrics(y_test, y_pred, y_scores)
    summary['strategic']['before_gaming'] = before
    agent = StrategicAgent(
        cost_function=cost_fn,
        budget=np.inf,
        manipulable_features=manipulable_indices,
        step_size=0.05,
        max_iterations=200,
    )
    def strategic_score(x):
        if len(x.shape) == 1:
            x = x.reshape(1, -1)
        return strategic_clf.predict_proba(x)[:, 1]
    X_mod, mod_results = agent.apply_modifications_to_batch(X_test, strategic_score, only_rejected=True)
    y_pred_mod = strategic_clf.predict(X_mod)
    y_scores_mod = strategic_clf.predict_proba(X_mod)[:, 1]
    summary['strategic']['after_gaming'] = compute_comprehensive_metrics(y_test, y_pred_mod, y_scores_mod, mod_results)

    report_lines = [
        '# Strategic Classification Comparison Report',
        '',
        '## Baseline Models',
        ''
    ]
    for model_name, data in summary['baseline'].items():
        report_lines.append(f'### {model_name}')
        before = data['before_gaming']
        report_lines.append(f'- Before gaming: Accuracy={before["accuracy"]:.4f}, F1={before["f1"]:.4f}, ROC-AUC={before["roc_auc"]:.4f}')
        for budget, metrics in data['budgets'].items():
            report_lines.append(f'- Budget {budget}: Accuracy={metrics["accuracy"]:.4f}, F1={metrics["f1"]:.4f}, Gaming Success={metrics.get("gaming_success_rate", 0.0):.4f}')
        report_lines.append('')

    report_lines.extend([
        '## Strategic Classifier',
        '',
        f'- Before gaming: Accuracy={summary["strategic"]["before_gaming"]["accuracy"]:.4f}, F1={summary["strategic"]["before_gaming"]["f1"]:.4f}, ROC-AUC={summary["strategic"]["before_gaming"]["roc_auc"]:.4f}',
        f'- After gaming (unlimited): Accuracy={summary["strategic"]["after_gaming"]["accuracy"]:.4f}, F1={summary["strategic"]["after_gaming"]["f1"]:.4f}, Gaming Success={summary["strategic"]["after_gaming"].get("gaming_success_rate", 0.0):.4f}',
        ''
    ])

    report_path = results_dir / 'quick_compare_report.md'
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write('\n'.join(report_lines))
    with open(results_dir / 'quick_compare_results.json', 'w', encoding='utf-8') as f:
        json.dump(summary, f, indent=2)

    print(f'Report written to: {report_path}')
    print(f'Results written to: {results_dir / "quick_compare_results.json"}')


if __name__ == '__main__':
    run_experiments()
