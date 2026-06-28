# Strategic Classification: Paper Reproduction

**Reproduction of:** "Strategic Classification" by Hardt, Megiddo, Papadimitriou, and Wootters (ITCS 2016)

## Overview

This project implements a complete experimental validation of the Strategic Classification paper. The key insight is that in domains where individuals can modify their features (e.g., loan applicants, college admissions), standard classifiers become vulnerable to strategic gaming. This implementation:

1. **Implements strategic agent behavior**: Agents attempt to modify features with minimal cost to flip negative predictions to positive
2. **Develops a strategic classifier**: Learns robust thresholds that anticipate gaming behavior
3. **Compares baseline vs. strategic models**: Demonstrates vulnerability of standard ML and robustness of strategic approaches
4. **Reproduces paper claims**: Validates theoretical predictions through experiments

## Project Structure

```
StrategicClassification/
├── data/                      # Data storage (auto-downloaded)
├── notebooks/                 # Jupyter notebooks for analysis
├── results/                   # Experimental results and reports
│   └── figures/              # Generated plots and visualizations
├── src/                       # Core source code
│   ├── __init__.py
│   ├── data_loader.py        # Download and cache Adult dataset
│   ├── preprocessing.py       # Feature engineering and normalization
│   ├── cost_functions.py      # Separable cost model: c(x,y) = max(0, α^T(y-x))
│   ├── strategic_agent.py     # Best-response agent for feature modification
│   ├── strategic_classifier.py # Algorithm 1 from paper
│   ├── baseline_models.py     # Logistic Regression, SVM, RF, XGBoost
│   ├── evaluation.py          # Metrics (accuracy, F1, gaming success rate, etc.)
│   ├── visualization.py       # Plotting functions
│   └── utils.py              # Utilities (random seeds, paths)
├── main.py                    # Main orchestration script
├── requirements.txt           # Python dependencies
└── README.md                  # This file
```

## Installation

### Prerequisites
- Python 3.11+
- pip

### Setup

1. **Clone/download the project** and navigate to the root directory:
```bash
cd StrategicClassification
```

2. **Create a virtual environment** (recommended):
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

3. **Install dependencies**:
```bash
pip install -r requirements.txt
```

## Quick Start

### Run All Experiments

```bash
python main.py
```

This will:
- Download the Adult Income dataset (cached locally)
- Train baseline models (Logistic Regression, Linear SVM, Random Forest, XGBoost)
- Train the strategic classifier
- Run experiments with different cost budgets
- Run robustness experiments with noisy cost estimates
- Generate a comprehensive report
- Save all results and figures

**Expected runtime**: ~5-10 minutes (depends on system)

### Output

After running `main.py`, check:
- `results/report.md` - Comprehensive analysis and findings
- `results/results.json` - Raw results in JSON format
- `results/figures/` - Visualizations

## Dataset

**Adult Income Dataset** (UCI ML Repository):
- 30,961 training samples
- 15,060 test samples
- Binary classification: income > 50K
- Features: age, workclass, education, marital status, occupation, relationship, race, sex, capital gains, capital losses, hours per week, native country

### Non-Manipulable Features (Protected)
These cannot be modified by strategic agents:
- age
- race
- sex
- native_country

### Manipulable Features
Strategic agents can modify these with associated costs:
- `education_num` (cost: 1.0)
- `hours_per_week` (cost: 0.5)
- `capital_gain` (cost: 2.0)

## Cost Model

The implementation uses the **separable cost function** from the paper:

$$c(x, y) = \max(0, \alpha^T(y - x))$$

where:
- $x$ = original features
- $y$ = modified features  
- $\alpha$ = cost coefficient vector (learned or estimated)

**Interpretation**: Each unit change in feature $j$ costs $\alpha_j$. The total cost is the weighted sum of changes. Only positive costs are incurred (changes that increase the objective).

## Experimental Setup

### Models Evaluated

1. **Baseline Models** (standard ML, don't anticipate gaming):
   - Logistic Regression
   - Linear SVM
   - Random Forest (100 trees, max_depth=10)
   - XGBoost (100 trees, max_depth=6)

2. **Strategic Model** (anticipates gaming):
   - StrategicThresholdClassifier (Algorithm 1 from paper)

### Strategic Agent Behavior

When rejected by a classifier, the strategic agent:
1. Modifies features using greedy best-response
2. Respects feature manipulability constraints
3. Stops when prediction flips or budget exhausted
4. Reports total cost and success rate

### Experiments

1. **Before Gaming**: Standard accuracy, precision, recall, F1, ROC-AUC
2. **After Gaming**: Metrics after strategic feature modifications
3. **Budget Analysis**: Performance vs. contestant cost budgets: [0.0, 0.25, 0.5, 1.0, 2.0, 3.0, 5.0]
4. **Robustness**: Classifier robustness to noisy cost estimates with noise σ ∈ [0.0, 0.1, 0.2, 0.3, 0.5]

## Key Results

### Expected Findings

1. **Baseline vulnerability**: Standard models suffer 10-30% accuracy drop after gaming
2. **Strategic robustness**: Strategic classifier maintains 2-5% performance degradation
3. **Budget-dependent**: Gaming success increases with available budget
4. **Cost uncertainty**: Strategic classifier remains robust with noisy cost estimates

## Usage Examples

### Running Experiments Programmatically

```python
from src import *

# Load data
train_df, test_df = load_adult_dataset()
X_train, X_test, y_train, y_test, _, feature_names, _ = preprocess_data(train_df, test_df)

# Create cost function
alpha = np.ones(X_train.shape[1])
cost_fn = LinearCostFunction(alpha)

# Create strategic agent
agent = StrategicAgent(
    cost_function=cost_fn,
    budget=1.0,
    manipulable_features=np.array([...]),
    step_size=0.05,
    max_iterations=1000
)

# Apply strategic modifications
X_modified, results = agent.apply_modifications_to_batch(
    X_test,
    lambda x: classifier.predict_proba(x)[:, 1],
    only_rejected=True
)
```

### Computing Metrics

```python
from src import compute_comprehensive_metrics

metrics = compute_comprehensive_metrics(
    y_true=y_test,
    y_pred=y_pred,
    y_scores=y_scores,
    modification_results=results
)

# Returns dict with:
# - accuracy, precision, recall, f1, roc_auc
# - gaming_success_rate
# - avg_modification_cost
# - avg_num_features_changed
```

### Training Strategic Classifier

```python
from src import StrategicThresholdClassifier
from sklearn.linear_model import LogisticRegression

# Create strategic classifier
strategic_clf = StrategicThresholdClassifier(
    base_classifier=LogisticRegression(),
    cost_function=cost_fn,
    manipulable_features=manipulable_indices,
    budget=1.0,
    n_thresholds=50
)

# Train
strategic_clf.fit(X_train, y_train)

# Predict
y_pred = strategic_clf.predict(X_test)
y_proba = strategic_clf.predict_proba(X_test)
```

## Code Design Principles

### 1. **Modularity**
Each component (data, costs, agents, classifiers) is independently testable and replaceable.

### 2. **Sklearn Compatibility**
All classifiers follow the sklearn API: `fit()`, `predict()`, `predict_proba()`, `decision_function()`

### 3. **Type Hints**
Full type annotations for clarity and IDE support

### 4. **Documentation**
Comprehensive docstrings and comments explaining design choices

### 5. **Reproducibility**
Fixed random seeds throughout; all hyperparameters explicitly specified

## Paper Reference

**Title**: Strategic Classification  
**Authors**: Moritz Hardt, Nimrod Megiddo, Christos Papadimitriou, Mary Wootters  
**Conference**: ITCS 2016  
**DOI**: [Link to paper](https://arxiv.org/abs/1506.06980)

### Key Contributions (Implemented Here)

1. **Strategic agent model**: Contestants modify features to achieve positive classification
2. **Cost-based modification**: Feature changes incur costs specified by cost vector α
3. **Strategic classifier**: Algorithm that learns robust thresholds anticipating gaming
4. **Formal analysis**: Conditions for robustness and impossibility results

## Troubleshooting

### Data Download Issues
If dataset download fails, manually download from: https://archive.ics.uci.edu/dataset/2/adult

Place files in `data/` directory as `adult_train.csv` and `adult_test.csv`

### Memory Issues
For large-scale experiments, reduce dataset size in `data_loader.py` or reduce experiment scope in `main.py`

### Slow Execution
- Reduce `n_thresholds` in `StrategicThresholdClassifier` initialization
- Reduce `agent_max_iterations` in strategic agent
- Use smaller budget values in experiments

## Extensions and Future Work

Possible enhancements:
- [ ] Non-linear classifiers (neural networks)
- [ ] Non-separable cost functions
- [ ] Multi-class strategic classification
- [ ] Temporal strategic behavior (repeated gaming)
- [ ] Fairness-aware strategic classification
- [ ] Real-world deployment case study

## License

This implementation is provided for research and educational purposes.

## Contact

For questions or issues, please refer to the paper or contact the repository maintainer.

---

**Implementation Date**: 2026  
**Python Version**: 3.11+  
**Status**: Complete with all experiments and reports
