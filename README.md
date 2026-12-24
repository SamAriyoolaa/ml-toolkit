# ml-toolkit

Shared helpers for my tabular machine-learning projects: EDA tables and plots, classification metrics,
decision-threshold selection, evaluation plots, and safe JSON/model I/O. These helpers used to be
copied into each of my fraud, churn, house price and loan default projects. They now live here, so
each project keeps only the code specific to its own data.

| Module | What it does |
|---|---|
| `mltoolkit.utils` | seeding, logging, JSON and joblib I/O with clear errors, XGBoost-safe one-hot feature names |
| `mltoolkit.plotting` | figure saving, feature-importance bar charts |
| `mltoolkit.eda` | summary statistics, missing values, IQR outliers, correlated pairs, VIF, mutual information, EDA plots |
| `mltoolkit.classification` | metrics at a threshold, thresholds by F1 / F2 / minimum recall / expected cost, confusion matrices, ROC and PR curves, threshold trade-off, learning curves |

## Install
```bash
pip install "mltoolkit @ git+https://github.com/SamAriyoolaa/ml-toolkit.git@v0.1.0"
pip install "mltoolkit[vif] @ git+https://github.com/SamAriyoolaa/ml-toolkit.git@v0.1.0"   # adds statsmodels for compute_vif
```
Python 3.10 or newer.

## Example
```python
from mltoolkit.classification import choose_threshold, classification_metrics

# out-of-fold scores on the training set -> a threshold that minimises expected cost
threshold = choose_threshold(y_train, oof_proba, ("cost", 10, 141))   # false alarm 10, missed fraud 141
print(classification_metrics(y_test, test_proba, threshold))
```

Other threshold objectives: `"f1"`, `"f2"`, `("min_recall", 0.9)` and `("fixed", 0.5)`.

## Tests
```bash
pip install -e ".[test]"
pytest -q
```
CI runs the tests on Python 3.10 and 3.12 on every push.

## Used by
- [Credit card fraud detection](https://github.com/SamAriyoolaa/credit-card-fraud-detection)
- [Customer churn prediction](https://github.com/SamAriyoolaa/customer-churn-prediction)
- [House price prediction](https://github.com/SamAriyoolaa/house-price-prediction)
- [Loan default prediction](https://github.com/SamAriyoolaa/loan-default-prediction)

## Licence
MIT, see `LICENSE`. Built by [SamAriyoolaa](https://github.com/SamAriyoolaa).
