# discoML

Machine learning algorithms implemented from scratch with NumPy, following scikit-learn's API.

This is a learning project. The code favors readability over speed, and the goal is to understand how scikit-learn is put together by rebuilding it piece by piece. It is **not** a drop-in replacement for scikit-learn, and only a small part of the library is covered so far.

## Example

```python
from discoml.LinearRegression import LinearRegression
from discoml.KMedoids import KMedoids

# Regression
model = LinearRegression().fit([[1], [2], [3], [4]], [3, 5, 7, 9])
model.predict([[5]])          # array([11.])
model.score([[1], [2], [3], [4]], [3, 5, 7, 9])   # R² = 1.0

# Clustering
X = [[1, 1], [1.2, 0.8], [10, 10], [10.2, 9.8]]
km = KMedoids(n_clusters=2, random_seed=0)
labels = km.fit_predict(X)
km.cluster_centers_           # the medoids: actual rows of X
```

Adjust the import paths above to match your package layout.

## Status

| Area | Implemented | Planned |
|---|---|---|
| Base classes | `BaseEstimator`, `RegressorMixin`, `ClusterMixin` | `ClassifierMixin`, `TransformerMixin`, `clone` |
| Linear models | `LinearRegression` | `LogisticRegression`, `Ridge` |
| Clustering | `KMedoids` | `KMeans`, `DBSCAN` |
| Metrics (classification) | `confusion_matrix`, `accuracy_score` | precision, recall, F1, `classification_report` |
| Metrics (ranking) | `roc_curve` (in progress) | `auc`, `roc_auc_score`, `precision_recall_curve` |
| Preprocessing | | `StandardScaler`, `MinMaxScaler` |
| Composition | | `Pipeline` |
| Model selection | | `train_test_split`, `KFold`, `GridSearchCV` |

## Design

The package follows scikit-learn's conventions:

- **Estimators** store only hyperparameters in `__init__`, under attributes with the same names as the arguments.
- **`fit(X, y)`** learns from data and returns `self`, so calls can be chained.
- **Learned attributes** end in an underscore (`coef_`, `labels_`, `cluster_centers_`).
- **`get_params()` / `set_params()`** work by inspecting the `__init__` signature, including nested parameters with the `step__param` syntax. This is what makes cloning, pipelines and grid search possible.
- **Mixins** (`RegressorMixin`, `ClusterMixin`, ...) supply the shared behavior of each estimator type, such as `score` or `fit_predict`, so each model only implements `fit` and `predict`.
- **Metrics** are plain functions with the signature `metric(y_true, y_pred)` and support `sample_weight`.

Inputs are NumPy-compatible arrays: `X` has shape `(n_samples, n_features)` and `y` has shape `(n_samples,)`.

## Installation

```bash
git clone https://github.com/discomanfulanito/discoML.git
cd discoML
pip install -e .
```

Requires Python 3.11+ and NumPy.

## Running the tests

```bash
pip install pytest
pytest
```

Some tests compare results against scikit-learn when it is installed, and are skipped otherwise.

## Roadmap

1. Finish the classification metrics (precision, recall, F1 with the `average` and `zero_division` options).
2. Complete the ranking metrics (`auc`, `roc_auc_score`) and add threshold selection.
3. Add the remaining mixins, `clone` and input validation helpers (`check_array`, `check_is_fitted`).
4. Add preprocessing, `Pipeline` and model selection.
5. Add a small `check_estimator` that verifies every estimator follows the API contract.

## Acknowledgements

The API design and some of the documentation are modeled on [scikit-learn](https://scikit-learn.org), which is released under the BSD 3-Clause license. This project is not affiliated with scikit-learn.

## License

Add a license of your choice (MIT is a common default for projects like this) and keep the scikit-learn attribution above if you reuse any of its documentation text.
