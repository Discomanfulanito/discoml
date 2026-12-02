from typing import Literal

import numpy as np
from numpy.typing import ArrayLike


def _is_numeric(a: np.ndarray) -> bool:
    return a.dtype.kind in "biuf"


def _check_targets(
    y_true: ArrayLike,
    y_pred: ArrayLike,
) -> tuple[Literal["binary", "multiclass"], np.ndarray, np.ndarray]:
    """
    Returns
    -------
    (y_type, y_true, y_pred)
    """
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)

    if y_pred.ndim != 1 or y_true.ndim != 1:
        raise ValueError("y_pred and y_true must both be 1-D arrays")

    if not len(y_pred) or not len(y_true):
        raise ValueError("y_pred and y_true must not be empty")

    if len(y_pred) != len(y_true):
        raise ValueError(
            f"y_pred and y_true have mismatching sizes: {y_pred.shape} != {y_true.shape}"
        )

    if _is_numeric(y_true) != _is_numeric(y_pred):
        raise ValueError()

    y_type = "multiclass" if np.union1d(y_true, y_pred).size > 2 else "binary"

    return y_type, y_true, y_pred


def confusion_matrix(
    y_true: ArrayLike,
    y_pred: ArrayLike,
    *,
    labels: ArrayLike | None = None,
    sample_weight: ArrayLike | None = None,
) -> np.ndarray:
    """Count how often each true class was predicted as each class.

    Returns
    -------
    np.ndarray of shape (n_labels, n_labels)
        Entry [i, j] = number of samples with true label labels[i]
        and predicted label labels[j]. Rows are true, columns are predicted.
        dtype is int, or float if sample_weight is given.

    Notes
    -----
    - If labels is None, use the sorted union of the values in y_true and y_pred.
    - If labels is given, its order defines the row/column order, and
      samples whose label is not in labels are ignored.
    """

    _, y_true, y_pred = _check_targets(
        y_true,
        y_pred,
    )

    if labels is None:
        labels = np.union1d(y_true, y_pred)

    if sample_weight is not None:
        sample_weight = np.asarray(sample_weight, dtype=float)
        if sample_weight.shape != y_true.shape:
            raise ValueError("sample_weight must have the same length as y_true")

    labels = np.asarray(labels)

    if len(np.unique(labels)) != len(labels):
        raise ValueError("labels must not contain duplicates")

    mask = np.isin(y_true, labels) & np.isin(y_pred, labels)
    y_true = y_true[mask]
    y_pred = y_pred[mask]
    if sample_weight is not None:
        sample_weight = sample_weight[mask]

    mp = {label: idx for idx, label in enumerate(labels)}
    y_true = np.asarray([mp[y] for y in y_true], dtype=np.intp)
    y_pred = np.asarray([mp[y] for y in y_pred], dtype=np.intp)

    n = len(labels)
    res = np.bincount(y_true * n + y_pred, weights=sample_weight, minlength=n * n)

    res = res.reshape(n, n)

    return res


def accuracy_score(
    y_true: ArrayLike,
    y_pred: ArrayLike,
    *,
    normalize: bool = True,
    sample_weight: ArrayLike | None = None,
) -> float:
    """Fraction of samples predicted correctly.

    Returns
    -------
    float in [0, 1] if normalize=True.
    The (weighted) count of correct predictions if normalize=False.
    """
    y_type, y_true, y_pred = _check_targets(y_true, y_pred)

    correct_mask = y_true == y_pred

    if sample_weight is not None:
        sample_weight = np.asarray(sample_weight, dtype=float)

        if len(sample_weight) != len(correct_mask):
            raise ValueError(
                "Sample weights must be the same length as y_true and y_pred"
            )
    else:
        sample_weight = np.ones_like(correct_mask, dtype=float)

    correct_sum = np.sum(correct_mask * sample_weight)

    if normalize:
        return float(correct_sum / np.sum(sample_weight))

    return float(correct_sum)
