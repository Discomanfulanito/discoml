"""
Quick summary:
    - AUC-ROC: FPR (x-axis) vs TPR (y-axis)
    - Sensitivity: TPR = TP/ (TP + FN)
    - Specificity: 1 - FPR = TN / (TN+FP)

p   |   FPR |    TRP|    Specificity|
0.8 |   0   |    0.4|   1.0
0.6 |   0.2 |    0.8|   0.8
0.5 |   0.3 |    0.9|   0.7
0.35|   0.6 |    1.0|   0.4
0.2 |   0.8 |    1.0|   0.2

"""

import numpy as np
from numpy.typing import ArrayLike


def roc_curve(
    y_true: ArrayLike,
    y_score: ArrayLike,
    *,
    pos_label=None,
    sample_weight: ArrayLike | None = None,
    drop_intermediate: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute Receiver operating characteristic (ROC).

    Note: Support beyond :term:`binary` classification tasks, via one-vs-rest or
    one-vs-one, is not implemented.

    Read more in the :ref:`User Guide <roc_metrics>`.

    Parameters
    ----------
    y_true : array-like of shape (n_samples,)
        True binary labels. If labels are not either {-1, 1} or {0, 1}, then
        pos_label should be explicitly given.

    y_score : array-like of shape (n_samples,)
        Target scores, can either be probability estimates of the positive
        class or non-thresholded decision values (as returned by
        :term:`decision_function` on some classifiers).
        For :term:`decision_function` scores, values greater than or equal to
        zero should indicate the positive class.

    pos_label : int, float, bool or str, default=None
        The label of the positive class.
        When ``pos_label=None``, if `y_true` is in {-1, 1} or {0, 1},
        ``pos_label`` is set to 1, otherwise an error will be raised.

    sample_weight : array-like of shape (n_samples,), default=None
        Sample weights.

    drop_intermediate : bool, default=True
        Whether to drop thresholds where the resulting point is collinear with
        its neighbors in ROC space. This has no effect on the ROC AUC or visual
        shape of the curve, but reduces the number of plotted points.

    Returns
    -------
    fpr : ndarray of shape (>2,)
        Increasing false positive rates such that element `i` is the false
        positive rate of predictions with score >= `thresholds[i]`.

    tpr : ndarray of shape (>2,)
        Increasing true positive rates such that element `i` is the true
        positive rate of predictions with score >= `thresholds[i]`.

    thresholds : ndarray of shape (n_thresholds,)
        Decreasing thresholds on the decision function used to compute
        fpr and tpr. The first threshold is set to `np.inf`.

    """

    if pos_label is None:
        pos_label = 1

    if len(np.unique(y_true)) == 1:
        raise ValueError()

    # thresholds = np.linspace(1.0, 0.0, n_thresholds)
    thresholds = np.unique(y_score)
    thresholds = np.sort(thresholds, descending=True)
    thresholds = np.insert(thresholds, 0, np.inf)

    y_score = np.array(y_score)
    y_true = np.array(y_true)

    # broadcast mask operation
    p_mask = y_score[:, None] >= thresholds[None, :]

    if sample_weight is not None:
        sample_weight = np.array(sample_weight)
    else:
        sample_weight = np.ones_like(y_true)

    p_mask = sample_weight[:, None] * p_mask

    tp = np.sum((p_mask == 1) & (y_true[:, None] == pos_label), axis=0)
    fp = np.sum((p_mask == 1) & (y_true[:, None] != pos_label), axis=0)
    fn = np.sum((p_mask == 0) & (y_true[:, None] == pos_label), axis=0)
    tn = np.sum((p_mask == 0) & (y_true[:, None] != pos_label), axis=0)

    pos_total = tp + fn
    neg_total = fp + tn

    tpr = np.divide(
        tp, pos_total, out=np.zeros_like(tp, dtype=float), where=pos_total > 0
    )
    fpr = np.divide(
        fp, neg_total, out=np.zeros_like(fp, dtype=float), where=neg_total > 0
    )

    return fpr, tpr, thresholds
