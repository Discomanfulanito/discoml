from discoml.metrics import roc_curve


def test_nothing():
    import numpy as np

    y = np.array([0, 0, 1, 1])
    scores = np.array([0.1, 0.4, 0.35, 0.8])
    fpr, tpr, thresholds = roc_curve(y, scores)
    assert np.allclose(fpr, np.array([0.0, 0.0, 0.5, 0.5, 1.0]))
    assert np.allclose(tpr, np.array([0.0, 0.5, 0.5, 1.0, 1.0]))

    assert np.allclose(thresholds, np.array([np.inf, 0.8, 0.4, 0.35, 0.1]))
