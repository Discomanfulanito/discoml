import numpy as np
import pytest

from discoml.metrics import roc_curve


def test_textbook_example():
    fpr, tpr, th = roc_curve([0, 0, 1, 1], [0.1, 0.4, 0.35, 0.8])
    np.testing.assert_allclose(th, [np.inf, 0.8, 0.4, 0.35, 0.1])
    np.testing.assert_allclose(fpr, [0, 0, 0.5, 0.5, 1])
    np.testing.assert_allclose(tpr, [0, 0.5, 0.5, 1, 1])


def test_perfect_ranking():
    fpr, tpr, _ = roc_curve([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9])
    np.testing.assert_allclose(fpr, [0, 0, 0, 0.5, 1])
    np.testing.assert_allclose(tpr, [0, 0.5, 1, 1, 1])


def test_inverted_ranking():
    fpr, tpr, _ = roc_curve([0, 0, 1, 1], [0.9, 0.8, 0.2, 0.1])
    np.testing.assert_allclose(fpr, [0, 0.5, 1, 1, 1])
    np.testing.assert_allclose(tpr, [0, 0, 0, 0.5, 1])


def test_tied_scores_produce_a_single_point():
    # identical scores can't be separated, so the curve jumps straight to (1, 1)
    fpr, tpr, th = roc_curve([0, 1], [0.5, 0.5])
    np.testing.assert_allclose(th, [np.inf, 0.5])
    np.testing.assert_allclose(fpr, [0, 1])
    np.testing.assert_allclose(tpr, [0, 1])


def test_returns_fpr_first_then_tpr():
    # the textbook example has fpr != tpr, so a swapped return order is caught
    fpr, tpr, _ = roc_curve([0, 0, 1, 1], [0.1, 0.4, 0.35, 0.8])
    assert fpr[1] == 0 and tpr[1] == 0.5


def test_curve_invariants():
    rng = np.random.default_rng(0)
    y_true = rng.integers(0, 2, 200)
    y_score = rng.random(200)
    fpr, tpr, th = roc_curve(y_true, y_score)

    assert len(fpr) == len(tpr) == len(th)
    assert (fpr[0], tpr[0]) == (0, 0)  # nothing predicted positive
    assert (fpr[-1], tpr[-1]) == (1, 1)  # everything predicted positive
    assert th[0] == np.inf
    assert np.all(np.diff(th[1:]) < 0)  # strictly decreasing, no duplicates
    assert np.all(np.diff(fpr) >= 0)  # both rates never decrease
    assert np.all(np.diff(tpr) >= 0)
    assert np.all((0 <= fpr) & (fpr <= 1) & (0 <= tpr) & (tpr <= 1))


def test_number_of_thresholds_is_distinct_scores_plus_one():
    y_score = [0.1, 0.1, 0.4, 0.4, 0.8, 0.8]
    _, _, th = roc_curve([0, 1, 0, 1, 0, 1], y_score)
    assert len(th) == len(set(y_score)) + 1


@pytest.mark.parametrize("seed", range(5))
def test_invariant_to_sample_order(seed):
    rng = np.random.default_rng(seed)
    y_true = rng.integers(0, 2, 50)
    y_score = rng.random(50)
    perm = rng.permutation(50)

    a = roc_curve(y_true, y_score)
    b = roc_curve(y_true[perm], y_score[perm])
    for x, y in zip(a, b):
        np.testing.assert_allclose(x, y)


def test_accepts_plain_lists_and_arrays():
    a = roc_curve([0, 0, 1, 1], [0.1, 0.4, 0.35, 0.8])
    b = roc_curve(np.array([0, 0, 1, 1]), np.array([0.1, 0.4, 0.35, 0.8]))
    for x, y in zip(a, b):
        np.testing.assert_allclose(x, y)


@pytest.mark.parametrize("y_true", [[0, 0, 0], [1, 1, 1]])
def test_single_class_raises(y_true):
    # ROC is undefined without both classes (division by zero otherwise)
    with pytest.raises(ValueError):
        roc_curve(y_true, [0.1, 0.5, 0.9])


def test_length_mismatch_raises():
    with pytest.raises(ValueError):
        roc_curve([0, 1, 1], [0.1, 0.9])


@pytest.mark.parametrize("seed", range(5))
def test_matches_sklearn(seed):
    sk = pytest.importorskip("sklearn.metrics")
    rng = np.random.default_rng(seed)
    y_true = rng.integers(0, 2, 100)
    y_score = rng.integers(0, 20, 100) / 20  # integer-based scores force ties

    ours = roc_curve(y_true, y_score)
    theirs = sk.roc_curve(y_true, y_score, drop_intermediate=False)
    for x, y in zip(ours, theirs):
        np.testing.assert_allclose(x, y)
