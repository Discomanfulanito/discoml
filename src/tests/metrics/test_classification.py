from discoml.metrics import confusion_matrix, accuracy_score


def test_confusion_matrix():
    assert confusion_matrix([0, 1, 2, 2, 2], [0, 2, 2, 2, 1]).tolist() == [
        [1, 0, 0],
        [0, 0, 1],
        [0, 1, 2],
    ]
    assert confusion_matrix([0, 1], [1, 1], labels=[1, 0]).tolist() == [[1, 0], [1, 0]]
    assert confusion_matrix([0, 1, 2], [0, 1, 2], labels=[0, 1]).tolist() == [
        [1, 0],
        [0, 1],
    ]
    assert confusion_matrix([0, 1], [0, 1], labels=[5]).tolist() == [[0]]
    assert confusion_matrix(["a", "b", "a"], ["a", "a", "a"]).tolist() == [
        [2, 0],
        [1, 0],
    ]
    assert confusion_matrix([0, 1], [0, 1]).dtype.kind == "i"
    print("all good")


def test_accuracy_score():
    assert accuracy_score([0, 1, 1, 0], [0, 1, 0, 0]) == 0.75
    assert accuracy_score([0, 1, 1, 0], [0, 1, 0, 0], normalize=False) == 3

    # weights: only the first sample is correct, but it carries 1 of 4 total weight
    assert accuracy_score([0, 1], [0, 0], sample_weight=[1, 3]) == 0.25
    assert accuracy_score([0, 1], [0, 0], sample_weight=[1, 3], normalize=False) == 1.0

    # integer weights act like duplicated rows
    assert accuracy_score([0, 1], [0, 0], sample_weight=[2, 1]) == accuracy_score(
        [0, 0, 1], [0, 0, 0]
    )
