import numpy as np

from .ClusterMixin import ClusterMixin
from .BaseEstimator import BaseEstimator

from typing import Callable, Self, Any


def _pairwise(
    A: np.ndarray, B: np.ndarray, metric: str | Callable[..., Any] = "euclidean"
):

    if callable(metric):
        return np.asarray([[metric(a, b) for b in B] for a in A], dtype=float)

    # broadcasts each one to make the substraction between all elements
    diff = A[:, None, :] - B[None, :, :]

    match metric:
        case "euclidean":
            return np.sqrt((diff**2).sum(axis=-1))
        case "manhattan":
            return np.abs(diff).sum(axis=-1)
        case _:
            raise ValueError("not a valid metric")


class KMedoids(BaseEstimator, ClusterMixin):
    def __init__(
        self,
        n_clusters: int = 8,
        metric: str | Callable[..., Any] = "euclidean",
        max_iterations: int = 200,
        random_state: int | None = None,
    ):
        self.n_clusters = n_clusters
        self.metric = metric
        self.max_iterations = max_iterations
        self.random_state = random_state

    @staticmethod
    def _as_2d(x: Any) -> Any:
        x = np.asarray(x, dtype=float)
        return x.reshape(-1, 1) if x.ndim == 1 else x

    def _init_medoids(self, D, rng: np.random.Generator) -> np.ndarray:
        n = len(D)

        medoids = [int(rng.integers(n))]
        min_d = D[:, medoids[0]].copy()

        for _ in range(self.n_clusters - 1):
            total = min_d.sum()

            if total > 0:
                nxt = int(rng.choice(n, p=min_d / total))

            else:
                nxt = int(rng.choice(np.setdiff1d(np.arange(n), medoids)))

            medoids.append(nxt)
            min_d = np.minimum(min_d, D[:, nxt])

        return np.array(medoids)

    @staticmethod
    def _assign(D, medoids: np.ndarray) -> np.ndarray:
        labels = D[:, medoids].argmin(axis=1)
        labels[medoids] = np.arange(len(medoids))

        return labels

    def fit(self, x: Any, y: Any = None) -> Self:
        x = self._as_2d(x)

        if len(x) < self.n_clusters:
            raise ValueError("n_clusters should be between 1 and n")

        rng = np.random.default_rng(self.random_state)

        D = _pairwise(x, x, metric=self.metric)
        medoids = self._init_medoids(D, rng)

        n_iter = 0
        for n_iter in range(self.max_iterations):
            labels = self._assign(D, medoids)
            new_medoids = medoids.copy()

            for c in range(self.n_clusters):
                members = np.flatnonzero(labels == c)

                costs = D[np.ix_(members, members)].sum(axis=1)
                new_medoids[c] = members[costs.argmin()]
            if np.array_equal(new_medoids, medoids):
                break
            medoids = new_medoids

        self.labels_ = self._assign(D, medoids)
        self.n_iter_ = n_iter
        self.medoid_indices_ = medoids
        self.cluster_centers_ = x[medoids]
        self.inertia_ = float(D[np.arange(len(x)), medoids[self.labels_]].sum())
        return self

    def predict(self, x: Any, y) -> np.ndarray:
        if not hasattr(self, "cluster_centers_"):
            raise RuntimeError("This KMedoids has not fitted yet.")
        x = self._as_2d(x)
        return _pairwise(x, self.cluster_centers_, self.metric).argmin(axis=1)
