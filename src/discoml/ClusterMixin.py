from abc import ABC, abstractmethod
from typing import Any, Self

import numpy as np


class ClusterMixin(ABC):
    labels_: np.ndarray

    @abstractmethod
    def fit(self, x: Any, y: Any = None) -> Self: ...

    def fit_predict(self, x: Any, y: Any = None) -> np.ndarray:
        self.fit(x)
        return self.labels_
