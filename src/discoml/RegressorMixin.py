from abc import ABC, abstractmethod
from typing import Any

import numpy as np


class RegressorMixin(ABC):
    @abstractmethod
    def predict(self, x: Any) -> np.ndarray: ...

    def score(self, X, y) -> float:
        y = np.asarray(y, dtype=float)
        y_hat = np.asarray(self.predict(X), dtype=float)

        ss_pred = ((y - y_hat) ** 2).sum()
        ss_tot = ((y - y.mean()) ** 2).sum()

        if ss_tot == 0:
            return 1.0 if ss_pred == 0.0 else 0.0
        return 1 - ss_pred / ss_tot


if __name__ == "__main__":
    print("hi from RegressorMixin.py")
