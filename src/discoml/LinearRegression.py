from .BaseEstimator import BaseEstimator
from .RegressorMixin import RegressorMixin

from typing import Self, Any

import numpy as np


class LinearRegression(BaseEstimator, RegressorMixin):
    def __init__(self, fit_interceipt: bool = True) -> None:
        self.fit_interceipt = fit_interceipt

    def fit(self, x: Any, y: Any = None) -> Self:
        if y is None:
            raise ValueError("Linear regression requires y")

        x = np.asarray(x, dtype=float)
        y = np.asarray(y, dtype=float)

        if x.ndim == 1:
            x = x.reshape(-1, 1)

        if len(x) != len(y):
            raise ValueError("x and y must be the same length")

        if self.fit_interceipt:
            x = np.c_[np.ones(len(x)), x]

        w, *_ = np.linalg.lstsq(x, y)
        print(w)
        if self.fit_interceipt:
            self.interceipt_, self.coef_ = float(w[0]), w[1:]

        else:
            self.interceipt_, self.coef_ = 0.0, w

        return self

    def predict(self, x: Any) -> np.ndarray:
        x = np.asarray(x, dtype=float)

        if x.ndim == 1:
            x = x.reshape(-1, 1)

        return x @ self.coef_ + self.interceipt_


if __name__ == "__main__":
    model = LinearRegression()
    X = np.array([1, 2, 3, 4, 10, 312, 3125])
    Y = 2 * X
    model.fit(X, Y)

    print(model.coef_)
    print(model.interceipt_)

    print(model.predict(X))

    assert model.coef_
    assert model.interceipt_
