from .BaseEstimator import BaseEstimator
from .Regressor import RegressorMixin

from typing import Self, Any


class LinearRegression(BaseEstimator, RegressorMixin):
    def __init__(self):
        self.W = 0
        self.b = 0

    def fit(self, X: Any, y: Any = None) -> Self:

        return self

    def predict(self, X: Any) -> float:
        return 1.0



if __name__ == "__main__":
    a = LinearRegression()
    print("all fine")
