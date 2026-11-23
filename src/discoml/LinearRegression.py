from .BaseEstimator import BaseEstimator
from .Regressor import Regressor

from typing import Self, Any

class LinearRegression(BaseEstimator, Regressor):
    def __init__(self):
        self.W = 0
        self.b = 0

    def get_params(self) -> dict[str, Any]:
        return {"aa": 1}

    def set_params(self, **params: Any) -> Self:

        return self

    def fit(self, X: Any, y: Any = None):

        return 1.0

    def score(self):
        return 2.0

if __name__ == "__main__":
    a = LinearRegression()
    print("all fine")
