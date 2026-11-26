from abc import ABC, abstractmethod
from typing import Self, Any


class Regressor:
    @abstractmethod
    def score(self, X, y) -> float: ...
