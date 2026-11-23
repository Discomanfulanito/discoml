from abc import ABC, abstractmethod
from typing import Self, Any


class BaseEstimator(ABC):
    @abstractmethod
    def get_params(self) -> dict[str, Any]: ...

    @abstractmethod
    def set_params(self, **params: Any) -> Self: ...

    @abstractmethod
    def fit(self, X: Any, y: Any = None) -> Self: ...
