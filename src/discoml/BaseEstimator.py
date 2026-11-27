import inspect
from abc import ABC, abstractmethod
from typing import Self, Any


class BaseEstimator(ABC):
    @classmethod
    def _get_param_names(cls) -> list[str]:
        init = cls.__init__

        if init is object.__init__:
            return []

        sig = inspect.signature(init)

        params = [
            p.name
            for p in sig.parameters.values()
            if p.name != "self" and p.kind != p.VAR_KEYWORD
        ]
        return params

    def get_params(self, deep: bool = True) -> dict[str, Any]:
        out = {}

        for p in self._get_param_names():
            value = getattr(self, p)

            if deep and hasattr(value, "get_params") and not isinstance(value, type):
                for sub_k, sub_v in value.get_params().items():
                    out[f"{p}__{sub_k}"] = sub_v

            out[p] = value
        return out

    def set_params(self, **params: Any) -> Self: ...

    @abstractmethod
    def fit(self, X: Any, y: Any = None) -> Self: ...
