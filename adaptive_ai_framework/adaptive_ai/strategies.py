"""Strategies: plug-in behaviours the agent can choose from."""
from abc import ABC, abstractmethod
from typing import Any, Callable, Dict, List


class Strategy(ABC):
    name: str = "base"

    @abstractmethod
    def act(self, observation: Any) -> Any: ...


class FunctionStrategy(Strategy):
    """Wrap any plain function as a Strategy."""

    def __init__(self, name: str, fn: Callable[[Any], Any]):
        self.name, self.fn = name, fn

    def act(self, observation: Any) -> Any:
        return self.fn(observation)


class Registry:
    """Holds available strategies (can be changed at runtime)."""

    def __init__(self):
        self._items: Dict[str, Strategy] = {}

    def register(self, strategy: Strategy) -> None:
        self._items[strategy.name] = strategy

    def unregister(self, name: str) -> None:
        self._items.pop(name, None)

    def names(self) -> List[str]:
        return list(self._items)

    def get(self, name: str) -> Strategy:
        return self._items[name]
