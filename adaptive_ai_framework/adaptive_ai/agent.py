"""The adaptive agent: choose -> act -> feedback -> learn."""
import json
from typing import Any, Dict, Optional

from .memory import Experience, Memory
from .policies import EpsilonGreedy, Policy, Stats
from .strategies import Registry, Strategy


class AdaptiveAgent:
    def __init__(self, policy: Optional[Policy] = None,
                 learning_rate: float = 0.1, memory_size: int = 1000):
        self.registry = Registry()
        self.policy = policy or EpsilonGreedy()
        self.lr = learning_rate  # constant step -> keeps adapting to change
        self.memory = Memory(memory_size)
        self.stats: Dict[str, Stats] = {}
        self.t = 0
        self._last: Optional[Experience] = None

    def add_strategy(self, strategy: Strategy) -> None:
        self.registry.register(strategy)
        self.stats.setdefault(strategy.name, Stats())

    def remove_strategy(self, name: str) -> None:
        self.registry.unregister(name)
        self.stats.pop(name, None)

    def act(self, observation: Any) -> Any:
        if not self.stats:
            raise RuntimeError("No strategies registered.")
        self.t += 1
        name = self.policy.select(self.stats, self.t)
        action = self.registry.get(name).act(observation)
        self._last = Experience(observation, name, action, 0.0)
        return action

    def feedback(self, reward: float) -> None:
        if self._last is None:
            return
        s = self.stats[self._last.strategy]
        s.count += 1
        s.value += self.lr * (reward - s.value)
        self._last.reward = reward
        self.memory.add(self._last)
        self._last = None

    def save(self, path: str) -> None:
        data = {"t": self.t, "stats": {k: vars(v) for k, v in self.stats.items()}}
        with open(path, "w") as f:
            json.dump(data, f, indent=2)

    def load(self, path: str) -> None:
        with open(path) as f:
            data = json.load(f)
        self.t = data["t"]
        for k, v in data["stats"].items():
            if k in self.stats:
                self.stats[k] = Stats(**v)

    def report(self) -> str:
        return "\n".join(
            f"  {k:<10} value={s.value:6.3f}  used={s.count}"
            for k, s in self.stats.items()
        )
