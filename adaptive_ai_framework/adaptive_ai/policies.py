"""Selection policies: how the agent chooses a strategy."""
import math
import random
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Dict


@dataclass
class Stats:
    value: float = 0.0  # running reward estimate
    count: int = 0      # times chosen


class Policy(ABC):
    @abstractmethod
    def select(self, stats: Dict[str, Stats], t: int) -> str: ...


class EpsilonGreedy(Policy):
    """Mostly exploit the best strategy, sometimes explore (epsilon decays)."""

    def __init__(self, epsilon=0.3, decay=0.995, min_epsilon=0.05):
        self.epsilon, self.decay, self.min_epsilon = epsilon, decay, min_epsilon

    def select(self, stats, t):
        eps = self.epsilon
        self.epsilon = max(self.min_epsilon, self.epsilon * self.decay)
        if random.random() < eps:
            return random.choice(list(stats))
        return max(stats, key=lambda k: stats[k].value)


class UCB(Policy):
    """Upper-confidence-bound: balances value and uncertainty."""

    def __init__(self, c: float = 1.0):
        self.c = c

    def select(self, stats, t):
        for name, s in stats.items():
            if s.count == 0:
                return name
        return max(
            stats,
            key=lambda k: stats[k].value
            + self.c * math.sqrt(math.log(t + 1) / stats[k].count),
        )
