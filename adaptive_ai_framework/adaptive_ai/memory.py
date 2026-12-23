"""Bounded experience memory."""
from collections import deque
from dataclasses import dataclass
from typing import Any, Deque, List


@dataclass
class Experience:
    observation: Any
    strategy: str
    action: Any
    reward: float


class Memory:
    def __init__(self, capacity: int = 1000):
        self.buffer: Deque[Experience] = deque(maxlen=capacity)

    def add(self, exp: Experience) -> None:
        self.buffer.append(exp)

    def recent(self, n: int = 10) -> List[Experience]:
        return list(self.buffer)[-n:]

    def avg_reward(self, n: int = 100) -> float:
        items = self.recent(n)
        return sum(e.reward for e in items) / len(items) if items else 0.0

    def __len__(self) -> int:
        return len(self.buffer)
