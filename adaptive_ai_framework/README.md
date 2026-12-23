# Adaptive AI Framework

A simple, dependency-free Python base for agents that **adapt from feedback**.

The agent holds several interchangeable strategies, picks one with a policy
(epsilon-greedy or UCB), receives a reward, and updates its beliefs. A constant
learning rate lets it keep adapting when the environment changes.

## Structure
```
adaptive_ai/
  strategies.py   Strategy, FunctionStrategy, Registry
  memory.py       Experience, Memory
  policies.py     Stats, EpsilonGreedy, UCB
  agent.py        AdaptiveAgent (act, feedback, save, load)
examples/demo.py  Non-stationary environment demo
tests/            Unit tests
```

## Run
```
python examples/demo.py
python -m unittest discover tests
```

## Usage
```python
from adaptive_ai import AdaptiveAgent, FunctionStrategy, UCB

agent = AdaptiveAgent(policy=UCB())
agent.add_strategy(FunctionStrategy("upper", lambda x: x.upper()))
agent.add_strategy(FunctionStrategy("lower", lambda x: x.lower()))

action = agent.act("Hello")
agent.feedback(1.0)      # reward from user/environment
agent.save("state.json")
```

## Extend
- Subclass `Strategy` to add behaviours (rules, ML models, API calls).
- Subclass `Policy` to add selection algorithms (e.g. Thompson sampling).
