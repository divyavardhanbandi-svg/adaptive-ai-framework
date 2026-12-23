"""Demo: the best strategy changes at step 500; watch the agent adapt."""
import os, random, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from adaptive_ai import AdaptiveAgent, EpsilonGreedy, FunctionStrategy


def main():
    random.seed(42)
    agent = AdaptiveAgent(policy=EpsilonGreedy(0.3, min_epsilon=0.1), learning_rate=0.1)
    for n in ("alpha", "beta", "gamma"):
        agent.add_strategy(FunctionStrategy(n, lambda obs, n=n: n))

    def reward_for(action, step):
        best = "alpha" if step < 500 else "gamma"
        return 1.0 if random.random() < (0.8 if action == best else 0.2) else 0.0

    for step in range(1000):
        action = agent.act(step)
        agent.feedback(reward_for(action, step))
        if step in (499, 999):
            phase = "before shift" if step == 499 else "after shift"
            print(f"\nStep {step + 1} ({phase}) | avg reward (last 100): "
                  f"{agent.memory.avg_reward(100):.2f}")
            print(agent.report())

    agent.save("agent_state.json")
    print("\nState saved to agent_state.json")


if __name__ == "__main__":
    main()
