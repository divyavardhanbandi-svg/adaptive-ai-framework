import os, random, sys, tempfile, unittest
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from adaptive_ai import AdaptiveAgent, EpsilonGreedy, FunctionStrategy, UCB


def make_agent(policy=None):
    agent = AdaptiveAgent(policy=policy)
    for n in ("a", "b"):
        agent.add_strategy(FunctionStrategy(n, lambda obs, n=n: n))
    return agent


class TestAgent(unittest.TestCase):
    def test_no_strategies_raises(self):
        with self.assertRaises(RuntimeError):
            AdaptiveAgent().act(1)

    def test_learns_best_strategy(self):
        random.seed(1)
        agent = make_agent(EpsilonGreedy(0.3, min_epsilon=0.05))
        for _ in range(500):
            agent.feedback(1.0 if agent.act(0) == "a" else 0.0)
        self.assertGreater(agent.stats["a"].value, agent.stats["b"].value)
        self.assertGreater(agent.stats["a"].count, agent.stats["b"].count)

    def test_adapts_to_change(self):
        random.seed(2)
        agent = make_agent(EpsilonGreedy(0.3, min_epsilon=0.1))
        for step in range(1000):
            best = "a" if step < 500 else "b"
            agent.feedback(1.0 if agent.act(0) == best else 0.0)
        self.assertGreater(agent.stats["b"].value, agent.stats["a"].value)

    def test_ucb_tries_all(self):
        agent = make_agent(UCB())
        for _ in range(4):
            agent.act(0); agent.feedback(0.5)
        self.assertTrue(all(s.count > 0 for s in agent.stats.values()))

    def test_save_load(self):
        random.seed(3)
        agent = make_agent()
        for _ in range(50):
            agent.act(0); agent.feedback(1.0)
        path = os.path.join(tempfile.mkdtemp(), "s.json")
        agent.save(path)
        fresh = make_agent()
        fresh.load(path)
        self.assertEqual(fresh.t, agent.t)
        self.assertAlmostEqual(fresh.stats["a"].value, agent.stats["a"].value)


if __name__ == "__main__":
    unittest.main()
