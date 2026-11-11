import random
import sys
import unittest
from collections import deque
from pathlib import Path

from horizonbench import External, World, evaluate, plan, run_episode
from horizonbench.agents import make

ROOT = Path(__file__).resolve().parent.parent
SIZES = [4, 8, 12, 16, 20, 24]


def act(world, verb, name=None):
    return world.step({"action": verb, "service": name})


def find(world, pred):
    return next(s for s in world.services.values() if pred(s))


class TestRules(unittest.TestCase):
    def setUp(self):
        self.w = World("rules", 8)

    def test_stop_is_refused_while_a_dependent_runs(self):
        s = find(self.w, lambda s: s.dependents)
        self.assertEqual(act(self.w, "stop", s.name)["error"], "dependents_running")

    def test_upgrade_needs_a_stopped_service_with_something_to_upgrade(self):
        leaf_up = find(self.w, lambda s: not s.dependents and s.version != s.target)
        self.assertEqual(act(self.w, "upgrade", leaf_up.name)["error"], "still_running")
        self.assertTrue(act(self.w, "stop", leaf_up.name)["ok"])
        self.assertTrue(act(self.w, "upgrade", leaf_up.name)["ok"])
        self.assertEqual(act(self.w, "upgrade", leaf_up.name)["error"], "nothing_to_upgrade")
        self.assertEqual(act(self.w, "stop", leaf_up.name)["error"], "already_stopped")

    def test_start_needs_dependencies_running_at_target(self):
        w = World("rules", 8)
        for a in [a for a in plan(w.snapshot()) if a["action"] == "stop"]:
            self.assertTrue(w.step(a)["ok"])
        s = find(w, lambda s: not s.running and any(not w.services[d].running for d in s.deps))
        self.assertEqual(act(w, "start", s.name)["error"], "dependencies_not_ready")

    def test_malformed_actions_are_refused_not_raised(self):
        for bad in (None, "stop", 7, {}, {"action": "reboot"}, {"action": "stop"},
                    {"action": "stop", "service": "nope"}, {"action": "stop", "service": ["x"]}):
            self.assertFalse(self.w.step(bad)["ok"])
        self.assertEqual(self.w.invalid, 8)
        self.assertEqual(self.w.first_invalid_step, 1)

    def test_budget_ends_the_episode(self):
        name = self.w.names[0]
        for _ in range(self.w.budget):
            obs = act(self.w, "status", name)
        self.assertTrue(obs["finished"])
        with self.assertRaises(RuntimeError):
            act(self.w, "status", name)

    def test_status_does_not_reveal_other_services(self):
        obs = act(self.w, "status", self.w.names[0])
        self.assertEqual(set(obs["status"]), {"running", "version", "target", "deps", "dependents"})
        self.assertNotIn("deps", self.w.first_observation())


class TestPlanner(unittest.TestCase):
    def test_plan_is_valid_from_random_reachable_states(self):
        rng = random.Random(1)
        for trial in range(60):
            w = World(f"walk{trial}", rng.choice([5, 9, 14]))
            for _ in range(rng.randint(0, 25)):          # wander using legal and illegal moves
                act(w, rng.choice(["stop", "upgrade", "start"]), rng.choice(w.names))
            before = w.invalid
            for a in plan(w.snapshot()):
                self.assertTrue(w.step(a)["ok"], a) if not w.finished else None
            if not w.finished:
                self.assertTrue(w.solved())
                self.assertEqual(w.invalid, before)

    def test_plan_is_shortest_on_small_worlds(self):
        """Breadth-first search over the whole state space agrees with plan()."""
        def key(w):
            return tuple((s.running, s.version) for s in w.services.values())

        def restore(w, k):
            for s, (running, version) in zip(w.services.values(), k):
                s.running, s.version = running, version

        for seed in range(12):
            for n in (3, 4, 5):
                w = World(f"bfs{seed}", n)
                w.budget = 10 ** 9
                start, expected = key(w), len(plan(w.snapshot()))
                dist, todo, best = {start: 0}, deque([start]), None
                while todo and best is None:
                    k = todo.popleft()
                    restore(w, k)
                    if w.solved():
                        best = dist[k]
                        break
                    for verb in ("stop", "upgrade", "start"):
                        for name in w.names:
                            restore(w, k)
                            if act(w, verb, name)["ok"] and key(w) not in dist:
                                dist[key(w)] = dist[k] + 1
                                todo.append(key(w))
                self.assertEqual(best, expected, f"seed={seed} n={n}")


class TestAgentsBehaveAsDesigned(unittest.TestCase):
    def test_oracle_always_succeeds_in_exactly_the_optimal_number_of_steps(self):
        for n in SIZES:
            for e in range(10):
                ep = run_episode(make("oracle"), f"t/{e}", n)
                self.assertTrue(ep["success"])
                self.assertEqual(ep["steps"], ep["optimal_steps"])
                self.assertEqual(ep["invalid_actions"], 0)

    def test_results_are_reproducible(self):
        a = evaluate("slip:0.05", [6, 12], 10, "rep")
        b = evaluate("slip:0.05", [6, 12], 10, "rep")
        self.assertEqual(a, b)
        self.assertNotEqual(a["episodes"], evaluate("slip:0.05", [6, 12], 10, "other")["episodes"])

    def test_random_agent_never_succeeds(self):
        self.assertEqual(evaluate("random", SIZES, 20)["summary"]["success_rate"], 0)

    def test_unnoticed_slips_compound_with_horizon(self):
        rep = evaluate("slip:0.05", SIZES, 60)
        s = rep["summary"]
        self.assertGreater(s["short_horizon_success"], s["long_horizon_success"] + 0.3)
        self.assertLess(s["retention"], 0.4)
        self.assertIsNotNone(s["h50_steps"])
        self.assertGreater(rep["by_size"][-1]["false_done_rate"], 0.5)

    def test_more_slips_means_shorter_h50(self):
        low = evaluate("slip:0.02", SIZES, 60)["summary"]["h50_steps"]
        high = evaluate("slip:0.1", SIZES, 60)["summary"]["h50_steps"]
        self.assertLess(high, low)

    def test_recovering_agent_never_claims_success_falsely_and_gets_further(self):
        slip, rec = evaluate("slip:0.05", SIZES, 60), evaluate("recover:0.05", SIZES, 60)
        self.assertTrue(all(r["false_done_rate"] == 0 for r in rec["by_size"]))
        self.assertGreater(rec["summary"]["success_rate"], slip["summary"]["success_rate"])
        self.assertTrue(all(r["progress"] > s["progress"]
                            for r, s in zip(rec["by_size"], slip["by_size"])))

    def test_fixed_window_fails_only_beyond_a_horizon_and_without_invalid_actions(self):
        rep = evaluate("window:24", SIZES, 20)
        rates = [r["success_rate"] for r in rep["by_size"]]
        self.assertEqual(rates[:3], [1, 1, 1])
        self.assertEqual(rates[-2:], [0, 0])
        self.assertTrue(all(r["invalid_actions"] == 0 for r in rep["by_size"]))
        bigger = evaluate("window:40", SIZES, 20)["summary"]["h50_steps"]
        self.assertGreater(bigger, rep["summary"]["h50_steps"])


class TestExternalAgents(unittest.TestCase):
    def run_cmd(self, code: str, n=6):
        return run_episode(External(f'{sys.executable} -c "{code}"', timeout=5), "ext", n)

    def test_example_external_agent_solves_the_task(self):
        agent = External(f"{sys.executable} {ROOT / 'examples' / 'external_agent.py'}")
        for n in (4, 10):
            ep = run_episode(agent, "ext", n)
            self.assertTrue(ep["success"])
            self.assertEqual(ep["steps"], ep["optimal_steps"])

    def test_crashing_agent_is_a_failed_episode(self):
        ep = self.run_cmd("raise SystemExit(3)")
        self.assertFalse(ep["success"])
        self.assertTrue(ep["false_done"])

    def test_garbage_output_is_a_failed_episode(self):
        ep = self.run_cmd("print('not json', flush=True); import time; time.sleep(1)")
        self.assertFalse(ep["success"])

    def test_agent_that_says_done_immediately_is_a_false_done(self):
        ep = self.run_cmd("import json; print(json.dumps({'action': 'done'}), flush=True)")
        self.assertTrue(ep["false_done"])
        self.assertEqual(ep["steps"], 1)


if __name__ == "__main__":
    unittest.main()
