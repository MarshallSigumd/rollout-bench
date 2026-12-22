"""Check the experimental controls and *potential* KV pressure before GPU runs."""

import unittest
from pathlib import Path

from rollout_bench.workloads import build_workload, load_scenarios, observation_ids


CONFIG = Path(__file__).resolve().parents[1] / "configs" / "comparison.json"
BLOCK = 16
CAPACITY = 149 - 1  # One reserved block in the vLLM V1 pool.


def encode(text):
    # Use a byte per ID to stress the length of the English task and tool log.
    return list(text.encode("utf-8"))


def blocks(prompt, budget):
    # The last sampled token is not fed back into this request.
    return (len(prompt) + budget - 1 + BLOCK - 1) // BLOCK


class ComparisonTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.specs = {s.name: s for s in load_scenarios(CONFIG)}
        cls.work = {name: build_workload(s, 42, encode) for name, s in cls.specs.items()}

    def test_matched_work(self):
        self.assertEqual(len(self.specs), 5)
        ref = self.work["uniform_c8"]
        for name, trajectories in self.work.items():
            with self.subTest(case=name):
                self.assertEqual(len(trajectories), 8)
                self.assertEqual(len({tuple(t.prompt_ids) for t in trajectories}), 8)
                self.assertEqual(sum(sum(t.budgets) for t in trajectories), 1024)
                self.assertEqual(self.specs[name].concurrency, 2 if name == "quiet_c2" else 8)
                for t, base in zip(trajectories, ref):
                    self.assertEqual((t.id, t.seed), (base.id, base.seed))
                    self.assertEqual(len(t.prompt_ids), 272)
                    if name != "shared_c8":
                        self.assertEqual(t.prompt_ids, base.prompt_ids)
                    else:
                        self.assertEqual(bytes(t.prompt_ids).splitlines()[-2:],
                                         bytes(base.prompt_ids).splitlines()[-2:])
                    obs = sum(len(observation_ids(t, n, encode)) for n in range(1, len(t.budgets)))
                    self.assertLessEqual(len(t.prompt_ids) + sum(t.budgets) + obs, 2048)
        self.assertEqual(ref, self.work["quiet_c2"])
        self.assertEqual(self.specs["tool_c8"].turns, 2)
        self.assertEqual(self.specs["tool_c8"].tool_wait_ms, 25)
        self.assertTrue(all(sum(t.budgets) == 128 for t in self.work["tool_c8"]))

    def test_controls_and_pressure(self):
        # These are simultaneous reservation bounds, not measured preemption counts.
        uniform = self.work["uniform_c8"]
        costs = [blocks(t.prompt_ids, t.budgets[0]) for t in uniform]
        self.assertEqual(sum(costs[:2]), 50)
        self.assertLess(sum(costs[:2]), CAPACITY)
        self.assertEqual(sum(costs), 200)
        shared = self.work["shared_c8"]
        self.assertEqual(len({tuple(t.prompt_ids[:176]) for t in shared}), 1)
        self.assertEqual(len({t.prompt_ids[176] for t in shared}), 8)
        unique = sum(blocks(t.prompt_ids, t.budgets[0]) for t in shared) - 7 * (176 // BLOCK)
        self.assertEqual(unique, 123)
        self.assertLess(unique, CAPACITY)
        for name in ("uniform_c8", "mixed_c8", "tool_c8"):
            # All 8 independent prompts fit. After 17 more KV positions apiece,
            # they would occupy 8 * 19 blocks before even the shortest finishes.
            calls = self.work[name]
            self.assertEqual(len({t.prompt_ids[0] for t in calls}), 8)
            self.assertLessEqual(sum(blocks(t.prompt_ids, 1) for t in calls), CAPACITY)
            self.assertTrue(all(t.budgets[0] > 18 for t in calls))
            self.assertGreater(sum(blocks(t.prompt_ids, 18) for t in calls), CAPACITY)

    def test_first_wave_has_backfill_candidates(self):
        for name, count, free in (("mixed_c8", 5, 23), ("tool_c8", 6, 22)):
            costs = [blocks(t.prompt_ids, t.budgets[0]) for t in self.work[name]]
            self.assertEqual(CAPACITY - sum(costs[:count]), free)
            self.assertGreater(costs[count], free)
            self.assertLessEqual(costs[count + 1], free)
