import json
import tempfile
import unittest
from dataclasses import replace
from itertools import combinations
from pathlib import Path

from rollout_bench.workloads import (
    Scenario, build_workload, load_scenarios, observation_ids,
)


CONFIGS = Path(__file__).resolve().parents[1] / "configs"


def encode(text):
    return list(text.encode("utf-8"))


class WorkloadsTest(unittest.TestCase):
    def setUp(self):
        self.spec = Scenario("test", 3, 2, 2, 137, (8, 24), turns=3, shared_prefix_tokens=49)

    def test_exact_prefix_and_independent_histories(self):
        for shared in (0, 1, 16, 49):
            spec = replace(self.spec, shared_prefix_tokens=shared)
            work = build_workload(spec, 42, encode)
            self.assertEqual(len(work), 6)
            self.assertEqual(len({t.id for t in work}), 6)
            self.assertEqual(len({t.seed for t in work}), 6)
            self.assertTrue(all(len(t.prompt_ids) == 137 for t in work))
            for a, b in combinations(work, 2):
                if a.group_id == b.group_id:
                    self.assertEqual(a.prompt_ids, b.prompt_ids)
                    self.assertIsNot(a.prompt_ids, b.prompt_ids)
                else:
                    self.assertEqual(a.prompt_ids[:shared], b.prompt_ids[:shared])
                    self.assertNotEqual(a.prompt_ids[shared], b.prompt_ids[shared])

    def test_reproducible_and_balanced(self):
        work = build_workload(self.spec, 33, encode)
        self.assertEqual(work, build_workload(self.spec, 33, encode))
        self.assertNotEqual(work[0].prompt_ids, build_workload(self.spec, 34, encode)[0].prompt_ids)
        self.assertEqual(work[0].budgets, (8, 24, 8))
        self.assertEqual(work[1].budgets, (24, 8, 24))
        first = observation_ids(work[0], 1, encode)
        self.assertEqual(first, observation_ids(work[0], 1, encode))
        self.assertIn(b"received", bytes(first))
        self.assertIn(b"sold", bytes(observation_ids(work[0], 2, encode)))
        for turn in (0, 3, 4):
            with self.assertRaises(ValueError):
                observation_ids(work[0], turn, encode)

    def test_shipped_configs_and_context_limits(self):
        for config, limit in [("smoke.json", 768), ("study.json", 2048)]:
            for spec in load_scenarios(CONFIGS / config):
                work = build_workload(spec, 2026, encode)
                self.assertEqual(len(work), spec.groups * spec.samples_per_prompt)
                for t in work:
                    obs = sum(len(observation_ids(t, turn, encode)) for turn in range(1, spec.turns))
                    self.assertLess(len(t.prompt_ids) + sum(t.budgets) + obs, limit)

    def test_study_controls(self):
        cases = {s.name: build_workload(s, 77, encode)
                 for s in load_scenarios(CONFIGS / "study.json")}
        base = cases["baseline_c4"]
        self.assertEqual(base, cases["serial_c1"])
        self.assertEqual(base, cases["burst_c8"])
        self.assertEqual(cases["tool_fast"], cases["tool_slow"])
        mixed = cases["mixed_output"]
        self.assertEqual([t.prompt_ids for t in base], [t.prompt_ids for t in mixed])
        self.assertEqual(sum(t.budgets[0] for t in base), sum(t.budgets[0] for t in mixed))
        self.assertNotEqual(base, mixed)

    def test_invalid_scenarios_and_bad_tokenization(self):
        for changes in (dict(name="../file"), dict(groups=0), dict(samples_per_prompt=False),
                        dict(output_tokens=[]), dict(output_tokens=[-1]), dict(concurrency=7),
                        dict(turns=0), dict(turns=1, tool_wait_ms=100),
                        dict(shared_prefix_tokens=137)):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                replace(self.spec, **changes)
        with self.assertRaisesRegex(ValueError, "BOS"):
            build_workload(self.spec, 0, lambda s: [1] + encode(s))
        with self.assertRaisesRegex(ValueError, "prompt_tokens"):
            build_workload(replace(self.spec, prompt_tokens=51), 0, encode)

    def test_invalid_config(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "config.json"
            item = vars(self.spec)
            for entries in ([], [item, item], [dict(item, typo=2)], [{}]):
                path.write_text(json.dumps({"scenarios": entries}), encoding="utf-8")
                with self.assertRaises(ValueError):
                    load_scenarios(path)


if __name__ == "__main__":
    unittest.main()
