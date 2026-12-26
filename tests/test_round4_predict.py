"""Checks for the offline, future-blind reservation experiment."""

import unittest

from rollout_bench.round4_predict import (
    METHODS, ROOT, _decisions, _inputs, _queues, _shortages, blocks, check_core,
    encoded, forecast, tables,
)


class ForecastTests(unittest.TestCase):
    def test_quantiles_and_cold_start(self):
        for method in METHODS:
            self.assertEqual(forecast([], 256, method), 256)
        self.assertEqual(forecast([256, 89], 256, "p50"), 173)
        self.assertEqual(forecast([3, 1, 2], 12, "p75"), 3)
        self.assertEqual(forecast([1], 4, "p95"), 1)
        with self.assertRaises(ValueError):
            forecast([17], 16, "p75")
        with self.assertRaises(ValueError):
            forecast([1], 16, "actual")

    def test_first_block_crossing_uses_same_step(self):
        self.assertEqual(blocks(16, 1), 1)
        self.assertEqual(blocks(16, 2), 2)
        steps = [dict(step=i, tasks=[[1, a, b]], free=c) for i, (a, b, c) in
                 enumerate(((0, 16, 7), (16, 1, 6), (17, 3, 12)))]
        self.assertEqual(_shortages(steps, {1: 1}), {1: (1, 6)})
        self.assertFalse(_shortages(steps, {1: 2}))

    def test_candidate_visibility_and_order(self):
        plan = [{"id": x} for x in "abdc"]
        calls = [dict(trajectory=x, turn=1, seed=i, end_s=i+1) for i, x in enumerate("abcd")]
        calls += [dict(trajectory="a", turn=2, seed=4), dict(trajectory="b", turn=2, seed=5)]
        dec = [dict(chosen=x, turn=1) for x in "ab"]
        dec += [dict(chosen=None, active=["b"], ns=100, cost_ns=1, waiting=n) for n in [2, 3]]
        q = list(_queues(dict(requests=calls, trace=dict(decisions=dec)), plan))
        self.assertEqual(q, [(99, [1], [3, 2]), (99, [1], [4, 3, 2])])

    def test_future_progress_cannot_change_admission(self):
        plan = [dict(id=x) for x in "ab"]
        calls = [dict(trajectory=x, turn=1, seed=i) for i, x in enumerate("ab")]
        dec = [dict(chosen="a", turn=1),
               dict(chosen=None, active=["a"], ns=20, cost_ns=1, waiting=1)]
        raw = dict(requests=calls, trace=dict(decisions=dec))
        prompts = {0: [1], 1: [2]}
        costs = dict(actual={0: 3, 1: 2}, cap={0: 3, 1: 3}, p50={0: 1, 1: 2})

        def probe(at):
            steps = [dict(ns=at, tasks=[[0, 32, 1]])]
            return list(_decisions(raw, plan, steps, prompts, 4, costs, {}))[-1]

        self.assertEqual(probe(21)["fits"], 1)
        self.assertEqual(probe(21)["conflict"], 1)
        self.assertEqual(probe(19)["fits"], 1)
        self.assertEqual(probe(18)["fits"], 0)

    def test_changes_to_frozen_prompts_and_model_are_rejected(self):
        meta, plans = _inputs(ROOT / "round3" / "qwen-core")
        case = next(c for c in meta["cases"] if c["name"] == "four")
        plan = plans["four"]
        self.assertEqual(len(check_core(meta, case, plan)), 64)
        with self.assertRaises(ValueError):
            check_core(dict(meta, model_revision="invalid"), case, plan)
        for row in plan:
            row["prompt_ids"][0] += 1
        with self.assertRaises(ValueError):
            check_core(meta, case, plan)

    def test_archived_results(self):
        result = tables()
        self.assertEqual(len(result["core"]), 8)
        self.assertEqual(len(result["forecast"]), 288 * len(METHODS))
        self.assertEqual(len(result["deferrals"]), 193 * (len(METHODS) + 1))
        for key, rows in result.items():
            self.assertEqual(encoded(rows), (ROOT / "round4-predict" / (key + ".csv")).read_bytes())
        prior = [r for r in result["forecast"] if r["scenario"] == "natural_long"
                 and r["arm"] == "affinity" and r["method"] == "p50"]
        self.assertEqual({r["estimate"] for r in prior}, {173})
        self.assertEqual(sum(r["under_tokens"] > 0 for r in prior), 9)
        self.assertEqual([s["fits"] for s in result["summary"]], [0, 49, 12, 0, 0, 57])


if __name__ == "__main__":
    unittest.main()
