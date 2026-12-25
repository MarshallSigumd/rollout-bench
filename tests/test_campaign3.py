"""Workload fidelity, online feedback, and diagnostics of the 8 archived runs."""

import csv
import json
import unittest
from collections import Counter
from copy import deepcopy
from pathlib import Path

from rollout_bench.campaign3 import final_line_number, matrix
from rollout_bench.round3_audit import realized_plan, verify_plan
from rollout_bench.study3 import POLICIES, load, windows

ROOT = Path(__file__).resolve().parents[1] / "experiments" / "round3"


class CampaignTests(unittest.TestCase):
    def test_same_trajectory_count_and_budget_in_every_arm(self):
        seen, sizes = set(), Counter()
        for job in matrix():
            path = ROOT / job["id"]
            rows = json.loads((path/"summary.json").read_bytes())
            expected = list(windows(job))
            self.assertEqual(len(rows), len(expected))
            for r, (case, rep, arm, name) in zip(rows, expected):
                self.assertEqual((r["strategy"], r["window"], r["repeat"]), (arm, name, rep))
                self.assertTrue(r["audit_pass"])
                self.assertNotIn(r["cache_salt"], seen)
                seen.add(r["cache_salt"])
                count = case["groups"] * case["samples_per_prompt"]
                calls = count * (2 if case["kind"] in ("tool", "feedback") else 1)
                pattern = case["output_tokens"]
                cap = sum(pattern[i % len(pattern)] for i in range(calls))
                self.assertEqual((r["completed_trajectories"], r["successful_requests"],
                                  r["budget_tokens"]), (count, calls, cap))
                self.assertEqual(r["stopped"]+r["capped"], calls)
                if r["fixed"]:
                    self.assertEqual((r["output_tokens"], r["capped"]), (cap, calls))
                for k, v in (("calls", calls), ("cap", cap), ("trajectories", count)):
                    sizes[arm, r["fixed"], k] += v
        self.assertEqual(len(seen), 272)
        for arm in POLICIES:
            for fixed, expected in ((True, (880, 98304, 848)), (False, (192, 40960, 144))):
                self.assertEqual(tuple(sizes[arm, fixed, k] for k in ("calls", "cap", "trajectories")),
                                 expected)

    def test_report_does_not_compare_unequal_work(self):
        with (ROOT/"pairs.csv").open(encoding="utf-8-sig", newline="") as f:
            groups = list(csv.DictReader(f))
        self.assertEqual(len(groups), 68)
        self.assertEqual(sum(p["fixed"] == "False" for p in groups), 12)
        for p in groups:
            for key in ("affinity_vs_baseline_pct", "affinity_vs_span_pct", "affinity_vs_kv_pct"):
                if p["fixed"] == "False":
                    self.assertEqual(p[key], "")
                else:
                    a, b = key.removesuffix("_pct").split("_vs_")
                    self.assertAlmostEqual(float(p[key]), 100*(float(p[b+"_makespan_s"]) /
                                           float(p[a+"_makespan_s"])-1))

    def test_live_feedback_is_recoverable_and_tampering_fails(self):
        path = ROOT/"qwen-repeat"
        original = load(path/"plans.json.gz")["verify"]
        raw = load(path/"raw"/"01-verify-affinity.json.gz")
        plan = realized_plan(raw, original)
        by_id = {row["trajectory"]: row for row in raw["requests"] if row["turn"] == 1}
        for p in plan:
            row = by_id[p["id"]]
            self.assertEqual(p["observations"], [p["feedback_options"][row["feedback"]]])
        damaged = deepcopy(raw)
        first = next(r for r in damaged["requests"] if r["turn"] == 1)
        first["feedback"] = "format" if first["feedback"] != "format" else "correct"
        with self.assertRaises(ValueError):
            realized_plan(damaged, original)

    def test_frozen_plan_must_match_declared_conditions(self):
        path = ROOT/"qwen-core"
        case = next(c for c in matrix()[0]["cases"] if c["name"] == "four")
        plan = load(path/"plans.json.gz")["four"]
        verify_plan(case, plan, 42)
        for changed in (dict(prompt_tokens=512), dict(output_tokens=[64]), dict(ordering="grouped")):
            with self.assertRaises(ValueError):
                verify_plan({**case, **changed}, plan, 42)
        with self.assertRaises(ValueError):
            verify_plan(case, plan, 43)

    def test_auxiliary_parser_resists_ambiguous_last_lines(self):
        self.assertEqual(final_line_number("3 * 4\nTotal: 12."), 12)
        self.assertEqual(final_line_number("Answer: $1,500"), 1500)
        for text in ("", "1/3", "2 + 7", "2^8", "50%", "x=2", "1e4", "2 or 3", "3\nnot sure"):
            self.assertIsNone(final_line_number(text))
