"""Tests on constructed values only. No GPU or real output captures required."""
import json
from itertools import product
from statistics import median
import unittest

from rollout_bench.loads6 import catalog6
from rollout_bench.runner import percentile
from rollout_bench.tables6 import (CONFIG, PRE, REPLAY, SPEED, _branches, _check, _effects,
                                   _pairs, _totals, build, markdown, uncertainty)


def matrix():
    cases = catalog6()
    for j in json.loads(CONFIG.read_bytes())["jobs"]:
        for b in j["blocks"]:
            for case, arm, k in product(b["cases"], b["arms"], range(j["repeats"])):
                c = cases[case]
                fixed = c["fixed"]
                ref = arm == "cohort"
                new = arm == "tide"
                calls = c["groups"] * c["samples_per_prompt"]
                n = calls * (2 if c["kind"] in ("tool", "feedback") else c.get("turns", 1))
                row = dict(job=j["name"], scenario=case, repeat=k+j["first"], strategy=arm,
                           model=j["model"], launch="start-"+str(k), plan_hash="identical", fixed=fixed,
                           pool=j.get("pool", 148), apc=j.get("apc", "on"), requests=n,
                           successful_requests=n, planned_requests=n, completed_trajectories=calls,
                           planned_trajectories=calls, length=n if fixed else 0, stop_at_cap=0,
                           budget_tokens=1000, input_tokens=100, output_tokens=1000 if fixed else 600,
                           output_tokens_s=90 if new and k == 0 else 100, first_p95=70, first_queue_p95=2,
                           second_p95=30 if calls < n else None, history_miss=.2 if calls < n else None,
                           ready_latency_ms_p95=98, scheduler_preemptions=0, rescheduled_tokens=0,
                           steps=120, prefill=100, group_span_ms=100, max_bypass=1,
                           warnings=[], memory_stall=0, flag=k == 0, ref_speed=90 if new and k == 0 else 100,
                           release6=0, cold6=0, route6="cohort", reason6={}, order6="same")
                for size in c["output_tokens"]:
                    row[f"p95_{size}"] = 95
                if case == "grouped":
                    row.update(scheduler_preemptions=4 if new else 6 if ref else 18,
                               rescheduled_tokens=390 if new else 380 if ref else 900)
                if case == "mixed_c8" and new and k == 0:
                    row[PRE] = 1
                if case == "mixed_c8" and arm == "span" and k == 1:
                    row[PRE] = 3
                yield row


class TestRoundSixTables(unittest.TestCase):
    def test_exact_and_seeded(self):
        for values in ([1], [1, 3], [1, 2, 2, 7], [3, 4, 7]):
            ci = uncertainty(values)
            if len(values) == 1:
                self.assertIsNone(ci["low"])
            else:
                dist = [median(v) for v in product(values, repeat=len(values))]
                self.assertEqual(ci["low"], percentile(dist, .025))
                self.assertEqual(ci["high"], percentile(dist, .975))
                self.assertEqual(ci["loo_min"], median(sorted(values)[:-1]))
        self.assertIsNone(uncertainty([1, None])["high"])
        self.assertEqual(uncertainty(list(range(16))), uncertainty(list(reversed(range(16)))))

    def test_totals_are_joint_and_zero_ratios_remain_undefined(self):
        def group(a, b):
            return [dict(repeat=i, tide=x, control=y) for i, (x, y) in enumerate(zip(a, b))]
        g = group([1, 6], [3, 8])
        h = group([2, 3], [2, 6])
        point, ci = _totals([g, h])
        self.assertEqual(point, 5/8)
        self.assertEqual(ci["loo_min"], 1/3)
        self.assertEqual(ci["loo_max"], .5)
        self.assertIsNone(_totals([group([0, 0], [0, 0])])[0])
        self.assertIsNone(_totals([group([0, 0], [0, 1])])[1]["high"])
        with self.assertRaises(ValueError):
            _totals([g, h[::-1]])

    def test_bad_groups_not_silently_skipped(self):
        design = json.loads(CONFIG.read_bytes())
        rows = list(matrix())
        for bad in (rows[:-1], rows[:-1]+[rows[0]], rows+[rows[0]]):
            with self.assertRaises(ValueError):
                _check(bad, design)
        for change in ({"role": "before"}, {"output_tokens": 999}, {"length": 0},
                       {"flag": 0, "memory_stall": .02}, {"flag": 0, "ref_speed": None}):
            with self.assertRaises(ValueError):
                _check([dict(rows[0], **change), *rows[1:]], design)

    def test_pairing_and_no_flag_selection(self):
        rows = []
        for k, (a, b) in enumerate(((10, 20), (100, 100), (20, 5))):
            for arm, speed in (("tide", a), ("span", b)):
                rows.append(dict(job="j", scenario="s", repeat=k, strategy=arm, model="m",
                                 launch="l", plan_hash="q", fixed=True, requests=1, budget_tokens=3,
                                 pool=148, apc="on", shortest_budget=3, input_tokens=6, flag=k == 0,
                                 output_tokens_s=speed, ref_speed=None if not k else speed))
        pairs, _ = _pairs(rows, ())
        effects, speed, _ = _effects(pairs)
        self.assertEqual(len(effects), 1)
        self.assertEqual(speed[0]["paired_median"], 1)
        self.assertEqual(speed[0]["clean_median"], 2.5)
        self.assertEqual(speed[0]["adjusted_median"], 1)
        self.assertEqual(speed[0]["adjusted_n"], 2)
        for change in ({"input_tokens": 7}, {"plan_hash": "changed"}, {"pool": 128}):
            with self.assertRaises(ValueError):
                _pairs([dict(rows[0], **change), *rows[1:]], ())

    def test_switch_applicability(self):
        self.assertFalse(_branches("no_width", dict(route6="opening"), dict(cold6=0)))
        self.assertTrue(_branches("no_width", dict(route6="opening"), dict(cold6=2)))
        self.assertTrue(_branches("no_arrival", dict(route6="arrivals"), {}))
        self.assertFalse(_branches("no_handoff", dict(route6="cohort"), dict(route6="cohort")))
        self.assertIsNone(_branches("balanced", {}, {}))

    def test_formal_matrix_and_gates(self):
        out = build(list(matrix()))
        self.assertEqual(len(out), 7)
        self.assertTrue(all(out.values()))
        self.assertTrue(all(r["fixed"] for r in out["pairs.csv"] if r["metric"] == SPEED))
        self.assertTrue(all(SPEED not in r for r in out["summary.csv"] if not r["fixed"]))
        targets = {(r["scenario"], r["reference"], r["metric"]): r for r in out["targets.csv"]}
        self.assertEqual(len(targets), len(out["targets.csv"]))
        text = markdown(out).decode()
        self.assertEqual(text.count("### "), len(json.loads(CONFIG.read_bytes())["jobs"]))
        self.assertIn("| multi_eos | tide | 16 | 1 | — |", text)
        self.assertIn("| mixed_c32 | tide | 4 | 1 | 100.0 |", text)
        self.assertTrue(targets["grouped", "cohort", "min_preemption_replay_ratio"]["passed"])
        self.assertFalse(targets["grouped", "cohort", REPLAY]["passed"])
        self.assertFalse(targets["mixed_c8", "span", PRE]["passed"])
        self.assertTrue(targets["mixed_c8", "span", REPLAY]["passed"])
        self.assertIsNone(targets["mixed_c8", "span", REPLAY]["stable"])
        effect = next(x for x in out["sensitivity.csv"] if x["scenario"] == "mixed_c32" and
                      x["job"] == "large-mixed" and x["reference"] == "adaptive")
        self.assertEqual(effect["n"], 4)
        self.assertEqual(effect["clean_n"], 3)
        self.assertEqual(effect["adjusted_median"], 1)
        self.assertLess(effect["low"], .95)
        self.assertFalse(targets["mixed_c32", "cohort", SPEED]["stable"])
        self.assertTrue(targets["mixed_c32", "cohort", SPEED]["passed"])


if __name__ == "__main__":
    unittest.main()
