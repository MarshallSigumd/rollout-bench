"""Independent post-study rules, termination labels and statistical direction."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from rollout_bench.balanced import Balanced
from rollout_bench.bench import csv_file
from rollout_bench.campaign4 import termination
from rollout_bench.round4_extra_stats import goals, validate_design
from rollout_bench.round4_followup import jobs
from rollout_bench.round4_stats import aggregate, edges
from rollout_bench.runner import State
from rollout_bench.study4 import windows4
from rollout_bench.workloads import Trajectory


def burst(grouped=False, budget=32, second=64):
    states = []
    for i in range(16 if grouped else 8):
        group = i//4 if grouped else i%4
        length = 1024 if grouped else 512
        ids = [0]*16+[group+1]*(length-16)
        caps = (128,) if grouped else (budget, second)
        states.append(State(Trajectory(str(i), str(group), i, ids, caps, 0),
                            [] if grouped else [[13]]))
    return states


def first_wave(ready, pool=148):
    p = Balanced(pool, 16, True, 8)
    active = []
    while ready and len(active) < 8:
        i = p.choose_at(ready, active, 0)
        if i is None:
            break
        active.append(ready.pop(i))
    return p, active


class FollowupTests(unittest.TestCase):
    def test_grouped_stop_after_single_excess_and_release(self):
        ready = burst(True)
        p, active = first_wave(ready)
        self.assertEqual((len(active), p.native_peak, p.last["reason"]), (5, 170, "spill_wait"))
        self.assertEqual(p.route, "clustered")
        self.assertIsNone(p.choose_at(ready, active[1:], 0))
        self.assertEqual(p.choose_at(ready, active[4:], .1), 0)
        self.assertEqual(p.stats()["reasons"]["spill_wait"], 2)

    def test_new_arrival_revokes_fast_route(self):
        ready = burst(True)
        p, active = first_wave(ready)
        self.assertIsNone(p.choose_at(ready+[State(Trajectory("x","x",0,[1]*64,(7,),0),[])],
                                      active, .1))
        self.assertEqual(p.route, "reserve")
        self.assertEqual(p.last["reason"], "full")

    def test_tool_guard_only_if_first_wave_does_not_fit(self):
        for budget, capacity, guard, count, demand in (
                (32, 148, False, 8, 145), (32, 145, False, 8, 145),
                (32, 144, True, 4, 145), (64, 148, True, 4, 161), (64, 212, False, 8, 161)):
            for later in (64, 192, 512):
                ready = burst(budget=budget, second=later)
                p, active = first_wave(ready, capacity)
                self.assertEqual((p.history, len(active), p.first_footprint), (guard, count, demand))
                self.assertLessEqual(p.reserved_peak, capacity)
                self.assertTrue(all(s.trajectory.budgets == (budget,later) for s in ready+active))

    def test_order_seed_range_and_missing_arm(self):
        rows = []
        for spec in jobs():
            meta = dict(spec, cases=[{"name": name} for name in spec["cases"]])
            for case, repeat, arm, name in windows4(meta):
                self.assertGreater(repeat, 10)
                rows.append(dict(job=spec["job"], scenario=case["name"], repeat=repeat,
                                 strategy=arm, cache_salt=(spec["job"], name)))
        self.assertEqual(len(rows), 153)
        validate_design(rows)
        with self.assertRaisesRegex(ValueError, "order"):
            validate_design(rows[1:])
        broken = list(rows)
        broken[0], broken[1] = broken[1], broken[0]
        with self.assertRaisesRegex(ValueError, "order"):
            validate_design(broken)
        rows[-1]["cache_salt"] = rows[0]["cache_salt"]
        with self.assertRaisesRegex(ValueError, "isolation"):
            validate_design(rows)

    def test_zero_preemptions_not_a_zero_ratio(self):
        pairs = []
        for spec in jobs():
            for case in spec["cases"]:
                for arm, control in edges("refinement"):
                    for i in range(spec["repeats"]):
                        pairs.append(dict(job=spec["job"], scenario=case, strategy=arm,
                                          control=control, output_tokens_s_pct=-6,
                                          new_preemptions=0, ref_preemptions=0,
                                          history_miss_pct=-30))
        for r in goals(pairs):
            if r["measure"] == "preemptions":
                self.assertIsNone(r["passed"])
                self.assertIsNone(r["ratio"])
            else:
                self.assertEqual(r["passed"], r["measure"] == "history_miss_pct")

    def test_direction_for_short_latency_and_history_miss(self):
        rows = [dict(job="j", scenario="s", strategy="a", control="b", comparable=True,
                     warnings=0, max_memory_stall=0, output_tokens_s_pct=x,
                     history_miss_pct=x, short_p95_ms_pct=x) for x in [-8, -1, 0, 4]]
        row, = aggregate(rows)
        for metric in ("short_p95_ms_pct", "history_miss_pct"):
            self.assertEqual([row[metric+"_"+k] for k in ("wins","worst","best")], [2,4,-8])
        self.assertEqual(row["output_tokens_s_pct_wins"], 1)
        self.assertEqual(row["output_tokens_s_pct_worst"], -8)

    def test_stop_can_equal_budget(self):
        records = [dict(window="w", budget=12, output_tokens=x, finish_reason=reason)
                   for x,reason in ((12,"length"),(12,"stop"),(8,"stop"))]
        rows = [dict(job="j", scenario="s", strategy="a", repeat=1, window="w", fixed=False,
                     requests=3, budget_tokens=36, output_tokens=32, stopped=2, capped=1)]
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)/"j"
            folder.mkdir()
            csv_file(folder/"requests.csv", records)
            result, = termination(Path(tmp), rows)
            self.assertEqual((result["length"], result["stop_at_budget"], result["equal_budget"],
                              result["stop_before_budget"]), (1,1,2,1))
            records[-1]["finish_reason"] = "length"
            csv_file(folder/"requests.csv", records)
            with self.assertRaisesRegex(ValueError, "length"):
                list(termination(Path(tmp), rows))
