"""Admission, workload identity, counterbalancing and service lifecycle checks."""

import itertools
import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from rollout_bench.admission import Admission, SpanAdmission
from rollout_bench.bench import _schedule
from rollout_bench.guard import lock_device, watch_parent
from rollout_bench.report import _policy_table
from rollout_bench.runner import dispatch, prepare, summarize
from rollout_bench.workloads import load_scenarios, Scenario
from test_admission import request
from test_runner import Stub


CONFIG = Path(__file__).resolve().parents[1] / "configs"


class SpanTests(unittest.TestCase):
    def test_workload_identity_and_pressure(self):
        original = next(s for s in load_scenarios(CONFIG / "comparison.json") if s.name == "mixed_c8")
        scenarios = load_scenarios(CONFIG / "mixed.json")
        self.assertEqual(original, scenarios[0])
        for s, pos in zip(scenarios, [5, 0, 7], strict=True):
            self.assertEqual(s.output_tokens.index(256), pos)
            self.assertEqual(sum(s.output_tokens), 1024)
            self.assertEqual([n for n in s.output_tokens if n < 256], [192, 64, 192, 64, 128, 64, 64])
            states = prepare(s, Stub(), 42)
            plan = [x.trajectory for x in states]
            for policy in (Admission(148, 16, True), SpanAdmission(148, 16, True)):
                ready = states[:]
                active = []
                while ready:
                    chosen = policy.choose(ready, active)
                    if chosen is None:
                        break
                    active.append(ready.pop(chosen))
                budgets = [x.trajectory.budgets[0] for x in active]
                if isinstance(policy, SpanAdmission):
                    self.assertEqual(budgets, [256, 192, 192, 128, 64])
                    self.assertEqual(policy.reserved_peak, 137)
                    self.assertEqual(policy.backfills, 0)
                    self.assertGreater(policy.priority_moves, 0)
                elif s.name == "mixed_c8":
                    self.assertEqual(budgets, [192, 64, 192, 64, 128, 64])
                    self.assertEqual(policy.reserved_peak, 146)
                self.assertEqual(plan, [x.trajectory for x in states])

    def test_stable_ties_and_backfill_are_distinct(self):
        a = request([1], 4)
        b = request([2], 12)
        c = request([3], 12)
        policy = SpanAdmission(4, 4, False)
        self.assertEqual(policy.choose([a, b, c], []), 1)
        self.assertEqual(policy.priority_moves, 1)
        self.assertEqual(policy.backfills, 0)
        self.assertEqual(policy.choose([a, c], [b]), 0)
        self.assertEqual(policy.backfills, 1)
        self.assertIsNone(policy.choose([c], [a, b]))
        self.assertEqual(policy.deferrals, 1)
        self.assertEqual(policy.choose([c], []), 0)

    def test_resume_priority_and_shared_blocks(self):
        resume = request(range(9), 1, 1)
        resume.turn = 2
        longer = request(range(9), 5)
        policy = SpanAdmission(5, 4, True)
        self.assertEqual(policy.choose([resume, longer], []), 0)
        self.assertEqual(policy.choose([longer], [resume]), 0)
        self.assertEqual(policy.shared_peak, 2)
        self.assertIsNone(SpanAdmission(5, 4, False).choose([longer], [resume]))

    def test_complete_mixed_and_tool_calls(self):
        for s in (load_scenarios(CONFIG / "mixed.json")[0],
                  Scenario("tools", 5, 1, 4, 96, (10, 20), turns=2, tool_wait_ms=3)):
            client = Stub()
            policy = SpanAdmission(148 if s.turns == 1 else 16, 16, True)
            states = prepare(s, client, 42)
            rows, trace, duration = dispatch(s, client, states, "isolated", True, policy)
            _, stats = summarize(s, rows, duration)
            self.assertEqual(stats["completed_trajectories"], s.groups)
            self.assertEqual(len(trace), policy.admitted)
            self.assertLessEqual(policy.reserved_peak, policy.usable_blocks)
            self.assertEqual(stats["output_tokens"], sum(sum(x.trajectory.budgets) for x in states))

    def test_six_distinct_orders_per_workload(self):
        policies = [(p, p) for p in ("baseline", "kv", "span")]
        order = list(_schedule(SimpleNamespace(repeat=6), ["a", "b", "c"], policies))
        for scenario in ("a", "b", "c"):
            chunks = [tuple(p for j, s, _, p in order if s == scenario and j == i) for i in range(1, 7)]
            self.assertCountEqual(chunks, itertools.permutations(["baseline", "kv", "span"]))

    def test_incomplete_triple_excluded_from_per_run_table(self):
        rows = [dict(scenario="mixed", repeat=1, strategy=policy, plan_sha256="same",
                     output_tokens=1024, output_tokens_s=rate, failed_requests=0)
                for policy, rate in zip(("baseline", "kv", "span"), (100, 80, 120))]
        table = _policy_table(rows)
        self.assertIn("+50.0%", table)
        self.assertIn("+20.0%", table)
        rows[0]["failed_requests"] = 1
        self.assertEqual(_policy_table(rows), "")


@unittest.skipUnless(sys.platform == "linux", "Linux local server only")
class GuardTests(unittest.TestCase):
    def test_lock_released_and_other_device_independent(self):
        with tempfile.TemporaryDirectory() as directory:
            home = Path(directory)
            with lock_device(home, "0"), lock_device(home, "1"):
                with self.assertRaises(SystemExit):
                    lock_device(home, "0")
            with lock_device(home, "0"):
                pass

    def test_changed_parent_aborts_before_loading_model(self):
        # Arm the parent-death signal in an isolated test child.
        pid = os.fork()
        if pid == 0:
            try:
                watch_parent(-1)
            except SystemExit:
                os._exit(0)
            except BaseException:
                os._exit(2)
            os._exit(1)
        self.assertEqual(os.waitpid(pid, 0)[1], 0)
