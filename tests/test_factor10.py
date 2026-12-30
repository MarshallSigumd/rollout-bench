"""R10 offline rules. These fixtures never read the archived trajectories."""
from dataclasses import replace
from types import SimpleNamespace as NS
import unittest

from rollout_bench.factor10_evidence import compare, costs, explain, placebo, ratio
from rollout_bench.factor10 import factorial, group_costs, validate_certificate
from rollout_bench.factor10_pool import (Treatment, classify, order, signature,
                                         verify_switch)
from rollout_bench.replay9_inputs import Action, Call, Frame, ReplayError
from rollout_bench.replay9_pool import History, Version


def idle(s, key, g=1, refs=0):
    return Version(s, g, 9, 0, (0, 0), refs=refs, key=key, full=(0, 0), idle=(0, 1))


def fixture():
    # Two completed roots, one pressure allocation, then A returns. Holding A
    # saves one full block. A 17th position remains even on the longer hit.
    t = NS(initial=(0, 1), alias={0: 0, 1: 1}, size=2, legacy=True, calls={},
           frames=[], mode="off", salt="one")
    for i, (seed, name, key, turn) in enumerate(((4, "A", 1, 1), (5, "B", 2, 1),
                                                (6, "C", 3, 1), (7, "A", 1, 2))):
        end = 16 if turn == 1 else 17
        t.calls[seed] = Call(seed, name, turn, 0 if turn == 1 else 17,
                             end, (key,) * (end+1), (key,), {})
        act = Action(seed, 0, end, True, (), (), (), 0, {})
        t.frames.append(Frame(i, {}, (seed,), (act,), [({"seed": seed}, None)]))
    return t


class Queue(unittest.TestCase):
    def test_nine_rules_and_stable_ties(self):
        # c, d, t. The last two items tie on all keys. 99 is not eligible.
        q = [0, 1, 99, 2, 3]
        scores = {0: (2, 3, 1), 1: (1, 3, 2), 2: (1, 2, 3), 3: (1, 2, 3)}
        for rule, goal in (
            ("off", q), ("stable", [99, 0, 1, 2, 3]), ("depth", [99, 0, 1, 2, 3]),
            ("coverage", [99, 1, 2, 3, 0]), ("depth_time", [99, 1, 0, 2, 3]),
            ("original", [99, 1, 2, 3, 0]), ("time", [99, 2, 3, 1, 0]),
            ("early", [99, 0, 1, 2, 3]), ("late", [99, 2, 3, 1, 0])):
            self.assertEqual(order(q, scores, rule), goal, rule)
        self.assertEqual(signature("depth", 1, 4, None), (-4,))
        with self.assertRaisesRegex(ReplayError, "unknown completion"):
            signature("early", 1, 4, None)

    def test_coverage_last_scan_and_live_parent(self):
        a, b = idle(0, 1, refs=1), idle(1, 2)
        hs = [History(None, 7, (a, b)), History(None, 5, (a, b))]
        self.assertEqual(classify([1], {0:a, 1:b}, hs), {1:(2, 1, 5)})
        with self.assertRaisesRegex(ReplayError, "live"):
            classify([0, 1], {0:a, 1:b}, hs)

    def test_missing_parent_and_rebirth(self):
        a, b, alt = idle(0, 1), idle(1, 2), idle(2, 1)
        hs = [History(None, 0, (a, b))]
        slots = {0: idle(0, 3, 2), 1:b, 2:alt}
        self.assertEqual(classify([0, 1, 2], slots, hs), {})
        slots[0] = idle(0, 1, 2)
        self.assertEqual(set(classify([0, 1, 2], slots, hs)), {0, 1})
        self.assertFalse(classify([0, 1, 2], slots, hs, same_generation=True))

    def test_expiry_boundary(self):
        run = Treatment(fixture(), "coverage")
        run.slots[0] = idle(0, 1)
        run.pending = [History(NS(seed=4), 2, (run.slots[0],))]
        self.assertEqual(run._reorder(2050)["eligible"], 1)
        self.assertEqual(run._reorder(2051)["eligible"], 0)

    def test_switch_and_drift(self):
        off, on = [False]*16, [True]*16
        self.assertEqual(verify_switch("affinity", off), "off")
        self.assertEqual(verify_switch("hard", on), "original")
        for left, right in ((on, on), (on, off), (off, off), (off[:15]+[True], on)):
            with self.assertRaisesRegex(ReplayError, "switch drift"):
                verify_switch("affinity", left)
                verify_switch("hard", right)
        with self.assertRaisesRegex(ReplayError, "incomplete"):
            verify_switch("hard", on[:-1])
        with self.assertRaisesRegex(ReplayError, "deployment mismatch"):
            Treatment(fixture(), "original", verify=True)


class Versions(unittest.TestCase):
    def setUp(self):
        self.t = fixture()
        self.a = Treatment(self.t, "stable").run()
        self.b = Treatment(self.t, "original").run()

    def test_first_difference_and_direct_loss_both_directions(self):
        x = compare(self.a, self.b)
        self.assertEqual(x["first_queue"]["at"], (1, 1))
        self.assertEqual(x["first_victims"]["at"], (2, 0))
        self.assertEqual(x["first_effect"], (3, 0))
        self.assertEqual((x["G"], x["C"], x["linked_gain"]), (16, 0, 1))
        self.assertTrue(x["identities"][0]["retired_slot_taken"])
        rev = compare(self.b, self.a)
        self.assertEqual((rev["G"], rev["C"], rev["linked_loss"]), (0, 16, 1))
        self.assertIsNone(rev["ratio"])

    def test_placebo_and_miswiring(self):
        x = Treatment(self.t, "off").run()
        self.assertFalse(placebo(x, Treatment(self.t, "off").run())["success"])
        with self.assertRaises(ReplayError):
            placebo(x, self.b)
        with self.assertRaises(ReplayError):
            placebo(x, x)
        with self.assertRaisesRegex(ReplayError, "across windows"):
            compare(x, Treatment(fixture(), "off").run())

    def test_no_credit_for_rebirth_or_late_same_slot(self):
        self.b.lookups[7].hits[0].generation += 1
        self.assertFalse(explain(self.a, self.b, 7, (1, 1))["strict"])
        self.b.lookups[7].hits[0].generation -= 1
        self.assertFalse(explain(self.a, self.b, 7, (0, 0))["strict"])

    def test_no_credit_with_alternative_or_broken_prefix(self):
        self.a.lookups[7].copies = (((99, 1),),)
        self.assertEqual(explain(self.a, self.b, 7, (1, 1))["reason"], "alternative_copy")
        self.b.lookups[7].copies = ((),)
        self.assertEqual(explain(self.a, self.b, 7, (1, 1))["reason"], "broken_surviving_prefix")

    def test_budget_width_and_slot_limit(self):
        self.assertEqual(self.a.free_min, 0)
        frame = self.t.frames[-1]
        act = frame.actions[0]
        self.t.frames[-1] = replace(frame, actions=(replace(act, end=33),))
        with self.assertRaisesRegex(ReplayError, "infeasible allocation"):
            Treatment(self.t, "stable").run()
        self.t.frames[-1] = replace(frame, actions=(replace(act, end=16),))
        with self.assertRaisesRegex(ReplayError, "fixed logical end"):
            Treatment(self.t, "original").run()
        for end in (2048, 2049):
            t = fixture()
            t.initial, t.size = tuple(range(148)), 148
            t.calls = {4: replace(t.calls[4], prompt=end, ids=(1,)*(end+1),
                                 path=tuple(range(1, end//16+1)))}
            t.frames = [replace(t.frames[0], actions=(replace(t.frames[0].actions[0], end=end),))]
            if end == 2048:
                self.assertEqual(Treatment(t, "off").run().widths, [2048])
            else:
                with self.assertRaisesRegex(ReplayError, "per-step budget"):
                    Treatment(t, "off").run()

    def test_cost_aggregation(self):
        rows = [costs([dict(identity=i, before=200, after=200-d, saved=d)
                       for i, d in enumerate(group)]) for group in
                ((112, -112), (-16,), (32,), (0,))]
        self.assertIsNone(rows[1]["ratio"])
        self.assertEqual(rows[0]["worst_ids"], [1])
        self.assertEqual(ratio(sum(r["C"] for r in rows), sum(r["G"] for r in rows)), 128/144)
        table = [dict(section="main", source="hard", condition="fixed", window=str(i),
                      baseline="original", variant="stable", valid=True, first_victims=None,
                      first_effect=None, first_queue=None, positive_direct=False, **r)
                 for i, r in enumerate(rows)]
        sub = list(group_costs(table))[0]
        self.assertEqual((sub["ratio"], sub["G0_Cpositive"]), (128/144, 1))

    def test_factorial_and_unknown(self):
        runs = {k:NS(refill=v) for k,v in zip(
            ("depth", "coverage", "depth_time", "original"), (32, 0, 16, 0))}
        self.assertEqual(factorial({}, runs)["interaction"], 16)
        del runs["depth_time"]
        missing = factorial({}, runs)
        self.assertEqual(missing["coverage_without_time"], 32)
        self.assertIsNone(missing["time_without_coverage"])
        self.assertIsNone(missing["interaction"])

    def test_certificate_rejects_wrong_endpoint(self):
        cert = dict(capacities=[0, 0], intervals=[(0,1,2,4)], points=[0],
                    discarded=[0], loss=1, events=[(1,0,4,"release"), (2,0,4,"take")])
        bound = dict(active_hits=279, floor=144)
        validate_certificate(cert, bound)
        cert["events"][1] = (2,0,5,"take")
        with self.assertRaisesRegex(ReplayError, "endpoint"):
            validate_certificate(cert, bound)


if __name__ == "__main__":
    unittest.main()
