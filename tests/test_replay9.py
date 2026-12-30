"""Offline gate tests. Corrupt copies in memory, never the R8 archive."""
from __future__ import annotations

from copy import deepcopy
from dataclasses import replace
import json
from types import SimpleNamespace as NS
import unittest

from rollout_bench.replay9 import audit_legacy, audit_window, compare
from rollout_bench.replay9_bounds import enumerate_small, floor_for, solve
from rollout_bench.replay9_inputs import Trace, ReplayError
from rollout_bench.replay9_pool import History, Replay, Version, matching, prioritize, waiter_partition
from rollout_bench.replay9_r8 import captures


def idle(s, key, generation=1):
    return Version(s, generation, 99, s, (1, 0), refs=0, key=key, full=(1, 0), idle=(2, 0))


class QueueTests(unittest.TestCase):
    def test_small_optima(self):
        self.assertEqual(enumerate_small(), 3402)
        self.assertEqual(solve([1, 2, 0], [(0, 1), (0, 1), (1, 3)])["loss"], 2)
        with self.assertRaises(ReplayError):
            solve([1], [(1, 1)])

    def test_missing_root_but_reachable_alternative(self):
        old, child = idle(1, 7), idle(2, 8)
        other, new = idle(3, 7), idle(1, 9, 2)
        history = [History(None, 1, (old, child))]
        slots = {1:new, 2:child, 3:other}
        self.assertEqual(prioritize([1, 2, 3], slots, history, "original"), ([1, 2, 3], 0))
        self.assertEqual(matching((7, 8), {8:{2:child}}), ())
        self.assertEqual(matching((7, 8), {7:{3:other}, 8:{2:child}}), (other, child))
        # A reborn slot may qualify for protection. It is not the old version.
        new.key = 7
        self.assertNotEqual(new.ident, old.ident)
        self.assertEqual(prioritize([1, 2, 3], slots, history, "original"), ([3, 2, 1], 2))
        new.refs = 1
        with self.assertRaises(ReplayError):
            prioritize([1, 2], slots, history, "original")

    def test_waiter_marks_one_copy_and_never_blocks_allocation(self):
        a, b, c = idle(1, 7), idle(2, 7), idle(3, 8)
        table = {7:{1:a, 2:b}, 8:{3:c}}
        q = [1, 2, 3, 4]
        self.assertEqual(waiter_partition(q, [(7, 8), (7, 8)], table), [2, 4, 1, 3])
        self.assertEqual(waiter_partition(q, [(6, 8)], table), q)
        self.assertEqual(waiter_partition(q, [], table), q)
        a.refs = 1
        self.assertEqual(waiter_partition([2, 3, 4], [(7, 8)], table), [2, 4, 3])

    def test_arrival_and_touch_are_distinct(self):
        c = NS(query=(7,), prompt=18, ids=(4,)*19, turn=2)
        t = NS(initial=(1,2), size=2, calls={5:c})
        for mode, n in (("original",0), ("hold",1)):
            run = Replay(t, mode)
            run.pending = [History(NS(ids=(4,)*17, seed=1), 1, (idle(1, 7),))]
            run.arrive(5)
            self.assertEqual(len(run.pending), n)
            self.assertIn(5, run.waiting)
            self.assertEqual(run.queue, [1,2])
            if n:
                self.assertEqual(run.pending[0].reserved, 5)
            with self.assertRaises(ReplayError):
                run.arrive(5)

    def test_expiry_is_strict(self):
        run = Replay(NS(initial=(1,),size=1), "original")
        run.slots[1] = idle(1, 7)
        run.pending = [History(None, 3, (run.slots[1],))]
        self.assertEqual(run._reorder(2051)["pending"], 1)
        self.assertEqual(run._reorder(2052)["pending"], 0)


class TraceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        wanted = {"810-fixed0-affinity", "810-fixed0-hard", "801-long_tool-blind_A"}
        cls.data = {}
        for raw, plan, _, _ in captures():
            if raw["window"] in wanted:
                cls.data[raw["window"]] = raw, plan
            if cls.data.keys() == wanted:
                break
        cls.a, cls.plan = cls.data["810-fixed0-affinity"]
        cls.h = cls.data["810-fixed0-hard"][0]

    def test_real_fixed_witness(self):
        result = audit_legacy(self.h, self.plan, "original")
        self.assertEqual((result["floor"],result["net_saved"],result["direct"]), (1168,544,True))
        self.assertFalse(result["measured_waiters"])
        self.assertEqual(result["observed"]["same_step_tokens"], 16)
        first = result["proof"]["original_vs_off"]["links"][0]
        self.assertEqual((first["slot_version"], first["overwritten_at"], first["at"]),
                         ((30,1), (65,0), (82,1)))
        self.assertEqual((first["baseline_hits"],first["variant_hits"]), (30,34))
        self.assertEqual(first["baseline_copies"], ())
        self.assertEqual(result["proof"]["original_vs_off"]["net_saved"],
                         sum(e["saved"] for e in result["proof"]["original_vs_off"]["by_identity"]))

    def test_off_sham_and_wrong_deployment(self):
        result = audit_legacy(self.a, self.plan, "off")
        self.assertEqual((result["net_saved"],result["direct"]), (0,False))
        self.assertEqual(result["proof"]["original_vs_off"]["net_saved"], 160)
        # Reversed deployment and two simultaneously protected arms.
        for raw, wrong in ((self.a,"original"), (self.h,"off")):
            with self.assertRaises(ReplayError):
                audit_legacy(raw, self.plan, wrong)
        with self.assertRaises(ReplayError):
            audit_window(self.a, self.plan, "off")  # refuse silent R8 fallback

    def test_same_salt_drift_and_repeated_slot(self):
        rows = list(map(json.loads, self.a["steps"].splitlines()))
        turn = next(x for x in rows if x["event"] == "done")
        turn["guard6"]["enabled"] = True
        with self.assertRaises(ReplayError):
            audit_legacy(dict(self.a,steps="\n".join(map(json.dumps,rows))), self.plan, "off")
        turn["guard6"]["enabled"] = False
        rows[0]["blocks"][0][2][0] = rows[0]["blocks"][0][2][1]
        with self.assertRaisesRegex(ReplayError,"slot shape"):
            audit_legacy(dict(self.a,steps="\n".join(map(json.dumps,rows))), self.plan, "off")

    def test_mode_and_salt_binding(self):
        cfg = dict(version=1,salt="salt",mode="off",client="A",arm="A0",measurement="probe9-v1")
        signal = dict(event="config",queue=list(range(1,149)),hashed=[],group=0,
                      previous_step=0,active=[],seq=0,ns=1)
        def inject(**kw):
            tr = Trace(self.a, self.plan, "off", legacy=True)
            tr.legacy, tr.salt, tr.base_step = False, "salt", 1
            row = dict(ns=2,probe9=dict(config=dict(cfg,**kw),events=[signal]))
            tr._signals(row)
            return tr
        for bad in (dict(salt="other"),dict(arm="A1"),dict(mode="original"),
                    dict(client="H"),dict(version=2)):
            with self.assertRaises(ReplayError):
                inject(**bad)
        tr = inject()
        with self.assertRaises(ReplayError):
            tr._signals(dict(ns=3,probe9=dict(config=dict(cfg,mode="stable"),events=[])))

    def test_multicopy_generated_block(self):
        raw, plan = self.data["801-long_tool-blind_A"]
        tr = Trace(raw, plan, "off", legacy=True)
        run = Replay(tr, "off", verify=True).run()
        self.assertEqual(run.counters["duplicate_publications"], 5)
        self.assertEqual(max(len(q.hits) for q in run.lookups.values()), 33)
        self.assertIsNone(floor_for(tr,run))

    def test_same_key_rebirth_and_other_copy_cannot_prove_credit(self):
        t = Trace(self.h, self.plan, "original", legacy=True)
        off = Replay(t, "off").run()
        on = Replay(t, "original", verify=True).run()
        witnesses = compare(off,on)["links"]
        self.assertTrue(witnesses)
        for link in witnesses:
            old = off.lookups[link["return_seed"]]
            copies = list(old.copies)
            copies[link["depth"]] = ((999,1),)
            old.copies = tuple(copies)
        self.assertFalse(compare(off,on)["direct"])
        off = Replay(t, "off").run()
        for link in witnesses:
            on.versions[link["slot_version"]].generation += 100
        self.assertFalse(compare(off,on)["direct"])
        with self.assertRaisesRegex(ReplayError,"across windows"):
            compare(off,Replay(deepcopy(t),"off").run())

    def test_infeasible_capacity_and_endpoint(self):
        t = Trace(self.h, self.plan, "original", legacy=True)
        run = Replay(t, "off")
        run.queue = []
        with self.assertRaisesRegex(ReplayError, "infeasible allocation"):
            run.run()
        a = t.frames[0].actions[0]
        t.frames[0] = replace(t.frames[0], actions=(replace(a,end=0),))
        with self.assertRaisesRegex(ReplayError,"fixed logical end"):
            Replay(t, "off").run()


if __name__ == "__main__":
    unittest.main()
