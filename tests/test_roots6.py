"""Admission, live-sample and budget invariants for the independent follow-up."""
from collections import Counter
import json
import unittest

from rollout_bench.engine6 import ORIGINAL
from rollout_bench.dispatch5 import advance, decide, seed
from rollout_bench.loads6 import catalog6
from rollout_bench.plans5 import spec5
from rollout_bench.roots6 import DISPLACEMENT, Roots, factory, schedule
from rollout_bench.study3 import ROOT, load, states_for


class TestRoots(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.spec = spec5(catalog6()["long_tool"])
        cls.plan = load(ORIGINAL/"qwen.json.gz")["long_tool"]

    @staticmethod
    def pause(states):
        for j, s in enumerate(states):
            advance(s, [20+j]*64, s.observations[0], True)
        return states

    def step(self, ready, live, sleepers, now, *, age=1, preemptions=0):
        snap = dict(age_ms=age, preemptions=preemptions, used=40 if live else 0,
                    progress={seed(s):1 for s in live})
        i = decide(self.policy, ready, live, now, sleepers, snap)
        if i is None:
            return False
        self.assertLessEqual(self.policy.last["full"], 148)
        live.append(ready.pop(i))
        return True

    def start(self, arm="root6"):
        self.policy = factory(arm, 148, "on", self.spec)
        ready, live = states_for(self.plan, 166), []
        while ready and self.step(ready, live, [], 0):
            pass
        self.assertEqual(len(live), 6)
        return ready, self.pause(live)

    def test_input_union_and_return_expansion(self):
        for name in ("root6", "keep_root6"):
            fresh, history = self.start(name)
            live = []
            self.assertTrue(self.step(fresh, live, history, 1))
            self.assertEqual(self.policy.last["root_blocks"], 94)
            self.assertEqual(self.policy.last["estimate"], 129)
            self.assertTrue(self.step(fresh, live, history, 1))
            self.assertEqual(self.policy.last["estimate"], 134)
            self.assertTrue(self.step(history, live, [], 1.25))
            self.assertEqual(self.policy.last["root_discount"], 16)
            self.assertFalse(self.step(history, live, [], 1.25))
            history.extend(self.pause(live[:2]))
            live = live[2:]
            self.assertTrue(self.step(history, live, [], 2.25))
            self.assertEqual(live[0].trajectory.group_id, live[1].trajectory.group_id)
            self.assertFalse(self.step(history, live, [], 2.25))
            self.assertEqual(len(live), 2)
            self.assertTrue(self.step(history, [], [], 3.2))
            self.assertEqual([s.trajectory.budgets for s in history], [(64,192)]*5)

    def test_revoke_discounts_on_stale_snapshot_or_preemption(self):
        for kwargs in (dict(age=151), dict(preemptions=1)):
            ready, paused = self.start()
            active = []
            self.step(ready, active, paused, 1)
            self.step(ready, active, paused, 1)
            self.assertFalse(self.step(paused, active, [], 1.25, **kwargs))
            self.assertFalse(self.policy.last["fresh"])
            for (full, price), dormant in zip(self.policy.last["candidates"],
                                               self.policy.last["dormant_roots"]):
                self.assertEqual(price, full+dormant)

    def test_drain_without_waiting_for_a_nonexistent_completion(self):
        left, pending = self.start()
        pending += self.pause(left)
        self.assertTrue(self.step(pending, [], [], 1, preemptions=1))
        self.assertEqual(self.policy.last["root_discount"], 0)
        with self.assertRaises(ValueError):
            factory("keep_unknown", 148, "on", self.spec)

    def test_order_seeds_and_mechanism(self):
        cfg=json.loads((ROOT/"configs/round6_supplement.json").read_bytes())
        self.assertEqual(cfg["controls"]["root_displacement_blocks"], DISPLACEMENT)
        jobs=schedule(cfg)
        self.assertEqual(len(jobs), 6)
        positions=Counter()
        adjacent=Counter()
        matrix=[]
        for job in jobs.values():
            matrix.append([(row[1],row[2]) for g in job["groups"] for row in g])
            for g in job["groups"]:
                for a,b in zip(g,g[1:]):
                    adjacent[a[1],a[2],b[2]]+=1
                for i, (rep, case, name, *_) in enumerate(g):
                    self.assertIsNotNone(factory(name, 148, "on", self.spec))
                    self.assertIn(rep, range(166,172))
                    positions[case, i, name]+=1
        self.assertEqual(len(positions), 72)
        self.assertEqual(set(positions.values()), {1})
        self.assertEqual(len(adjacent), 60)
        self.assertEqual(set(adjacent.values()), {1})
        self.assertEqual(matrix, [list(reversed(row)) for row in reversed(matrix)])
        self.assertIsInstance(factory("keep_root6", 148, "on", self.spec), Roots)
