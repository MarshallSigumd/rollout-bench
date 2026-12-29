"""Synthetic snapshots against the original frozen token plans. No engine required."""
import unittest

from rollout_bench.dispatch5 import advance, decide, make_policy, seed
from rollout_bench.engine6 import ORIGINAL
from rollout_bench.loads6 import catalog6
from rollout_bench.plans5 import spec5
from rollout_bench.study3 import load, states_for
from rollout_bench.study6 import factory
from rollout_bench.tide import LEGACY, factory6


def sample(used=0, progress=None, age=0., pre=0):
    return dict(used=used, progress=progress or {}, preemptions=pre, age_ms=age)


class TestTide(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cases = catalog6()
        cls.plans = {k: load(ORIGINAL / (k+".json.gz")) for k in ("qwen", "qwen3b")}

    def opening(self, name, arm="tide", *, model="qwen", pool=None, apc="on",
                count=None, phase="formal"):
        spec = spec5(self.cases[name])
        plan = self.plans[model][name]
        ready = [s for s, row in zip(states_for(plan, 100), plan) if row["arrival_ms"] == 0]
        pool = pool or (148 if model == "qwen" else 1536)
        policy = factory(phase)(arm, pool, apc, spec)
        live = []
        for _ in range(count or spec.concurrency):
            if not ready:
                break
            i = decide(policy, ready, live, 0., [], sample())
            if i is None:
                break
            live.append(ready.pop(i))
        return policy, ready, live

    def test_legacy_selection_and_unknown_mode(self):
        spec = spec5(self.cases["four"])
        for arm in LEGACY:
            with self.subTest(arm=arm):
                old = make_policy(arm, 148, "on", spec)
                new = factory6(arm, 148, "on", spec)
                self.assertIs(type(new), type(old))
                states = states_for(self.plans["qwen"]["four"], 100)
                self.assertEqual(decide(new, states, [], 0., [], sample()),
                                 decide(old, states, [], 0., [], sample()))
                if old is not None:
                    self.assertEqual(new.stats(), old.stats())
        with self.assertRaisesRegex(ValueError, "unknown policy"):
            factory6("unknown", 148, "on", spec)

    def test_routing_by_visible_pressure(self):
        for name, route, options in (
            ("mixed_c8", "cohort", {}), ("independent", "native", {}),
            ("four", "affinity", {}), ("four", "native", {"pool": 511}),
            ("four", "span", {"apc": "off"}), ("four", "opening", {"arm": "no_route"}),
            ("grouped", "opening", {}), ("multi_eos", "return", {}),
            ("multi_eos", "cohort", {"arm": "no_handoff"}), ("tool_wait", "affinity", {}),
            ("stream_front", "arrivals", {}), ("stream_front", "cohort", {"arm": "no_arrival"}),
            ("shared_c32", "opening", {"model": "qwen3b"}),
            ("long_c32", "wave", {"model": "qwen3b"}),
            ("mixed_c32", "cohort", {"model": "qwen3b"}),
            ("tool_c32", "cohort", {"model": "qwen3b"}),
            ("independent_c32", "native", {"model": "qwen3b"}),
        ):
            with self.subTest(case=name, options=options):
                p, _, _ = self.opening(name, count=1, **options)
                self.assertEqual((p.last["route6"], p.stats()["route"]), (route, route))

    def test_width_ablation_and_pilot_keep_the_same_work(self):
        for arm, spill in (("tide", 0), ("after6", 0), ("reserve6", 0),
                           ("pair6", 2), ("triple6", 3), ("no_width", 4)):
            with self.subTest(arm=arm):
                p, ready, live = self.opening("grouped", arm)
                self.assertEqual(len(live), 4+spill)
                self.assertEqual(p.stats()["delegate"]["cold_submissions"], spill)
                self.assertEqual(len({seed(s) for s in ready+live}), 16)
                self.assertEqual(sum(s.trajectory.budgets[0] for s in ready+live), 2048)
        _, _, pilot = self.opening("grouped", phase="pilot")
        self.assertEqual(len(pilot), 7)

    def test_cold_exploration_stops_on_stale_or_preempted_snapshot(self):
        for snap in (None, sample(125, age=151), sample(125, pre=1)):
            with self.subTest(snap=snap):
                p, ready, live = self.opening("grouped", "no_width", count=5)
                self.assertEqual(p.last["reason"], "cold")
                self.assertGreater(p.last["full"], 148)
                self.assertIsNone(decide(p, ready, live, .4, [], snap))
                self.assertFalse(p.child.burst)
                self.assertEqual(p.stats()["delegate"]["cold_submissions"], 1)

    def test_dynamic_release_needs_progress_and_room(self):
        for arm, age, used, admit in (("tide", 150, 79, True), ("tide", 151, 79, False),
                                      ("tide", 0, 120, False), ("reserve6", 0, 79, False)):
            with self.subTest(arm=arm, age=age, used=used):
                p, ready, live = self.opening("grouped", arm)
                live = live[-2:]
                progress = {seed(s): n for s, n in zip(live, (114, 112))}
                i = decide(p, ready, live, 1., [], sample(used, progress, age))
                self.assertEqual(i, 0 if admit else None)
                if admit:
                    self.assertEqual(p.last["reason"], "release")
                    self.assertEqual(p.last["release_steps"], 14)
                    self.assertEqual((p.last["full"], p.last["estimate"]), (152, 146))

    def test_dormant_siblings_share_history_but_not_incomplete_tails(self):
        for arm, n, expected in (("tide", 6, None), ("nearest6", 6, None),
                                 ("queue6", 6, 0), ("no_handoff", 4, None)):
            with self.subTest(arm=arm):
                p, ready, sleepers = self.opening("long_tool", arm)
                self.assertEqual(len(sleepers), n)
                for k, s in enumerate(sleepers):
                    advance(s, [k+1]*64, s.observations[0], True)
                self.assertEqual(decide(p, ready, [], 1., sleepers, sample()), expected)
                if arm == "tide":
                    # One common block, 31 per prompt and three private blocks
                    # per sample. The last generated position has no KV.
                    self.assertEqual(p.last["history_blocks"], 1+3*31+6*3)
                    self.assertEqual((p.last["partial_blocks"], p.last["due"]), (6, 24))
                    self.assertEqual(p.last["reason"], "protect")

    def test_one_completed_return_can_buy_only_two_private_suffixes(self):
        p, ready, sleepers = self.opening("multi_eos")
        for k, s in enumerate(sleepers):
            advance(s, [k+1]*(64 if k < 2 else 48), s.observations[0], True)
        # Force a choice between fresh first turns and two ready revisits.
        ready.extend(sleepers[:2])
        sleepers = sleepers[2:]
        live = []
        for at in (1., 1.01):
            i = decide(p, ready, live, at, sleepers, sample())
            self.assertEqual(i, 2)
            self.assertEqual(p.last["reason"], "resume")
            live.append(ready.pop(i))
        self.assertIsNone(decide(p, ready, live, 1.1, sleepers, sample()))
        self.assertEqual(p.last["private_allowance"], 0)
        live.pop(0)
        progress = {seed(live[0]): 4}
        for at, snap in ((2., None), (2.1, sample(39, progress, age=151)),
                         (2.2, sample(39, {seed(live[0]): 193}))):
            self.assertIsNone(decide(p, ready, live, at, sleepers, snap))
            self.assertEqual(p.last["private_allowance"], 0)
            self.assertEqual(p.last["candidates"][0], (85, 155))
        self.assertEqual(decide(p, ready, live, 2.3, sleepers, sample(39, progress)), 0)
        self.assertEqual(p.last["reason"], "bounded")
        self.assertEqual((p.last["returned"], p.last["private_allowance"]), (1, 8))
        self.assertEqual((p.last["full"], p.last["estimate"]), (85, 147))

    def test_short_online_arrivals_do_not_bypass_an_aged_task(self):
        p, _, live = self.opening("stream_front")
        ready = states_for(self.plans["qwen"]["stream_front"], 100)[4:]
        live.append(ready.pop(0))
        progress = {seed(s): 15 for s in live}
        for snap in (None, sample(90), sample(90, progress, age=151)):
            self.assertIsNone(decide(p, ready, live, .3, [], snap))
        self.assertEqual(decide(p, ready, live, .4, [], sample(90, progress)), 1)
        self.assertEqual(p.last["reason"], "short")
        self.assertEqual((p.last["full"], p.last["estimate"]), (154, 129))
        self.assertEqual(ready.pop(1).trajectory.budgets, (64,))
        self.assertEqual(decide(p, ready, live, 2.2, [], sample(90, progress)), 0)
        self.assertEqual(ready[0].trajectory.budgets, (128,))
        self.assertEqual(p.stats()["max_bypassed"], 1)

    def test_preemption_cancels_arrival_overlap_until_window_end(self):
        p, _, live = self.opening("stream_tail")
        ready = states_for(self.plans["qwen"]["stream_tail"], 100)[4:]
        live.append(ready.pop(0))
        ready = ready[-1:]
        progress = {seed(s): 15 for s in live}
        for pre in (1, 0):
            self.assertIsNone(decide(p, ready, live, .4, [], sample(90, progress, pre=pre)))
            self.assertFalse(p.last["fresh"])
        self.assertEqual(decide(p, ready, [], 1., [], None), 0)


if __name__ == "__main__":
    unittest.main()
