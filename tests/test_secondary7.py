"""CPU tests for the independent R7 width and online-order controls."""
import json
import unittest

from rollout_bench.adaptive import budget
from rollout_bench.dispatch5 import decide, seed
from rollout_bench.engine6 import ORIGINAL
from rollout_bench.loads6 import catalog6
from rollout_bench.plans5 import spec5
from rollout_bench.runner import State
from rollout_bench.secondary7 import SECONDARY7, WIDTH, factory
from rollout_bench.study3 import load, states_for
from rollout_bench.workloads import Trajectory


def snap(live=(), counts=(), used=0, age=0, pre=0):
    return dict(progress={seed(s): n for s,n in zip(live, counts)},
                used=used, age_ms=age, preemptions=pre)


def demand(items, shared=True):
    # Rebuild literal token prefixes independently from PrefixIndex.
    paths = [set(tuple(s.prompt[:end]) for end in range(16, len(s.prompt), 16))
             if shared else set() for s in items]
    return len(set().union(*paths)) + sum(
        (len(s.prompt)+budget(s)+14)//16-len(path) for s,path in zip(items, paths))


class Secondary7(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.plans = load(ORIGINAL/"qwen.json.gz")
        cls.spec = spec5(catalog6()["grouped"])

    def make(self, mode, pool=148, apc="on"):
        return factory(mode, pool, apc, self.spec)

    def setUp(self):
        self.grouped = states_for(self.plans["grouped"], 201)
        self.live = self.grouped[:1]
        self.other = self.grouped[4:8]

    def test_sort_only_visible_and_stable(self):
        p = self.make("sorted7")
        x = self.grouped
        ready = [x[8], x[6], x[5]]
        self.assertEqual(decide(p, ready, [], 0, [], None), 1)
        self.assertEqual(p.last["order7"], [1,2,0])
        self.assertEqual(decide(p, ready+[x[0]], [], .1, [], None), 3)
        self.assertEqual(ready, [x[8], x[6], x[5]])
        self.assertIsNone(decide(p, ready, x[:8], .2, [], None))
        self.assertIsNone(self.make("baseline"))
        with self.assertRaises(ValueError):
            self.make("unknown7")

    def test_even_one_more_call_exceeds_148(self):
        self.assertEqual(demand(self.live+self.other[:1]), 143)
        live = self.live+self.other[:1]
        self.assertEqual(demand(live+self.other[1:2]), 152)
        sample = snap(live, [126, 126], used=143)
        for mode in (*WIDTH, "full7"):
            p = self.make(mode)
            self.assertIsNone(decide(p, self.other[1:], live, 1, [], sample))
            self.assertEqual(p.last["candidates"][0][0], 152)
            self.assertEqual(p.last["hard7"], [])
        p = self.make("width7")
        self.assertIsNone(decide(p, self.other, self.live, 1, [], snap(self.live,[112],78)))
        self.assertEqual(p.last["excess"], 7)

    def test_four_independent_switches(self):
        p = self.make("width7")
        self.assertIsNone(decide(p, self.other, self.live, 1, [], snap(self.live,[111],71)))
        self.assertEqual(p.last["shadows7"]["norelease7"], 0)
        sample = snap(self.live, [112], 71, 150)
        self.assertEqual(decide(p, self.other, self.live, 2, [], sample), 0)
        self.assertEqual(p.last["group_steps7"], 16)
        self.assertEqual(p.last["width7"][0]["whole"], 170)
        self.assertEqual(p.last["width7"][0]["margin"], 3)
        # 72 live + ceil((1,024+16+1)/16) - one shared block.
        self.assertEqual(p.last["width7"][0]["peak"], 137)
        self.assertIsNone(p.last["shadows7"]["whole7"])
        p = self.make("width7", pool=145)
        self.assertIsNone(decide(p, self.other, self.live, 2, [], sample))
        self.assertEqual(p.last["shadows7"]["nomargin7"], 0)
        p = self.make("width7")
        self.assertEqual(decide(p, self.other+[self.grouped[1]], self.live, 2, [], sample), 4)
        self.assertEqual(p.last["shadows7"]["nosibling7"], 0)

    def test_reported_zero_missing_and_revocation(self):
        for sample, state in ((None, "missing"), (snap(), "missing"),
                              (snap(self.live,[0],64), "reported_zero"),
                              (snap(self.live,[128],72), "invalid"),
                              (snap(self.live,[117],1), "decode"),
                              (snap(self.live,[117],72,151), "decode"),
                              (snap(self.live,[116],72,0,1), "decode")):
            p = self.make("width7")
            self.assertIsNone(decide(p, self.other, self.live, 1, [], sample))
            self.assertEqual(p.last["states7"], [state])
            self.assertFalse(p.last["fresh"])
        p = self.make("width7")
        self.assertIsNone(decide(p, self.other, self.live, 1, [], snap(self.live,[118],72,0,1)))
        self.assertIsNone(decide(p, self.other, self.live, 2, [], snap(self.live,[119],72)))
        p = self.make("width7")
        decide(p, self.other, self.live, 1, [], snap(self.live,[117],72))
        self.assertIsNone(decide(p, self.other, self.live, 2, [], snap(self.live,[116],72)))
        self.assertEqual(p.last["states7"], ["regressed"])

    def test_label_alone_cannot_grant_shared_capacity(self):
        x = self.grouped[2]
        x.prompt[0] += 1
        p = self.make("width7")
        self.assertIsNone(decide(p, [x], self.live, 0, [], snap()))
        self.assertEqual(p.last["candidates"], [(144,0)])
        self.assertFalse(p.last["width7"][0]["sibling"])
        p = self.make("full7", apc="off")
        self.assertEqual(decide(p, [self.grouped[1]], self.live, 0, [], snap()), 0)
        self.assertEqual(p.last["full"],144)

    def test_mixed_priority_and_fill_one(self):
        x = states_for(self.plans["mixed_c8"], 202)
        live = [x[5]]
        ready = [x[4], x[0], x[1], x[3]]
        for mode, expected in (("neutral7",0), ("short7",2), ("age7",1), ("fill7",1)):
            p = self.make(mode)
            self.assertEqual(decide(p, ready, live, 0, [], snap(live,[192],29)), expected)
        p = self.make("age7")
        decide(p, ready, live, 0, [], snap())
        self.assertEqual(decide(p, ready, live, .3, [], snap()), 2)
        p = self.make("fill7")
        self.assertEqual(decide(p, ready, live, 0, [], snap(live,[191],29)), 2)
        live.append(ready.pop(2))
        self.assertEqual(decide(p, ready, live, .1, [], snap(live,[192,1],47)), 1)
        self.assertEqual(p.last["fills7"], [])
        self.assertEqual(p.last["filler7"], (live[1].trajectory.id,1))
        # If a single-step prefill would displace decode, do not call it fill.
        wide = State(Trajectory("wide","wide",0,[1]*2048,(32,),42), [])
        p = self.make("fill7",pool=512)
        self.assertEqual(decide(p, [ready[0],wide], live[:1], 0, [], snap(live,[120],25)), 0)

    def test_replay_drains_and_reprices_the_whole_active_set(self):
        for case in ("grouped", "four", "mixed_c8", "mixed_odd"):
            for mode in SECONDARY7:
                for apc in ("on", "off"):
                    with self.subTest(case=case, mode=mode, apc=apc):
                        p, replay = [self.make(mode, apc=apc) for _ in range(2)]
                        ready = states_for(self.plans[case], 203)
                        active, step = [], 0
                        while ready:
                            step += 1
                            self.assertLess(step, 80)
                            if len(active) == self.spec.concurrency:
                                active.pop(0)
                            sample = snap(active, [budget(s)-2 for s in active],
                                          min(148, demand(active, apc=="on")))
                            i = decide(p, ready, active, step*.02, [], sample)
                            j = decide(replay, ready, active, step*.02, [],
                                       json.loads(json.dumps(sample)))
                            self.assertEqual((i, p.last), (j, replay.last))
                            if i is None:
                                self.assertTrue(active)
                                active.pop(0)
                            else:
                                active.append(ready.pop(i))
                                if mode != "sorted7":
                                    self.assertEqual(p.last["full"], demand(active, apc=="on"))
                                    self.assertLessEqual(p.last["charged7"],148)
                        self.assertEqual(p.stats(), replay.stats())
                        self.assertEqual(p.stats()["admission_admitted"],len(self.plans[case]))


if __name__ == "__main__":
    unittest.main()
