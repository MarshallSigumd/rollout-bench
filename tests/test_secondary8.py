"""CPU-only tests for the fixed-trajectory R8 group and arrival audit."""
from collections import Counter
import unittest

from rollout_bench.secondary8 import (Request, Schedule, Promises, compare, deadline,
                                       examples, experiment, fit, forecast, observe, profile)


class GroupAndMixed(unittest.TestCase):
    def test_complete_reservations_and_one_change(self):
        one = Request("one",128,1024)
        self.assertEqual(one.price,72)
        self.assertEqual(2*one.price-1,143)
        self.assertEqual(143+one.price-63,152)
        live = {Request(str(k),n):s for k,(n,s) in
                enumerate(((256,192),(192,128),(192,128),(64,1)))}
        self.assertEqual(sum(v.price for v in live),112)
        a,b,c = Request("a",128),Request("b",64),Request("c",64)
        self.assertTrue(fit(live,a))
        self.assertFalse(fit(live,a,12))
        self.assertFalse(fit({**live,b:64},a))
        ref,trial = [forecast(live,[a,b,c],head) for head in (a,b)]
        self.assertEqual((ref.start[b],trial.start[b]),(1,0))
        self.assertEqual((trial.start[a],trial.start[c]),(1,64))
        with self.assertRaisesRegex(ValueError,"ineligible"):
            forecast({**live,b:64},[a],a)
        with self.assertRaisesRegex(ValueError,"single task"):
            forecast({},[a,Request("too_large",8192)],a)
        self.assertFalse(fit([Request(str(i),8,8) for i in range(8)],a))

    def test_three_examples_and_cumulative_bound(self):
        real,personal,pair = list(examples())
        self.assertEqual((real["long_end"],real["short_end"]),(192,254))
        self.assertEqual((personal["long_end"],personal["short_end"]),(208,208))
        self.assertEqual(personal["personal_ratios"][0],1.25)
        self.assertEqual((pair["long_end"],pair["short_end"]),(220,242))
        self.assertEqual(pair["individual_starts"],[10,10])
        self.assertEqual(pair["latest"],[19,28])
        self.assertEqual([r["blocks"] for r in pair["bands"]],[129,158])
        self.assertFalse(pair["all_fit"])

    def test_deadline_is_nonrolling_and_only_tightens(self):
        a,b = Request("long",100),Request("short",10)
        promises = Promises()
        promises.record(100,Schedule({a:0},200),{a:0},[a])
        self.assertEqual(promises.due[a],110)
        promises.tighten(110,Schedule({a:0},200),{a:10})
        self.assertEqual(promises.due[a],110)
        self.assertEqual(deadline(Schedule({a:0},200),a,10)+110,121)
        self.assertEqual(promises.first[a],(100,300))
        with self.assertRaisesRegex(ValueError,"second"):
            promises.record(110,Schedule({a:0},200),{a:10},[a])
        self.assertEqual(promises.override([b,a],[b],101,{a:1,b:0},Counter()),(True,None))
        self.assertEqual(promises.override([b,a],[a,b],110,{a:10,b:0},Counter()),(True,a))
        tighter = Promises()
        tighter.record(100,Schedule({a:0},200),{a:0},[a])
        tighter.tighten(101,Schedule({a:0},104),{a:1})
        self.assertEqual(tighter.due[a],105)
        # The original end can leave no slack even after a long wait.
        self.assertEqual(deadline(Schedule({a:0},100),a,300),0)

    def test_age_and_deadline_drain(self):
        a,b = Request("older",192),Request("newer",64,arrival=1800)
        ledger = Promises()
        self.assertEqual(ledger.override([a,b],[b],2,{a:1800,b:0},Counter({a:1})),(True,None))
        self.assertEqual(ledger.override([a,b],[a,b],2,{a:1799,b:0},Counter({a:1})),(False,None))
        ledger.due[a] = 2
        self.assertEqual(ledger.override([a,b],[b],2,{a:1,b:0},Counter()),(True,None))

    def test_invalid_signals_and_extra_occupancy(self):
        a = Request("a",192)
        calls = {"a":{"seed":1}}
        snapshot = dict(ns=6,step=1,phase="scheduled",age_ms=1,used=18,progress={"1":5},
                        preemptions=0)
        def probe(**k):
            return observe(dict(ns=7,sample={**snapshot,**k}),[a],calls,{a:3},5)
        self.assertTrue(probe()[1])
        self.assertEqual(probe(used=22)[2],4)
        for changed,why in [({"progress":{}},"missing"),({"progress":{"1":0}},"reported_zero"),
                            ({"progress":{"1":2}},"regression"),({"progress":{"1":192}},"bounds"),
                            ({"progress":{"1":5,"2":4}},"identity"),({"ns":4},"clock"),
                            ({"ns":8},"clock"),({"age_ms":151},"clock"),({"age_ms":None},"clock"),
                            ({"preemptions":1},"preemption"),({"used":10},"low")]:
            with self.subTest(why=why, sample=changed):
                _,trusted,_,reasons = probe(**changed)
                self.assertFalse(trusted)
                self.assertIn(why,reasons)
        self.assertIn("missing",observe(dict(ns=7,sample=None),[a],calls,{},5)[3])

    def test_useful_advance_and_skew_veto(self):
        # Unit time for this constructed positive control, no empirical speed claim.
        cal = dict(dt={(f,i):1 for f in (False,True) for i in range(1,5)},lag=2)
        a,b = Request("long",128),Request("short",64)
        def check(rem):
            live = {Request(str(i),n):t for i,(n,t) in
                    enumerate(((256,208),(192,144),(192,144),(64,rem)))}
            return experiment(live,[a,b],a,b,2,{x:0 for x in [a,b,*live]},
                              {Request("done",256):100},cal,Promises())[0]
        result = check(8)
        self.assertEqual(result["gain_steps"],[7,6])
        self.assertTrue(result["class_fit"])
        self.assertFalse(result["violations"])
        self.assertIn("timing",check(2)["violations"])
        self.assertIn("deadline",check(32)["violations"])

    def test_nonuniform_costs_and_non_live_profile(self):
        a,b,c = Request("a",192,304),Request("b",192,240),Request("c",64)
        self.assertEqual((a.price,b.price),(31,27))
        base = forecast({},[a,b,c],a)
        levels,_,safe = profile({},base,c,{a:0,b:0})
        self.assertTrue(safe)
        self.assertEqual(levels[0]["bands"],{192:58})
        self.assertEqual(levels[0]["blocks"],79)

    def test_zero_denominators_are_undefined(self):
        rows = [dict(job=i,n=0) for i in range(4)]
        self.assertEqual(compare(rows,rows,"n")["status"],"no_new")
        other = [dict(x,n=1) for x in rows]
        self.assertEqual(compare(other,rows,"n")["status"],"undefined")
        self.assertIsNone(compare(rows,rows,"n")["ratio"])


if __name__=="__main__":
    unittest.main()
