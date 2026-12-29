import unittest
from copy import deepcopy

from rollout_bench.replay6 import SOURCE, Paths, charge, opportunities, quote, revisits
from rollout_bench.study3 import load


def question(i):
    return [0]*16 + [i]*496


class ScopeTests(unittest.TestCase):
    def setUp(self):
        self.paths = Paths()
        self.pairs = [[self.paths.call(str(i)+str(j), question(i), 64)
                       for j in (0,1)] for i in (1,2,3,4)]

    def test_pair_reservations_and_fallback(self):
        active = self.pairs[0] + self.pairs[1]
        self.assertEqual(charge(active)[0],81)
        self.assertEqual(charge(active+self.pairs[2])[0],121)
        self.assertEqual(charge(active+self.pairs[2]+self.pairs[3])[0],161)
        q = quote(active,self.pairs[2],[],148,8,True,True,0)
        self.assertEqual((q["full"],q["near"],q["pair"]),(193,193,133))
        self.assertFalse(q["full_fit"])
        self.assertTrue(q["pair_fit"])
        for limit,reliable,excess in [(5,True,0),(8,False,0),(8,True,30)]:
            fallback = quote(active,self.pairs[2],[],148,limit,True,reliable,excess)
            self.assertFalse(fallback["pair_fit"])

    def test_shared_roots_and_causal_ranking(self):
        a = self.paths.pending("a",question(1),[5]*64,.1,False)
        b = self.paths.pending("b",question(1),[6]*64,.2,True)
        self.assertEqual((len(a.path),a.roots,a.tail),(35,32,16))
        def compare(items):
            return quote([],self.pairs[2],items,148,8,True,True,0)
        r = compare([a,b])
        self.assertEqual(r,compare([b,a]))
        self.assertEqual(r["nearest"],"b")
        self.assertEqual(r["idle_extra"],37)
        self.assertEqual(r["idle_roots"],31)
        self.assertEqual(r["tail_tokens"],32)
        self.assertEqual(r["next_extra"],34)
        self.assertEqual(quote([],self.pairs[0],[a,b],148,8,True,True,0)["idle_extra"],7)

    def test_tail_exposure_respects_root_floor(self):
        histories = [self.paths.pending(str(i)+str(j),question(i),[5+j]*64,.3,False)
                     for i in (1,2,3) for j in (0,1)]
        q=quote([],self.pairs[3],histories,148,8,True,True,0)
        self.assertEqual(q["pair"],146)
        self.assertTrue(q["pair_fit"])
        self.assertFalse(q["full_fit"])
        self.assertEqual(q["pair_tail_blocks_exposed"],16)
        self.assertFalse(quote([],self.pairs[3],histories,145,8,True,True,0)["pair_fit"])

    def test_future_answers_do_not_change_opening(self):
        root=SOURCE/"formal"
        case=root/"qwen-main/raw/040-multi_eos-cohort.json.gz"
        if not case.exists():
            self.skipTest("requires round 5 sample")
        raw=load(case)
        plan=load(root/"frozen/qwen.json.gz")["multi_eos"]
        raw["trace"]["decisions"]=[d for d in raw["trace"]["decisions"] if d["at"]<.05]
        initial=list(opportunities(raw,plan,8,148))
        changed=deepcopy(raw)
        for answer in changed["tokens"]:
            answer["output_ids"]=[0]
            answer["observation"]=[1]
        for row in plan:
            row["wait_ms"]+=500
            row["budgets"][1]=512
        self.assertEqual(initial,list(opportunities(changed,plan,8,148)))
        self.assertTrue(any(e["pair_open"] for e in initial))
        raw["trace"]["decisions"][0]["detail"]["candidates"][0][3]+=1
        with self.assertRaises(ValueError):
            list(opportunities(raw,plan,8,148))

    def test_observed_loss_cannot_be_reclassified_as_tail(self):
        root=SOURCE/"formal"
        case=root/"qwen-main/raw/040-multi_eos-affinity.json.gz"
        if not case.exists():
            self.skipTest("requires round 5 sample")
        raw=load(case)
        plan=load(root/"frozen/qwen.json.gz")["multi_eos"]
        calls,_=revisits(raw,plan)
        self.assertEqual(len(calls),8)
        self.assertEqual(sum(r["tail"] for r in calls),128)
        self.assertGreater(sum(r["overwritten"] for r in calls),0)
        for r in calls:
            self.assertEqual(r["refill"],r["tail"]+r["resident"]+r["by_first"]+r["by_return"])
        next(r for r in raw["requests"] if r["turn"]==2)["history_refill_tokens"]+=16
        with self.assertRaises(ValueError):
            revisits(raw,plan)


if __name__=="__main__":
    unittest.main()
