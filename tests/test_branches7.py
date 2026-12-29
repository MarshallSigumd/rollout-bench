import unittest
from rollout_bench import branches7 as b
from rollout_bench.offline7 import selftest,BASE
from rollout_bench.study3 import states_for,load
from rollout_bench.dispatch5 import seed,advance,observe


class BranchTests(unittest.TestCase):
    def test_arithmetic(self):
        self.assertTrue(selftest())

    def snapshot(self, j=14, cap=148, mutate=None):
        raw = load(next(BASE.glob("roots-00/attempt-000/raw/*-long_tool-keep_root6.json.gz")))
        live = raw["trace"]["decisions"][j]
        states = {s.trajectory.id:s for s in states_for(load(BASE/"frozen/qwen.json.gz")["long_tool"],166)}
        for f in raw["tokens"]:
            if f["turn"]==1:
                advance(states[f["trajectory"]],f["output_ids"],f["observation"],True)
        active,ready,sleep = [[states[tag[0]] for tag in live[k]] for k in ("active","ready","sleeping")]
        m = b.Branch(cap,True,8,"E")
        m.known = set(states)
        m.completed.update(states)
        m.returned = set(states)-{s.trajectory.id for s in active+ready+sleep}
        m.raw = live["sample"]
        m.sent = {seed(s):m.raw["ns"] if str(seed(s)) not in m.raw["progress"] else 0 for s in active}
        m.since = {b.key(s):0 for s in ready}
        if mutate:
            mutate(m,active,ready,sleep)
        m.observe(observe(m.raw,active),sleep)
        m._handoff(ready,active,2)
        return m.last["v7"]

    def test_valid(self):
        v = self.snapshot()
        self.assertEqual((v["old"],v["validated"],v["shadow"]["E"],v["shadow"]["fourth"]),
                         (None,None,0,None))
        self.assertEqual(v["debt"][0],[31,31,0,3])
        self.assertEqual(self.snapshot(21)["shadow"]["L"],0)
        self.assertIsNone(self.snapshot(21,135)["shadow"]["L"])

    def test_boundaries(self):
        for f in (lambda m,a,q,u: m.raw.update(age_ms=151),
                  lambda m,a,q,u: m.raw.update(used=120),
                  lambda m,a,q,u: m.raw.update(preemptions=1),
                  lambda m,a,q,u: m.raw.update(progress={}),
                  lambda m,a,q,u: m.completed.pop(),
                  lambda m,a,q,u: m.sent.clear(),
                  lambda m,a,q,u: q.__delitem__(slice(1,None)),
                  lambda m,a,q,u: m.raw.update(progress={str(seed(s)):0 for s in a}),
                  lambda m,a,q,u: m.raw.update(progress={"1234":1}),
                  lambda m,a,q,u: setattr(m,"share_prefix",False)):
            v = self.snapshot(mutate=f)
            self.assertEqual(v["shadow"]["E"],v["validated"])
        v = self.snapshot(cap=171)
        self.assertTrue(v["old_fit"])
        self.assertEqual(v["shadow"]["E"],v["old"])

    def test_aged(self):
        v = self.snapshot(mutate=lambda m,a,q,u:m.bypass.update([b.key(q[1])]))
        self.assertEqual(v["shadow"]["E"],1)

    def test_requote(self):
        def fire(m,a,q,u):
            x = q.pop(0)
            a.append(x)
            m.sent[seed(x)] = m.raw["ns"]
        v = self.snapshot(mutate=fire)
        self.assertEqual(v["shadow"]["E"],0)
        self.assertIsNone(v["shadow"]["third"])
        self.assertIsNone(v["shadow"]["tool16"])
        self.assertEqual(v["prices"][0],148)
