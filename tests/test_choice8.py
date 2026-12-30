import unittest
from copy import deepcopy
from rollout_bench.choice8 import Choice,observe8,credit,decide,seed,quote
from rollout_bench.offline8 import R7,constructed,states_for,load,advance,inspect
from rollout_bench.metrics8 import order_stats,contrast,stage_result
from rollout_bench.matrix8 import design,rotate


class Safety(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.plan = load(R7/"frozen"/"qwen.json.gz")["partial7"]
        cls.raw = load(next(R7.glob("unequal-00/*/raw/*partial7-V.json.gz")))

    def test_faults(self):
        s = states_for(self.plan,280)[0]
        k = seed(s)
        a = dict(ns=10,step=3,phase="scheduled",used=0,progress={},age_ms=150,preemptions=0)
        def check(prev=None,**kw):
            return observe8(dict(a,**kw),[s],prev or {},{k:10},148,36,False)
        self.assertEqual(check(),(["new"],[],0))
        self.assertEqual(check(progress={k:0}),(["zero"],[],0))
        self.assertEqual(check(ns=11)[0],["old"])
        self.assertEqual(check({k:0})[0],["old"])
        self.assertEqual(check(ns=20,progress={k:1})[0],["decode"])
        self.assertEqual(check(used=49)[2],13)
        for kw in (dict(ns=0),dict(ns=9,progress={k:1}),dict(step=-1),dict(age_ms=-1),
                   dict(used=-1),dict(used=149),dict(used=37),dict(preemptions=1),
                   dict(age_ms=150.001),dict(progress={k:65}),dict(progress={k:-1}),
                   dict(progress={k+42:0}),dict(progress={k:0,str(k):0}),dict(phase="unknown")):
            self.assertTrue(check(**kw)[1],kw)
        for prev in ({"step":4},{"ns":11},{k:2}):
            self.assertTrue(check(prev,progress={k:1})[1])
        self.assertTrue(observe8(None,[s],{},{},148,36,False)[1])
        self.assertTrue(observe8(a,[s,s],{},{},148,36,False)[1])
        self.assertTrue(observe8(a,[s],{},{},148,36,True)[1])
        self.assertEqual(quote(140,16,18,2,9),149)
        self.assertEqual(quote(140,16,18,1),156)

    def test_interval(self):
        for name in ("S18","D18"):
            self.assertEqual([credit(name,True,True,n) for n in range(8)],[16]*3+[18]+[16]*4)
            self.assertEqual(credit(name,False,True,3),0)
            self.assertEqual(credit(name,True,False,3),16)
        self.assertEqual(credit("V18",True,False,1),18)
        self.assertEqual(credit("S16",True,True,3),16)

    def test_chance_commit_and_miss(self):
        states = states_for(self.plan,280)
        for s in states:
            advance(s,[99]*64,s.observations[0],True)
        q = states[1:]
        a = dict(ns=10,step=3,phase="released",used=0,progress={},age_ms=0,preemptions=0)
        def make(name):
            p = Choice(148,8,name)
            p._start(states)
            p.completed = p.known.copy()
            p.returned.add(states[0].trajectory.id)
            p.returns.append((states[0].trajectory.id,states[0].trajectory.group_id))
            return p
        for name,index in (("S18",3),("D18",0)):
            p = make(name)
            j = decide(p,q,[],0,[],a)
            self.assertEqual(j,index)
            self.assertFalse(p.assigned)
            self.assertEqual(len(p.returns),1)
            p.commit(q[j])
            self.assertEqual(len(p.returns),2)
            self.assertTrue(p.assigned)
            self.assertEqual(p.last["v8"]["v"],0)
            self.assertEqual(sum(p.bypass.values()),j)
        p = make("S18")
        self.assertEqual(decide(p,q[:-1],[],0,q[-1:],a),0)
        self.assertFalse(p.last["v8"]["hit"])
        self.assertEqual(decide(p,q,[],0,[],a),0)
        self.assertFalse(p.last["v8"]["chance"])
        p = make("S18")
        self.assertIsNone(decide(p,q,[],0,[],dict(a,used=148)))
        self.assertFalse(p.used_chance)
        p = make("S18")
        p.since[(q[0].trajectory.id,2)] = 0
        p.bypass[(q[0].trajectory.id,2)] = 1
        self.assertEqual(decide(p,q,[],2,[],a),0)
        self.assertIn("age",p.last["v8"]["misses"])

    def test_original(self):
        d = inspect(self.raw,self.plan)
        self.assertEqual(d["G"],192)
        self.assertEqual(d["fourth"]["state"],["new"])
        self.assertEqual(d["second"]["trials"],[1,0])
        self.assertEqual(d["fourth"]["minima"][1:4],[149,148,147])
        self.assertEqual(constructed()[2]["ranking"]["upper_U"],0)

    def test_matrix(self):
        jobs = design([255]*12)
        for j in jobs.values():
            if j["series"]=="confirm":
                a,b = j["positions"]
                self.assertEqual([j["groups"][0][i][2] for i in (a,b)],["D16","S16"])
        for k in range(4):
            self.assertEqual(sorted(x["wait_ms"] for x in rotate(self.plan,k,True)),
                             [0]*2+[250]*4+[500]*2)
        for i in range(8):
            self.assertEqual(len({rotate(self.plan,k)[i]["group_id"] for k in range(4)}),4)

    def test_steps_and_gate(self):
        self.assertEqual(order_stats([dict(first_step=x) for x in (10,11,17,14,19,22,22,23)])[1],3)
        x = dict(total=600,hit=True,assigned=True,executed=True,valid=True,offer=True,
                 deny=True,safe=True,job="one",case="fixed0",first="a",first_hashes={},return_hashes={},
                 state_hash="v",pos=1,second="b",G=0,arm="S16")
        y = dict(x,arm="D16",G=96,pos=2,second="c",total=601)
        self.assertTrue(contrast([x,y])["success"])
        for key,value in (("total",600),("G",95),("second","b"),("safe",False),("deny",False),
                          ("valid",False),("executed",False),("assigned",False),("hit",False)):
            self.assertFalse(contrast([x,dict(y,**{key:value})])["success"])
        launches = [dict(job=i,flags="",duration=1) for i in range(4)]
        primary = [dict(contrast([x,y]),case=f"fixed{i}",success=i<2) for i in range(4)]
        rotated = [dict(contrast([x,y]),case=f"rotate{i}") for i in range(4)]
        self.assertFalse(stage_result("dev",launches,[],primary+rotated)["passed"])
