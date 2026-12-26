"""Early release estimates never modify the plan, prompt or generation budget."""
import json
import unittest

from rollout_bench.decision_check import check_decisions
from rollout_bench.round3_audit import analyze
from rollout_bench.round4_extra_stats import validate_design
from rollout_bench.round4_followup import jobs, protocol
from rollout_bench.runner import State
from rollout_bench.study3 import ROOT, load, states_for
from rollout_bench.study4 import windows4
from rollout_bench.wave import Wave, budget, release_plan
from rollout_bench.workloads import Trajectory


def mixed(reverse=False):
    lengths = [192,64,192,64,128,256,64,64]
    return [State(Trajectory(str(i),str(i),0,[i]*272,(n,),i),[])
            for i,n in enumerate(lengths[::-1] if reverse else lengths)]


def submit(p,ready,active,now=0):
    idx = p.choose_at(ready,active,now)
    if idx is not None:
        active.append(ready.pop(idx))
    return idx


class WaveTest(unittest.TestCase):
    @unittest.skipUnless((ROOT/"experiments/round4-wave/protocol.json").exists(),"archive")
    def test_wave_audit_distinguishes_demand_from_actual_and_requires_registered_design(self):
        folder=ROOT/"experiments/round4-wave/wave-qwen"
        meta=json.loads((folder/"manifest.json").read_bytes())
        case=next(c for c in meta["cases"] if c["name"]=="mixed_c8")
        plan=load(folder/"plans.json.gz")["mixed_c8"]
        raw=load(folder/"raw/17-mixed_c8-wave.json.gz")
        ans=load(folder/"answers.json.gz")[raw["window"]]
        summary,series,_=analyze(meta,case,plan,raw,ans)
        self.assertEqual((summary["release_full_demand"],summary["release_estimate"],
                          max(t[2] for t in series),summary["release_excess"]),(158,145,142,0))
        self.assertGreater(max(t[1] for t in series),meta["pool"])
        with self.assertRaisesRegex(ValueError,"unexpected release route"):
            analyze(dict(meta,design="main"),case,plan,raw,ans)
        raw["trace"]["decisions"][0]["detail"]["estimate"]-=1
        with self.assertRaisesRegex(ValueError,"decision detail"):
            analyze(meta,case,plan,raw,ans)

    def test_two_releases_and_full_budget(self):
        for reverse in (True,False):
            ready,active = mixed(reverse),[]
            plan = release_plan(ready,8,148,16)
            self.assertEqual(plan,dict(width=2,waves=2,long_count=4,estimate=145,full=158))
            policy = Wave(148,16,True,8)
            while submit(policy,ready,active) is not None:
                pass
            self.assertEqual(list(map(budget,active)),[256,192,192,128,64,64])
            self.assertEqual(policy.last["reason"],"wave_wait")
            self.assertEqual(policy.stats()["native_demand_peak"],158)
            done = []
            for i in range(2):
                done.append(active.pop(4))
                self.assertIsNotNone(submit(policy,ready,active,1+i*.001))
            self.assertFalse(ready)
            self.assertEqual(sorted(map(budget, done+active)),[64]*4+[128,192,192,256])
            self.assertEqual(sum(map(budget,done+active)),1024)
            self.assertTrue(all(len(s.prompt)==272 for s in active+done))

    def test_rejects_unsafe_or_shared_batches(self):
        for limit,pool in ((8,144),(8,212),(7,148)):
            self.assertIsNone(release_plan(mixed(),limit,pool,16))
        for change in ("shared","unequal","multi","later"):
            r=mixed()
            if change=="shared":
                r[0].prompt[:16]=r[1].prompt[:16]
            if change=="unequal":
                r[4].prompt.pop()
            if change=="multi":
                r[0].observations.append([2])
            if change=="later":
                r[0].turn=2
            self.assertIsNone(release_plan(r,8,148,16))
        p=Wave(148,16,False,8)
        submit(p,mixed(),[])
        self.assertEqual(p.route,"reserve")

    def test_new_arrivals_drain_before_resuming(self):
        p=Wave(148,16,True,8)
        r,active=mixed(),[]
        for _ in range(6):
            self.assertIsNotNone(submit(p,r,active))
        r.append(State(Trajectory("new","new",0,[31]*272,(64,),7),[]))
        self.assertIsNone(submit(p,r,active))
        self.assertEqual((p.route,p.stream,p.last["reason"]),("reserve",True,"full"))
        self.assertIsNotNone(submit(p,r,active[:4],2.5))

    def test_rotation_and_frozen_protocol(self):
        rows=[]
        for spec in jobs("release"):
            meta=dict(spec,cases=[{"name":c} for c in spec["cases"]])
            for c,i,arm,w in windows4(meta):
                rows.append(dict(job=spec["job"],scenario=c["name"],repeat=i,strategy=arm,
                                 cache_salt=(spec["job"],w)))
        validate_design(rows,"release")
        self.assertEqual((len(rows),min(r["repeat"] for r in rows)),(108,17))
        self.assertIn("wave",protocol("release"))
        self.assertNotIn("wave",protocol())

    @unittest.skipUnless((ROOT/"experiments/round4/main-qwen/plans.json.gz").exists(),"archive")
    def test_unchanged_main_decisions_and_tool_gate(self):
        src=ROOT/"experiments/round4/main-qwen"
        plans=load(src/"plans.json.gz")
        from rollout_bench.study4 import cases4
        cases=cases4()
        for case in ("four","grouped","random","fanout","multi_eos","compact","independent"):
            for rep in range(1,11):
                raw=load(src/f"raw/{rep:02d}-{case}-adaptive.json.gz")
                check_decisions(plans[case],cases[case],rep,"wave",148,"on",
                                dict(raw,strategy="wave"))
        for name,guard in (("tool_wait",False),("multi_eos",True)):
            p=Wave(148,16,True,8)
            submit(p,states_for(plans[name],1),[])
            self.assertEqual(p.history,guard)
