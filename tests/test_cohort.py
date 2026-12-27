"""Deterministic stress, no dependency on CUDA or wall time."""
import json
import unittest
from collections import Counter
from rollout_bench.arrival5 import event_replay
from rollout_bench.cohort import Cohort
from rollout_bench.dispatch5 import decide, make_policy, observe
from rollout_bench.plans5 import CONFIG, catalog, spec5
from rollout_bench.replay5 import Job, demand, project
from rollout_bench.runner import State
from rollout_bench.study5 import windows
from rollout_bench.workloads import Trajectory


def work(i, length=1024, budget=128, topic=None, tool=False):
    path=[((i if topic is None else topic)+2)]*length
    path[:16]=[1]*16
    t=Trajectory(str(i),str(i),0,path,(budget,192) if tool else (budget,),100+i)
    return State(t,[[5,6]] if tool else [])


def feedback(used=0,progress=None,pre=0,age=0.0):
    return dict(used=used,progress=progress or {},preemptions=pre,age_ms=age)


def take(policy,queue,count=32):
    live=[]
    for _ in range(min(count,len(queue))):
        i=decide(policy,queue,live,0.,[],feedback())
        if i is None:
            break
        live.append(queue.pop(i))
    return live


class TestCohort(unittest.TestCase):
    def test_grouping_by_prompt_not_label(self):
        # Labels are unique. Exact prompts are shared across four different IDs.
        s=[work(i,topic=i%4) for i in range(16)]
        p=Cohort(148,16,True,8)
        self.assertEqual([v.trajectory.id for v in take(p,s,8)],["0","4","8","12"])
        self.assertEqual(p.stats()["route"],"shared")
        s=[work(i,topic=i%4) for i in range(16)]
        self.assertEqual(len(take(Cohort(148,16,False,8),s,8)),2)

    def test_atomic_large_opening(self):
        prep=lambda:[work(i,4608,512,i//8) for i in range(32)]
        p=Cohort(1536,16,True,32)
        self.assertEqual(len(take(p,prep())),16)
        self.assertEqual(p.last["reason"],"whole_group")
        self.assertGreater(len(take(Cohort(1536,16,True,32,pilot=True),prep())),16)

    def test_cold_spill_has_a_brake(self):
        for sample in (None,feedback(125,pre=1),feedback(120,age=200)):
            p=Cohort(148,16,True,8)
            q=[work(i,topic=i//4) for i in range(16)]
            live=take(p,q,5)
            self.assertEqual(len(live),5)
            self.assertIsNone(decide(p,q,live,.35,[],sample))
            self.assertFalse(p.burst)
            self.assertEqual(p.stats()["cold_submissions"],1)

    def test_dynamic_handoff(self):
        p=Cohort(148,16,True,8)
        q=[work(i,topic=i//4) for i in range(16)]
        live=take(p,q,8)
        live=live[-2:]
        snap=feedback(79,{106:114,107:112},pre=6)
        self.assertIsNotNone(decide(p,q,live,3.,[],snap))
        self.assertLessEqual(p.last["estimate"],148)
        self.assertGreater(p.last["full"],148)
        self.assertEqual(p.last["reason"],"release")
        self.assertEqual(p.last["release_steps"],14)
        for sample in (None,feedback(79,{106:114,107:112},pre=6,age=501),
                       feedback(120,{106:114,107:112},pre=6)):
            self.assertIsNone(decide(p,q,live,3.01,[],sample))

    def test_mixed_release_and_ablation(self):
        case=catalog()["mixed_c8"]
        for arm,opening in [("cohort",6),("no_release",5)]:
            p=make_policy(arm,148,"on",spec5(case))
            q=[work(i,272,b) for i,b in enumerate(case["output_tokens"])]
            for s in q:
                s.prompt[0]=s.trajectory.seed
            admitted=take(p,q)
            self.assertEqual(len(admitted),opening)
            self.assertEqual(len(q)+len(admitted),8)

    def test_just_arrived(self):
        p=Cohort(148,16,True,8)
        q=[work(i,topic=i//4) for i in range(16)]
        live=take(p,q,4)
        q.append(work(50))
        self.assertIsNone(decide(p,q,live,.001,[],feedback()))
        self.assertTrue(p.last["arrival"])
        self.assertFalse(p.burst)

    def test_no_future_output_in_progress(self):
        a=work(2)
        observed=observe(feedback(13,{"102":8,"111":77}),[a])
        self.assertEqual(observed["progress"],{"2":8})
        self.assertIsNone(observe(None,[a]))

    def test_release_projection(self):
        paths=[frozenset([0]+list(range(i*62+1,i*62+63))) for i in range(2)]
        jobs=[Job(str(i),1024,128,paths[i//2]) for i in range(4)]
        self.assertEqual(demand(jobs),161)
        pred=project(jobs,{"0":114,"1":112},79)
        self.assertEqual((pred["first"],pred["peak"],pred["guard"]),(14,147,149))
        self.assertEqual(project(jobs,{"0":114,"1":112},150)["peak"],150)

    def test_all_cases_balanced_order(self):
        plan=json.loads((CONFIG/"round5_campaign.json").read_text())
        core=plan["jobs"][0]
        self.assertEqual(len(core["arms"]),7)
        for job in plan["jobs"]:
            seq=list(windows(job))
            self.assertEqual(len(seq),job["repeats"]*len(job["arms"])*len(job["cases"]))
            self.assertEqual(len(set(r[-1] for r in seq)),len(seq))
            for c in job["cases"]:
                s=spec5(catalog()[c])
                self.assertGreaterEqual(s.groups*s.samples_per_prompt,s.concurrency)
        for case in core["cases"]:
            seq=[a for r,c,a,k in windows(core) if c==case]
            for i in range(7):
                self.assertEqual(Counter(seq[i::7]),{a:2 for a in core["arms"]})

    def test_dynamic_work_does_not_starve(self):
        for k in ("stream_front","stream_tail","jitter"):
            c=catalog()[k]
            plan=[]
            for i in range(8):
                task=work(i,272,64,tool=k=="jitter")
                plan.append(dict(vars(task.trajectory),observations=task.observations,
                                 arrival_ms=c.get("arrivals",[0]*8)[i],
                                 wait_ms=c.get("waits",[0]*8)[i]))
            a=event_replay(c,plan,"cohort")
            self.assertEqual(a,event_replay(c,plan,"cohort"))
            self.assertEqual(a["calls"],8*spec5(c).turns)
