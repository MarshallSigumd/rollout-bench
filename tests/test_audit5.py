import unittest
from copy import deepcopy
from pathlib import Path
from rollout_bench.analysis5 import SPEED, paired, uncertainty
from rollout_bench.archive5 import loose_number
from rollout_bench.audit5 import analyze5
from rollout_bench.retry5 import protocol_for_group
from rollout_bench.tables5 import stages
from rollout_bench.study5 import windows
from rollout_bench.replay5 import workload,Job,demand,project
from rollout_bench.study3 import ROOT,load
import json


class TestStatistics5(unittest.TestCase):
    def rows(self,fixed=True):
        return [dict(model="qwen",job="sample",scenario="task",repeat=i,strategy=arm,
                     plan_hash="same",fixed=fixed,requests=32,budget_tokens=16384,
                     input_tokens=32*4608,output_tokens=16384 if fixed else 100+i,pool=1536,
                     apc="on",warnings=[],memory_stall=0,history_miss=.1,
                     output_tokens_s=speed,scheduler_preemptions=0)
                for i,duo in enumerate(((10,20),(120,60),(10,40)))
                for arm,speed in zip(("adaptive","cohort"),duo)]

    def test_paired_not_aggregated(self):
        pairs,effects=paired(self.rows())
        item=next(e for e in effects if e["metric"]==SPEED)
        self.assertEqual(item["paired_median"],2)
        self.assertEqual(item["wins"],2)
        self.assertEqual(item["worst"],.5)
        self.assertIsNone(next(e for e in effects if e["metric"]=="scheduler_preemptions")["paired_median"])
        self.assertIsNone(uncertainty([2])["low"])

    def test_natural_separate_and_no_winner_selection(self):
        p,e=paired(self.rows(False))
        self.assertTrue(p)
        self.assertNotIn(SPEED,[v["metric"] for v in p])
        rows=self.rows()
        rows[0]["warnings"]=["monitor"]
        self.assertEqual(next(r for r in paired(rows)[1] if r["metric"]==SPEED)["n"],3)
        for k in ["output_tokens","requests","input_tokens","budget_tokens"]:
            data=self.rows()
            data[0][k]-=1
            with self.assertRaises(ValueError):
                paired(data)

    def test_loose_not_reward(self):
        self.assertEqual(loose_number("Total $3,004.00. Deduct 200."),"200")
        self.assertEqual(loose_number("No final number."),"")
        self.assertEqual(loose_number("x = -3.50"),"-3.50")

    def test_recovery_keeps_original_rotation_and_unstarted_groups(self):
        job=dict(id="run",cases=["a","b"],first=10,repeats=3,arms=["x","y","cohort"])
        schedule=[list(w) for w in windows(job)]
        parent={"schedule":{"run":schedule},"config":{"jobs":[job]}}
        orig=deepcopy(parent)
        sub=protocol_for_group(parent,"run","b",11)
        self.assertEqual(sub["schedule"]["run"],schedule[9:])
        self.assertEqual(parent,orig)
        with self.assertRaises(ValueError):
            protocol_for_group(parent,"run","missing",11)
        schedule.pop(10)
        with self.assertRaises(ValueError):
            protocol_for_group(parent,"run","b",11)

    def test_budget_tail_is_computed_on_matched_requests(self):
        def sample(q,service,turn):
            return dict(job="j",scenario="a",strategy="cohort",window="r",repeat=1,
                        budget=128,turn=turn,client_queue_ms=q,latency_ms=service,
                        ready_latency_ms=q+service,output_tokens=128,ttft_ms=1,
                        history_refill_tokens=0,full=True)
        a,b=stages([sample(1,9,1),sample(9,1,1),sample(3,2,2)])
        self.assertEqual(a["ready_latency_ms_p95"],10)
        self.assertEqual(b["ready_latency_ms_p95"],5)
        self.assertEqual(a["at_cap"],2)
        self.assertNotEqual(a["client_queue_ms_p95"]+a["latency_ms_p95"],10)

    def test_last_incomplete_block_and_progress(self):
        plan=[dict(id=str(i),prompt_ids=[4]*32,budgets=[9]) for i in range(2)]
        jobs=list(workload(plan,True).values())
        self.assertEqual(demand(jobs),5)
        self.assertEqual(demand(list(workload(plan,False).values())),6)
        with self.assertRaises(ValueError):
            project(jobs,{"0":10},1)

    def test_archive_detects_counter_and_decision_corruption(self):
        p=ROOT/"experiments"/"round5"/"formal"
        if not p.exists():
            p=ROOT/"results"/"round5-pilot"
        if not (p/"frozen"/"protocol.json").exists():
            self.skipTest("Archive not available")
        protocol=json.loads((p/"frozen"/"protocol.json").read_text())
        folder=p/("qwen-main" if (p/"qwen-main").exists() else "pilot")
        meta=json.loads((folder/"manifest.json").read_text())
        plan=load(p/"frozen"/"qwen.json.gz")["grouped"]
        raw=load(next((folder/"raw").glob("*-grouped-cohort.json.gz")))
        c=protocol["cases"]["grouped"]
        analyze5(meta,c,plan,raw)
        def mutate(r):
            r["trace"]["decisions"][0]["index"]=1
        def shrink(r):
            r["requests"][0]["issued_budget"]-=1
        def fake_meter(r):
            r["trace"]["decisions"][0]["sample"]["used"]+=1
        def skip(r):
            r["tokens"].pop()
        for change in (mutate,shrink,fake_meter,skip):
            bad=deepcopy(raw)
            change(bad)
            with self.assertRaises(ValueError):
                analyze5(meta,c,plan,bad)
