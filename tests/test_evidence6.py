from copy import deepcopy
from types import SimpleNamespace as Bag
import unittest

from rollout_bench.audit5 import analyze5
from rollout_bench.audit6 import read, sensors, check_ids, guard
from rollout_bench.engine6 import ORIGINAL
from rollout_bench.evidence6 import Evidence, _answer, _priority
from rollout_bench.protect6 import Pending
from rollout_bench.study3 import load


class TestEvidence(unittest.TestCase):
    def test_waiting_first_vs_ready_return(self):
        def event(t, idx, cost):
            return dict(at=t, index=idx, active=[], sleeping=[], sample=None,
                        ready=[["a", 2], ["b", 1], ["c", 1]],
                        detail=dict(route6="return", candidates=[[119,119],[105,cost],[105,155]]))
        events=[event(1, None, 171), event(1.25, 0, 148), event(2, 1, 118)]
        raw=dict(requests=[dict(trajectory="b", turn=1, start_s=2.001)],
                 trace=dict(decisions=events))
        rows=list(_priority(raw, 148))
        self.assertEqual([r["return_over_first"] for r in rows], [0, 1, 0])
        self.assertEqual(rows[1]["first_fitting"], 1)
        self.assertAlmostEqual(rows[1]["until_issue_ms"], 751)
        self.assertEqual(sum(r["idle_defer_ms"] for r in rows), 250)
        events[0]["detail"]["candidates"].pop()
        with self.assertRaisesRegex(ValueError, "missing return candidate"):
            list(_priority(raw, 148))

    def sample(self,case,arm,feedback=False):
        job="qwen-feedback" if feedback else "qwen-main"
        prefix="059" if feedback else "040"
        folder=ORIGINAL.parent/job
        raw=load(folder/"raw"/f"{prefix}-{case}-{arm}.json.gz")
        c=read(ORIGINAL/"protocol.json")["cases"][case]
        plan=load(ORIGINAL/"qwen.json.gz")[case]
        meta=read(folder/"manifest.json")
        row=analyze5(meta,c,plan,raw)
        row.update(phase="test",launch=job,flag=0)
        return row,raw,c,plan,meta

    def test_replay_ranges_and_release(self):
        e=Evidence()
        bundle=self.sample("grouped","cohort")
        e.add(*bundle)
        tables=e.tables()
        pauses=tables["preemptions.csv"]
        self.assertGreater(len(pauses),0)
        self.assertEqual(sum(v[2]-v[1] for p in pauses for v in p["intervals"]),
                         bundle[0]["rescheduled_tokens"])
        self.assertTrue(all(p["resume_step"]>=p["step"] for p in pauses))
        self.assertTrue(all(v["peak_blocks"]<=148 for v in tables["overshoot.csv"]))
        bundle[0]["rescheduled_tokens"]+=1
        with self.assertRaises(ValueError):
            Evidence().add(*bundle)

    def test_history_partition_and_tampering(self):
        e=Evidence()
        bundle=self.sample("multi_eos","affinity")
        row,raw,c,plan,meta=bundle
        e.add(*bundle)
        visits=e.tables()["revisits.csv"]
        self.assertEqual(sum(r["refill"] for r in visits),row["history_refill_tokens"])
        for r in visits:
            self.assertEqual(r["refill"],sum(r[k] for k in ("resident","tail","overwritten","apc_off")))
            self.assertEqual(r["by_first"]+r["by_return"],r["overwritten"])
        arms={}
        check_ids(arms,raw,c)
        changed=deepcopy(raw)
        changed["requests"][0]["seed"]+=1
        with self.assertRaises(ValueError):
            check_ids(arms,changed,c)
        raw["requests"][0]["output_tokens"]-=1
        with self.assertRaises(ValueError):
            analyze5(meta,c,plan,raw)

    def test_feedback(self):
        e=Evidence()
        for arm in ("affinity","cohort"):
            e.add(*self.sample("verify",arm,True))
        tables=e.tables()
        self.assertEqual(len(tables["feedback.csv"]),2*len(tables["feedback_ids.csv"]))
        self.assertTrue(all(r["arms"]==2 for r in tables["feedback_ids.csv"]))
        self.assertEqual(_answer("The answer is 17.","17","stop")["clear"],1)
        self.assertEqual(_answer("17 +","17","length")["clear"],0)
        self.assertEqual(_answer("#### 17","17","length")["strict"],"correct")

    def test_device_gaps(self):
        rows=[dict(elapsed_s=t,gpu_util_pct=u) for t,u in ((0,25),(.2,75),(.8,60),(1,None))]
        r=sensors(dict(samples=rows,server=dict(sample_count=4,gpu_util_pct_mean=50,
            warnings=["GPU sample: TimeoutExpired"],decode_s_sum=1,prefill_s_sum=1),
            duration=1,trace={"zero":1},pressure={},process_mib=None,start_utc=0,end_utc=1))
        self.assertIsNone(r["process_mib"])
        self.assertAlmostEqual(r["board_busy_s"],.1)
        self.assertEqual((r["gaps_over_400ms"],r["util_missing"],r["sample_timeout"]),(1,1,1))

    def test_wrong_guard(self):
        raw=dict(strategy="keep_tide",requests=[{"turn":1,"seed":7}],
                 steps='{"event":"done","seed":7,"guard6":{"enabled":false,"turn":1}}')
        with self.assertRaises(ValueError):
            guard(raw)


class Queue(list):
    @property
    def num_free_blocks(self):
        return len(self)

    def get_all_free_blocks(self):
        return list(self)


class TestProtection(unittest.TestCase):
    def setUp(self):
        self.pending=Pending()
        self.blocks=self.pending.blocks=[Bag(block_id=i,block_hash=bytes([i]),ref_cnt=0)
                                         for i in range(6)]
        self.queue=Queue(self.blocks)
        self.req=Bag(request_id="one",all_token_ids=list(range(64)))
        self.assertEqual(self.pending.finish(self.req,self.blocks,10),1)

    def test_only_whole_computed_prefix(self):
        a=self.pending.reorder(self.queue,11,False)
        self.assertEqual(a["moved"],0)
        self.assertEqual(a["changed_positions"],0)
        self.assertEqual(self.queue,self.blocks)
        b=self.pending.reorder(self.queue,12,True)
        self.assertEqual(b["moved"],3)
        self.assertEqual(b["head_changed"],1)
        self.assertEqual(b["changed_positions"],6)
        again=self.pending.reorder(self.queue,13,True)
        self.assertEqual(again["changed_positions"],0)
        self.assertEqual(again["moved"],3)
        self.assertEqual([x.block_id for x in self.queue],[3,4,5,2,1,0])
        self.assertEqual(len(set(map(id,self.queue))),6)

    def test_old_version_does_not_protect_descendants(self):
        self.blocks[1].block_hash=b"new"
        self.assertEqual(self.pending.reorder(self.queue,13,True)["eligible"],1)
        self.assertEqual(self.pending.reorder(self.queue,2059,True)["eligible"],0)

    def test_only_exact_return(self):
        second=Bag(request_id="second",prompt_token_ids=[0,1,2])
        self.pending.start(second)
        self.assertEqual(len(self.pending.histories),1)
        second.prompt_token_ids=self.req.all_token_ids+[90]
        self.pending.start(second)
        self.assertEqual(self.pending.finish(second,[],44),2)
        self.assertFalse(self.pending.histories)
