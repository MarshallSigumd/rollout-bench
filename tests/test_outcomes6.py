import unittest

from rollout_bench.outcomes6 import Outcomes, intervals, _compare_stops, _completion
from rollout_bench.supplement6 import ARMS, COMPARISONS


class TestOutcomes(unittest.TestCase):
    def test_step_intervals_match_members_and_exclude_replay(self):
        def step(ms, members, **kw):
            row = dict(ns=ms*1000000, tasks=[[i,ms,1] for i in members],
                       prefill=0, preemptions=0, replay=0)
            return {**row,**kw}
        logs=[step(1,[1,2],prefill=1),step(5,[1,2]),step(10,[2,1]),step(13,[2,3]),
              step(19,[2,3],replay=1),step(23,[2]),step(130,[2])]
        rows={(r["kind"],r["width"]):r for r in intervals(logs)}
        self.assertEqual(rows["steady",None]["intervals"],2)
        self.assertEqual(rows["all",None]["total_ms"],129)
        self.assertEqual(rows["other",None]["total_ms"],17)
        self.assertEqual(rows["width",2]["mean_ms"],5)
        self.assertEqual(rows["width",1]["over_100ms_total"],107)
        self.assertEqual(rows["steady",None]["longest_from_step"],5)
        with self.assertRaisesRegex(ValueError,"backwards"):
            list(intervals(logs[::-1]))

    def test_all_supplement_and_ablation_contrasts(self):
        obj=Outcomes()
        for phase, arms in (("supplement", ARMS), ("formal", ("tide","cohort","nearest6","queue6"))):
            key=(phase,"ablate","a",0,"qwen",148,"on",166,0,"multi_eos")
            obj.stops[key]={arm:{("a",1,3,64):dict(output_tokens=64, sequence=0,
                context=1,full=True,finish_reason="length")} for arm in arms}
        rows=obj.tables()["natural_stops.csv"]
        def pairs(phase):
            return {(r["strategy"],r["reference"]) for r in rows if r["phase"]==phase}
        self.assertEqual(pairs("supplement"),set(COMPARISONS))
        self.assertIn(("tide","queue6"),pairs("formal"))
        self.assertIn(("nearest6","cohort"),pairs("formal"))

    def test_cap_is_not_length_and_equal_counts_can_hide_transitions(self):
        def call(reason, count, seq):
            return dict(finish_reason=reason, output_tokens=count, sequence=seq,
                        context="prior", full=count==64)
        keys=[("a",2,1,64),("b",2,2,64),("c",2,3,64)]
        a=dict(zip(keys,[call("stop",64,1),call("length",64,2),call("stop",40,3)]))
        b=dict(zip(keys,[call("length",64,1),call("stop",40,4),call("stop",64,5)]))
        row, = _compare_stops({}, "candidate", "control", a,b)
        for k in ("candidate_length", "candidate_stop_at_cap", "new_cap", "lost_cap",
                  "new_length", "lost_length", "same_output_tokens","same_sequence"):
            self.assertEqual(row[k],1,k)
        self.assertEqual(row["same_history"],3)
        del b[keys[0]]
        with self.assertRaisesRegex(ValueError, "different natural"):
            list(_compare_stops({}, "candidate", "control", a,b))

    def test_same_second_answer_different_first_context(self):
        obj=Outcomes()
        for i, name in enumerate(("affinity","tide")):
            row=dict(phase="formal", job="core",scenario="multi_eos", strategy=name,
                     fixed=False,launch="core-00",attempt=0,model="m",pool=148,apc="on",repeat=100,flag=1)
            raw=dict(tokens=[],requests=[])
            for t in (1,2):
                sample=dict(trajectory="a", turn=t)
                raw["requests"].append(dict(sample,seed=t,budget=64,output_tokens=1,
                                            full=False,finish_reason="stop"))
                raw["tokens"].append(dict(sample, output_ids=[i if t==1 else 0], observation=[2]))
            obj.add(row,raw,[])
        first, second = obj.tables()["natural_stops.csv"]
        self.assertEqual((first["same_sequence"],second["same_sequence"]),(0,1))
        self.assertEqual((first["same_history"],second["same_history"]),(1,0))
        self.assertEqual(second["same_history_and_sequence"],0)

    def test_completion_is_last_sibling_then_rank(self):
        calls=[dict(group=g,end_s=4-g+j) for g in range(4) for j in range(4)]
        r=_completion(calls)
        self.assertEqual([r[f"ready_{k}_ms"] for k in range(1,5)],[4000,5000,6000,7000])
        self.assertEqual(r["mean_ready_ms"],5500)
        self.assertEqual(r["within_group_ms_p95"],3000)
        with self.assertRaisesRegex(ValueError,"four groups"):
            _completion(calls[:-1])

    def test_cross_order_control_with_mismatch(self):
        obj=Outcomes()
        label=("formal","core","core-00",0,"qwen",148,"on",100,0)
        info=dict(window="w",output_tokens_s=10,**{f"ready_{k}_ms":k*10 for k in range(1,5)})
        obj.four[label]["grouped","baseline"]=("a",[1,2],{1:1,2:2},info)
        obj.four[label]["four","tide"]=("a",[2,1],{1:1,2:3},dict(info,ready_4_ms=45))
        row=obj.tables()["group_ready.csv"][0]
        self.assertEqual((row["same_issue_order"],row["same_sequences"],row["delta_4_ms"]),(0,1,5))
        obj.four[label]["four","tide"]=("changed",[2,1],{1:1,2:3},info)
        with self.assertRaisesRegex(ValueError, "order control changed"):
            obj.tables()

    def test_separate_control_across_attempts_is_not_a_pair(self):
        obj=Outcomes()
        label=("formal","core","core-00",0,"qwen",148,"on",100,1)
        info=dict(window="w",output_tokens_s=10,**{f"ready_{k}_ms":k*10 for k in range(1,5)})
        obj.four[label]["four","tide"]=("a",[2,1],{1:1,2:2},info)
        with self.assertRaisesRegex(ValueError, "missing control"):
            obj.tables()
        next_attempt=label[:3]+(1,)+label[4:8]+(0,)
        obj.four[next_attempt]["grouped","baseline"]=("a",[1,2],{1:1,2:2},info)
        tables=obj.tables()
        self.assertEqual(len(tables["group_ready.csv"]),1)
        self.assertEqual(tables["unpaired_outcomes.csv"][0]["attempt"],0)
