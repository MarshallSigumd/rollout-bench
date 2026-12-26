"""Checks for the independent raw-capture diagnostics."""
from copy import deepcopy
import unittest

from rollout_bench.round4_sensitivity import (
    ARCHIVE, changes, checked_calls, endings, history, latency)
from rollout_bench.round4_cost import frontier, path
from rollout_bench.study3 import load


class SensitivityTest(unittest.TestCase):
    def test_logical_pin_cost_sharing_and_infeasible_tail(self):
        nodes={}
        first=path([7]*33,nodes)
        second=path([7]*16+[4]*17,nodes)
        self.assertEqual((len(first),len(second),len(first&second)),(2,2,1))
        a,b=sorted(first)
        self.assertEqual(frontier(4,set(),[(first,3),(first,3)],first,2),[2,2,2])
        self.assertEqual(frontier(4,set(),[(first,3),(first,3)],second,2),[2,2,1])
        self.assertEqual(frontier(2,{a},[(first,3)],first,2),[1,1])
        self.assertEqual(frontier(1,set(),[(set(),1)],{a,b},1),[1,0,None])

    def test_never_pool_small_and_large_batches(self):
        def batch(*values):
            return {"adaptive":{(n,1):dict(budget=64,ready_latency_ms=ms)
                                for n,ms in enumerate(values)}}
        result=latency([batch(1,3),batch(10)],"adaptive",budget=64)
        self.assertAlmostEqual(result[0],2.9)
        self.assertEqual(result[1],10)
        self.assertEqual(changes([2,3],[4,3]),[-50,0])
        with self.assertRaises(ValueError):
            changes([2],[0])

    def test_compare_only_matching_first_answers_in_diagnostic(self):
        def records(first,refills):
            return {(i,turn):dict(ids=[x if turn==1 else 1],history_tokens=32,
                                  history_refill_tokens=m)
                    for i,(x,m) in enumerate(zip(first,refills)) for turn in (1,2)}
        batch={"adaptive":records([1,2],[16,16]),"span":records([1,3],[32,16])}
        result=history([batch],"span")
        self.assertEqual((result["matched"],result["total"],result["last_same"]),(1,2,2))
        self.assertEqual(result["matched_delta"],[-50])
        self.assertEqual(result["whole_delta"],[])
        self.assertAlmostEqual(result["all_delta"][0],-100/3)
        self.assertEqual((result["ref_sum"],result["new_sum"]),(32,16))
        batch["span"][0,2]["history_tokens"]=16
        with self.assertRaisesRegex(ValueError,"unequal"):
            history([batch],"span")

    def test_stop_length_cross_tab(self):
        rows=[dict(budget=32,output_tokens=n,finish_reason=reason)
              for n,reason in ((32,"length"),(31,"stop"),(32,"stop"))]
        self.assertEqual(endings([{"span":dict(enumerate(rows))}],"span"),(3,1,2,1,2))

    @unittest.skipUnless((ARCHIVE/"main-qwen/plans.json.gz").exists(),"archive")
    def test_incomplete_or_reduced_work_detected(self):
        plan=load(ARCHIVE/"main-qwen/plans.json.gz")["tool_wait"]
        raw=load(ARCHIVE/"main-qwen/raw/01-tool_wait-adaptive.json.gz")
        self.assertEqual(len(checked_calls(raw,plan,True)),16)
        for key in ("requests","tokens","budget","seed"):
            copy=deepcopy(raw)
            if key in ("requests","tokens"):
                copy[key].pop()
            else:
                copy["requests"][0][key]-=1
            with self.assertRaises(ValueError):
                checked_calls(copy,plan,True)
