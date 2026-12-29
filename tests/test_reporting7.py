"""Reporting checks independent of all GPU captures."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from rollout_bench.archive5 import table
from rollout_bench.comparisons7 import read_csv
from rollout_bench.cost7 import decompose
from rollout_bench.natural7 import label
from rollout_bench import readings7
from rollout_bench.routes7 import fill_events


class ReportingTests(unittest.TestCase):
    def test_eos_is_separate_from_length(self):
        self.assertEqual(label(dict(finish_reason="stop",full="True")),"stop_at_cap")
        self.assertEqual(label(dict(finish_reason="stop",full="False")),"stop")
        self.assertRaises(ValueError,label,dict(finish_reason="length",full="False"))

    def test_intervals_are_disjoint(self):
        w = dict.fromkeys(("stage","job","window","strategy","case","flags","output_tokens",
                           "client_ms","sm_mhz","power_w","max_gap_ms"),"")
        w.update(makespan_s=".120",decisions_ms="15",steps="4")
        bits = [dict(step=str(i),adjacent_ms=t,prefill=u,pure_return_width=v)
                for i,(t,u,v) in enumerate((("40",32,0),("30",0,4),("20",0,1),("",0,1)))]
        cost = decompose(w,bits)
        self.assertEqual([cost[k+"_ms"] for k in ("prefill","wide_return","other","ends")],
                         [40.,30.,20.,30.])
        self.assertAlmostEqual(cost["saving_for_five_percent_ms"],120/21)
        w["makespan_s"] = ".08"
        self.assertRaises(ValueError,decompose,w,bits)

    def test_blind_dedup_preserves_question(self):
        a = dict(question="x",reference="1",template="x",first_text="A",last_text="B")
        b = dict(a,first_text="B",last_text="A")
        c = dict(a,question="y")
        self.assertEqual(len(readings7.passages([a,b,a])),2)
        self.assertEqual(len(readings7.passages([a,b,c])),4)
        self.assertEqual(readings7.passages([a,b,c]),readings7.passages([c,a,b]))

    def test_qualitative_reading_does_not_change_reward(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            out = root/"analysis"
            rows = [dict(job="a",case="b",identity="id",strategy=a,template="x",
                      group="g",sample="1",trajectory="t",text_pair="P",first_strict="format",
                      last_strict="correct",gain="1",first_reason="stop",last_reason="stop",
                      first_tokens="1",last_tokens="1",first_text="A",last_text="B",
                      reference="1",question="x") for a in "wxyz"]
            text = readings7.passages(rows)
            labels = [dict(index=p["index"],hash=p["hash"],
                        a="correct",b="correct" if p["text"]=="B" else "wrong") for p in text]
            table(out/"feedback"/"readings.csv",labels)
            with patch.object(readings7,"OUT",out),patch.object(readings7,"DEST",root):
                readings7.summarize(text,rows)
            result, = read_csv(out/"feedback"/"reviewed_identity.csv")
            self.assertEqual(result["transition"],"ambiguous")
            self.assertEqual(result["gain"],"1")
            self.assertEqual(result["value_correction"],"0")

    def test_distinct_fill_failures(self):
        d = dict(hard7=[0,1],fresh=True,release_steps=63,filler7=None,fills7=[],
                 reason="fill7",progress7=[1],states7=["decode"],shadows7={"longest":1})
        def choice(detail):
            return dict(detail=detail,ready=[["a",1],["b",1]],at=1,active=[1],index=1)
        raw = dict(job="a",case="mix",window="window",requests=[
                   dict(trajectory=a,turn=1,budget=b) for a,b in zip("ab",(64,192))],
                   trace={"decisions":[choice(d),choice(dict(d,fresh=False)),
                         choice(dict(d,hard7=[1]))]})
        self.assertEqual([x["outcome"] for x in fill_events(raw)],[
            "release too soon","no reliable progress","fewer than two admissible"])
