import json
import unittest
from copy import deepcopy
from pathlib import Path

from rollout_bench.decision_check import check_decisions
from rollout_bench.execute4 import matrix
from rollout_bench.round4_audit import preflight, validate_protocol
from rollout_bench.round4_stats import aggregate, calibration, describe, pair
from rollout_bench.study3 import load
from rollout_bench.study4 import ARMS, cases4, windows4

BASE = Path(__file__).resolve().parents[1]
DATA = BASE/"experiments"/"round4"


def group(design="main", fixed=True):
    return [dict(job="j", scenario="four", repeat=1, design=design,
                 strategy=name, model="qwen", pool=148, apc="on", fixed=fixed, plan_hash="x",
                 planned_requests=8, requests=8, successful_requests=8,
                 planned_trajectories=8, completed_trajectories=8, stopped=0, capped=8,
                 input_tokens=8192, budget_tokens=1024,output_tokens=1024, audit_pass=True,
                 warnings=[],memory_stall_fraction=0, output_tokens_s=i+1)
            for i,name in enumerate(ARMS[design])]


class Study(unittest.TestCase):
    def test_design(self):
        all_cases = cases4()
        seen = set()
        counts = {}
        for job in matrix()["jobs"]:
            self.assertNotIn(job["job"],seen)
            seen.add(job["job"])
            windows = list(windows4(dict(job,cases=[all_cases[c] for c in job["cases"]])))
            self.assertEqual(len(windows),len(set(w[3] for w in windows)))
            counts[job["design"]] = counts.get(job["design"],0)+len(windows)
            if job["job"]=="main-qwen":
                for c in job["cases"]:
                    order = [[s for case,r,s,_ in windows if case["name"]==c and r==i]
                             for i in range(1,11)]
                    for i in range(5):
                        self.assertEqual(order[i][::-1],order[i+5])
                        self.assertCountEqual([r[i] for r in order[:5]],ARMS["main"])
        self.assertEqual(counts, dict(main=570,ablation=90,pilot=18,calibration=12))

    def test_comparability(self):
        normal = group()
        self.assertEqual(pair(normal)[0]["output_tokens_s_pct"],400)
        for key in ("completed_trajectories","successful_requests","requests",
                    "budget_tokens","output_tokens","capped"):
            modified = deepcopy(normal)
            modified[-1][key] -= 1
            with self.assertRaises(ValueError):
                pair(modified)
        for bad in (normal[:-1],normal+[normal[-1]]):
            with self.assertRaises(ValueError):
                pair(bad)
        normal[1]["input_tokens"] -= 1
        self.assertTrue(all(not r["comparable"] for r in pair(normal)))
        for p in pair(group(fixed=False)):
            self.assertIsNone(p["output_tokens_s_pct"])
            self.assertEqual(p["reason"],"natural")
        self.assertFalse(pair(group("pilot")))

    def test_ablation_and_intervals(self):
        rows = list(aggregate(pair(group("ablation"))))
        self.assertIn(("adaptive","fair"),[(r["strategy"],r["control"]) for r in rows])
        self.assertIn(("adaptive","static"),[(r["strategy"],r["control"]) for r in rows])
        self.assertIsNone(describe([1,2])["p025"])
        desc = describe(list(range(10)))
        self.assertEqual((desc["n"],desc["median"],desc["wins"],desc["loo_min"],
                          desc["loo_max"]),(10,4.5,9,4,5))
        self.assertLess(desc["p025"],4.5)
        self.assertGreater(desc["p975"],4.5)
        self.assertEqual(desc,describe(list(range(10))))

    def test_incomplete_calibration(self):
        with self.assertRaises(ValueError):
            calibration([dict(job="cal-stock",scenario="four",repeat=1,
                              design="calibration",probe="stock")])

    @unittest.skipUnless((DATA/"protocol.json").exists(), "Fourth-round archive not installed")
    def test_archive(self):
        validate_protocol(DATA)
        rows = []
        for job in matrix()["jobs"]:
            folder = DATA/job["job"]
            meta = json.loads((folder/"manifest.json").read_bytes())
            plans = load(folder/"plans.json.gz")
            preflight(folder,meta,plans)
            data = json.loads((folder/"summary.json").read_bytes())
            self.assertEqual([r["window"] for r in data],[k for *_,k in windows4(meta)])
            self.assertEqual(len(data),len(list((folder/"raw").glob("*.json.gz"))))
            rows.extend(data)
        self.assertEqual(len(rows),690)
        self.assertEqual(len(calibration(rows)),4)
        self.assertEqual(len(pair(rows)),(114+15)*7)

    @unittest.skipUnless((DATA/"protocol.json").exists(), "Fourth-round archive not installed")
    def test_replay_rejects_detail_tamper(self):
        folder = DATA/"main-qwen"
        case = cases4()["mixed_c8"]
        plan = load(folder/"plans.json.gz")[case["name"]]
        raw = load(folder/"raw"/"01-mixed_c8-adaptive.json.gz")
        check_decisions(plan,case,1,"adaptive",148,"on",raw)
        raw["trace"]["decisions"][0]["detail"]["reason"] = "unseen"
        with self.assertRaisesRegex(ValueError,"decision detail"):
            check_decisions(plan,case,1,"adaptive",148,"on",raw)
