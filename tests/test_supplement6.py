"""CPU-only checks for the separate six-arm trial. No engine is launched."""
from __future__ import annotations

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from rollout_bench import audit6, engine6, roots6, study6, supplement6 as sup
from rollout_bench.study3 import load, save


def rows():
    """Constructed counterexamples for the estimators, never saved as results."""
    for case in sup.CASES:
        fixed = case == "long_tool"
        for i, k in enumerate(sup.REPEATS):
            for j, name in enumerate(sup.ARMS):
                item = dict.fromkeys(sup.METRICS, 0)
                item.update(scenario=case, strategy=name, repeat=k, launch=f"roots-{i:02d}",
                            fixed=fixed, phase="supplement", role="test", attempt=0,
                            plan_hash="same", position=j, flag=int(i==0), guarded=name.startswith("keep_"),
                            requests=16, planned_requests=16, successful_requests=16,
                            planned_trajectories=8, completed_trajectories=8, input_tokens=9000,
                            output_tokens=2048 if fixed else 1500+j, budget_tokens=2048,
                            length=16 if fixed else 9, first_p95=[500,400,300,200,100,50][i],
                            second_p95=300, history_miss=.4, ref_speed=125, output_tokens_s=100)
                if name == "keep_root6":
                    item.update(first_p95=[500,400,300,400,300,200][i], history_miss=.1,
                                ref_speed=100, output_tokens_s=80)
                elif name == "root6":
                    item.update(history_miss=.31)
                elif name == "keep_queue6":
                    item.update(history_miss=.25)
                yield item


class TestSupplement(unittest.TestCase):
    def test_separate_design_and_balanced_positions(self):
        self.assertNotIn(sup.PHASE, audit6.PHASES)
        design = json.loads(sup.CONFIG.read_bytes())
        jobs = roots6.schedule(design)
        self.assertEqual(len(jobs), len(sup.REPEATS))
        for case in sup.CASES:
            groups = [g for job in jobs.values() for g in job["groups"] if g[0][1] == case]
            self.assertEqual(sorted(g[0][0] for g in groups), list(sup.REPEATS))
            for g in groups:
                self.assertCountEqual([r[2] for r in g], sup.ARMS)
            for column in zip(*groups, strict=True):
                self.assertCountEqual([r[2] for r in column], sup.ARMS)
            neighbors = {(a[2],b[2]) for g in groups for a,b in zip(g,g[1:])}
            self.assertEqual(len(neighbors), 30)
        self.assertEqual(set(sup.inputs()),
                         {"protect6.py","protection6.py","roots6.py","supplement6.py"})

    def test_freeze_uses_supplement_order_and_verifies_pinned_files(self):
        # Use published input plans; no local model is needed for this check.
        def prepare(cfg, dest):
            base = engine6.ORIGINAL
            parent = audit6.read(base/"protocol.json")
            data = load(base/"qwen.json.gz")
            plans = {k:data[k] for k in ("four", *sup.CASES)}
            design = audit6.read(cfg)
            dest.mkdir()
            save(dest/"qwen.json.gz", plans)
            sup.json_file(dest/"protocol.json", dict(design=design, jobs=study6.schedule(design),
                parent=sup.digest(parent), sources=study6.inputs("supplement"), seed=42,
                top_p=.95, temperature=.8, models={"qwen":parent["models"]["qwen"]},
                cases={k:parent["cases"][k] for k in plans},
                plans={"qwen":{k:sup.digest(v) for k,v in plans.items()}}))

        with TemporaryDirectory() as tmp, patch.object(study6, "freeze", side_effect=prepare):
            root = Path(tmp)
            sup.freeze(sup.CONFIG, root)
            p, plans = audit6.frozen(root, "supplement")
            self.assertEqual(p["jobs"], roots6.schedule(p["design"]))
            self.assertEqual(set(plans["qwen"]), {"four", *sup.CASES})
            p["guard_sources"]["roots6.py"] = "changed"
            sup.json_file(root/"frozen/protocol.json", p)
            with self.assertRaisesRegex(ValueError, "supplementary"):
                audit6.frozen(root, "supplement")

    def test_ratios_interactions_and_independent_criteria(self):
        result = sup.comparisons(list(rows()))
        pairs = result["pairs.csv"]
        self.assertTrue(all(r["fixed"] for r in pairs if r["metric"] == sup.SPEED))
        self.assertTrue(all(r["ratio"] is None for r in pairs if r["metric"] == "rescheduled_tokens"))
        effects = result["effects.csv"]
        self.assertEqual(len({(r["strategy"], r["reference"]) for r in effects}), 11)
        checks = {r["metric"]:r for r in sup.targets(effects)}
        self.assertEqual(len(checks), 4)
        first = checks["first_p95"]
        self.assertEqual(first["n"], 6)
        self.assertEqual(first["clean_n"], 5)
        self.assertEqual(first["paired_median"], 1.5)
        self.assertEqual(first["clean_median"], 2)
        self.assertTrue(first["passed"])
        self.assertFalse(first["stable"])
        self.assertTrue(checks["history_miss"]["stable"])
        self.assertFalse(checks[sup.SPEED]["passed"])
        self.assertEqual(checks[sup.SPEED]["adjusted_median"], 1)
        interactions = [r for r in result["interactions.csv"] if r["metric"] == "history_miss"]
        self.assertEqual(len(interactions), 12)
        self.assertAlmostEqual(interactions[0]["interaction"], -.06)

    def test_reject_incomplete_or_unmatched_comparisons(self):
        data = list(rows())
        for invalid in (data[1:], data+[data[0]]):
            with self.assertRaises(ValueError):
                sup.comparisons(invalid)
        for change in (dict(attempt=1), dict(plan_hash="changed"), dict(guarded=True),
                       dict(requests=15), dict(budget_tokens=2047), dict(moved=1)):
            with self.assertRaises(ValueError):
                sup.comparisons([dict(data[0], **change), *data[1:]])
        with self.assertRaises(ValueError):
            sup.comparisons([*data[:-1], dict(data[-1], output_tokens=2047)])

    def test_request_times_use_real_issue_and_second_turn_queue(self):
        label = dict(launch="roots-00", window="example")
        calls = [dict(label, turn=t, trajectory=i, start_s=t+i/10, client_queue_ms=20*t)
                 for t in (1,2) for i in range(8)]
        row = label.copy()
        sup.timings([row], calls)
        self.assertAlmostEqual(row["last_first_issue_ms"], 1700)
        self.assertEqual(row["second_queue_p95"], 40)
        with self.assertRaises(ValueError):
            sup.timings([row], calls[:-1])

    def test_root_price_excludes_drain_from_crossings(self):
        evidence = sup.RootEvidence()
        row = dict(launch="roots-00", attempt=0, window="test", scenario="multi_eos",
                   strategy="root6", repeat=166, flag=0, pool=148)
        detail = dict(reason="root_return", root_blocks=20, dormant_roots=[20], root_discount=16,
                      estimate=144, full=140, fresh=True, drain=False)
        event = dict(at=.2, ready=[["example",2]], active=[], sleeping=[], detail=detail, index=0)
        raw = dict(trace=dict(decisions=[event]))
        with patch.object(sup.Evidence, "add"):
            evidence.add(row,raw,None,None,None)
            self.assertEqual(evidence.data["roots.csv"][-1]["crosses_pool"], 1)
            detail.update(drain=True, reason="drain", estimate=160, root_discount=0)
            evidence.add(row,raw,None,None,None)
            self.assertEqual(evidence.data["roots.csv"][-1]["crosses_pool"], 0)
            detail.update(full=149, estimate=169)
            with self.assertRaises(ValueError):
                evidence.add(row,raw,None,None,None)

    def test_resume_reuses_closed_launch_and_restores_server_on_error(self):
        design = json.loads(sup.CONFIG.read_bytes())
        jobs = roots6.schedule(design)
        p = dict(design=design, jobs=jobs)
        original = engine6.server
        with patch.object(audit6, "frozen", return_value=(p, {"qwen":{}})), \
             patch.object(study6, "remaining", side_effect=[(2,1,True),(1,1,False)]), \
             patch.object(engine6, "launch", side_effect=RuntimeError("test callback")) as launch:
            with self.assertRaisesRegex(RuntimeError, "test callback"):
                sup.run(Path("unused"))
        self.assertIs(engine6.server, original)
        self.assertEqual(launch.call_count, 1)
        _, _, job, path, order, _ = launch.call_args.args
        self.assertEqual(job["id"], "roots-01")
        self.assertEqual(path.name, "attempt-001")
        self.assertEqual(order[1:-1], job["groups"][1])

    def test_only_whitelisted_files_and_no_overwrite(self):
        with TemporaryDirectory() as tmp:
            source, out = Path(tmp)/"source", Path(tmp)/"archive"
            folder = source/"roots-00/attempt-000"
            (folder/"raw").mkdir(parents=True)
            (source/"frozen").mkdir()
            for name in ("qwen.json.gz", "protocol.json"):
                (source/"frozen"/name).write_bytes(b"fixture")
            (folder/"apc-on.log").write_bytes(b"log")
            f = folder/"raw/example.json.gz"
            f.write_bytes(b"first")
            sup.collect(source, out)
            self.assertFalse((out/"roots-00/attempt-000/apc-on.log").exists())
            f.write_bytes(b"changed")
            with self.assertRaises(ValueError):
                sup.collect(source, out)
            self.assertEqual((out/f.relative_to(source)).read_bytes(), b"first")
