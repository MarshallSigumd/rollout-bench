"""Reproduce the quantitative claims in docs/results.md from the bundled GPU traces."""

import csv
import itertools
import json
import tempfile
import unittest
from collections import defaultdict
from pathlib import Path
from statistics import median

from rollout_bench.check import check_run
from rollout_bench.compare import compare
from rollout_bench.triple import ARMS, compare as compare_triple


DATA = Path(__file__).resolve().parents[1] / "experiments"


class ArchiveTests(unittest.TestCase):
    def test_three_way_reproduction(self):
        root = DATA / "triple"
        runs = [root / "qwen", root / "smol"]
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            triples, groups = compare_triple(runs, out)
            self.assertEqual((len(triples), len(groups)), (36, 6))
            for name in ("triples.csv", "aggregate.csv", "tables.md"):
                self.assertEqual((root / name).read_bytes(), (out / name).read_bytes(), name)
            view = (out / "index.html").read_text(encoding="utf-8")
            self.assertEqual(view.count("data-batch="), 36)
        self.assertEqual(sum(3 * row["requests"] for row in triples), 864)
        self.assertEqual(sum(3 * row["output_tokens"] for row in triples), 110592)
        for group in groups:
            runs_in_group = [r for r in triples if r["model"] == group["model"]
                             and r["scenario"] == group["scenario"]]
            self.assertEqual(group["n"], 6)
            self.assertTrue(group["balanced"])
            self.assertCountEqual([tuple(r["order"].split("/")) for r in runs_in_group],
                                  itertools.permutations(ARMS))
            for ref in ("baseline", "kv"):
                # Each batch emits exactly 1,024 tokens. Derive effects from durations alone.
                deltas = [100 * (r[ref + "_makespan_s"] / r["span_makespan_s"] - 1)
                          for r in runs_in_group]
                loo = [median(deltas[:i] + deltas[i+1:]) for i in range(len(deltas))]
                self.assertAlmostEqual(median(deltas), group[f"span_vs_{ref}_pct"])
                self.assertAlmostEqual(min(loo), group[f"span_vs_{ref}_loo_min"])
                self.assertAlmostEqual(max(loo), group[f"span_vs_{ref}_loo_max"])
        for run in runs:
            old = DATA / run.name
            meta = json.loads((run / "manifest.json").read_text(encoding="utf-8"))
            previous = json.loads((old / "manifest.json").read_text(encoding="utf-8"))
            for field in ("seed", "temperature", "top_p", "model_revision", "packages", "warmup_requests"):
                self.assertEqual(meta[field], previous[field])
            self.assertEqual(meta["servers"]["apc-on-span"], previous["servers"]["apc-on-kv"])
            ref = old / "apc-on-baseline" / "01-mixed_c8" / "plan.jsonl"
            for arm in ARMS:
                plan = run / f"apc-on-{arm}" / "01-mixed_c8" / "plan.jsonl"
                self.assertEqual(ref.read_bytes(), plan.read_bytes())

    def test_paired_tables_from_raw_records(self):
        for root, repeats, preemptions, replay, wins in (
            (DATA, 4, 56, 9843, 11),
            (DATA / "replication", 2, 28, 4918, 9),
        ):
            runs = [root / "qwen", root / "smol"]
            for run in runs:
                self.assertEqual(check_run(run), (10 * repeats, 96 * repeats, 10240 * repeats))
            with tempfile.TemporaryDirectory() as tmp:
                out = Path(tmp)
                pairs, groups = compare(runs, out)
                for name in ("pairs.csv", "aggregate.csv", "tables.md"):
                    self.assertEqual((out / name).read_bytes(), (root / name).read_bytes(), name)
            self.assertEqual(len(pairs), 10 * repeats)
            self.assertEqual(len(groups), 10)
            self.assertTrue(all(g["baseline_first"] == repeats // 2 for g in groups))
            self.assertEqual(sum(g["kv_wins"] for g in groups), wins)
            for key, total in (("preemptions", preemptions), ("rescheduled_tokens", replay)):
                self.assertEqual(sum(p["baseline_" + key] for p in pairs), total)
                self.assertEqual(sum(p["kv_" + key] for p in pairs), 0)

    def test_mixed_timeline_and_peak_calls(self):
        peaks = {"quiet_c2": (2, 2), "uniform_c8": (8, 5), "mixed_c8": (8, 6),
                 "shared_c8": (8, 8), "tool_c8": (8, 7)}
        for model, delays in (("qwen", (6.1, 1815.5)), ("smol", (3.3, 996.6))):
            root = DATA / model
            waiting = defaultdict(list)
            for row in json.loads((root / "summary.json").read_text(encoding="utf-8")):
                with (root / row["folder"] / "requests.csv").open(encoding="utf-8-sig", newline="") as f:
                    calls = list(csv.DictReader(f))
                events = [(float(c["start_s"]), 1) for c in calls]
                events.extend((float(c["end_s"]), -1) for c in calls)
                live = peak = 0
                for _, change in sorted(events):
                    live += change
                    peak = max(peak, live)
                arm = int(row["strategy"] == "kv")
                self.assertEqual(peak, peaks[row["scenario"]][arm])
                if row["scenario"] == "mixed_c8":
                    longest = max(calls, key=lambda c: int(c["budget"]))
                    self.assertEqual(longest["trajectory"], "g0005-s000")
                    self.assertEqual(float(longest["end_s"]), row["makespan_s"])
                    waiting[arm].append(float(longest["client_queue_ms"]))
            for arm, expected in enumerate(delays):
                self.assertEqual(len(waiting[arm]), 4)
                self.assertAlmostEqual(median(waiting[arm]), expected, places=1)
