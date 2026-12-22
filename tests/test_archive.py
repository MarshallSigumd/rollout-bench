"""Reproduce the quantitative claims in docs/results.md from the bundled GPU traces."""

import csv
import json
import tempfile
import unittest
from collections import defaultdict
from pathlib import Path
from statistics import median

from rollout_bench.check import check_run
from rollout_bench.compare import compare


DATA = Path(__file__).resolve().parents[1] / "experiments"


class ArchiveTests(unittest.TestCase):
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
