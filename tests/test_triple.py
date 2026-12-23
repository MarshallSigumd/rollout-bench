"""Small deterministic CPU fixtures for three-way comparison and validation."""

import hashlib
import json
import tempfile
import unittest
from dataclasses import asdict
from pathlib import Path

from rollout_bench.bench import csv_file, json_file
from rollout_bench.runner import summarize
from rollout_bench.triple import ARMS, _timeline, compare
from rollout_bench.workloads import Scenario


def _lines(path, objects):
    path.write_text("".join(json.dumps(o) + "\n" for o in objects), encoding="utf-8", newline="\n")


def _fixture(root, repeats=3, model="tiny"):
    spec = Scenario("mixed_c8", 2, 1, 2, 4, (8, 16))
    meta = dict(apc="on", strategy="triple", kv_mib=28, seed=2, mode="external", servers={},
                fixed_length=True, repetitions=repeats, scenarios=[asdict(spec)])
    rates = dict(baseline=(10, 12, 60), kv=(12, 4, 50), span=(12, 16, 30))
    records = []
    for rep in range(repeats):
        for arm in ARMS[rep:] + ARMS[:rep]:
            duration = 24 / rates[arm][rep]
            label = "apc-on-" + arm
            meta["servers"][label] = dict(model=model, scheduler_probe=False)
            folder = f"{label}/{rep + 1:02d}-{spec.name}"
            path = root / folder
            path.mkdir(parents=True)
            calls, tokens, plan = [], [], []
            for i, budget in enumerate(spec.output_tokens):
                start, end = (0, duration / 2) if i == 0 else (.025, duration)
                name = f"g{i}"
                plan.append(dict(id=name, budgets=[budget], prompt_ids=[i] * 4))
                tokens.append(dict(trajectory=name, turn=1, output_ids=[7] * budget))
                calls.append(dict(trajectory=name, group=name, turn=1, start_s=start, end_s=end,
                                  input_tokens=4, history_tokens=0, output_tokens=budget,
                                  budget=budget, error=None, latency_ms=(end - start) * 1000,
                                  ready_latency_ms=end * 1000, client_queue_ms=start * 1000,
                                  cached_tokens=0, ttft_ms=2, tpot_ms=1))
            traces, stats = summarize(spec, calls, duration)
            _lines(path / "plan.jsonl", plan)
            _lines(path / "tokens.jsonl", tokens)
            csv_file(path / "requests.csv", calls)
            csv_file(path / "trajectories.csv", traces)
            csv_file(path / "samples.csv", [{"t": 0}, {"t": duration}])
            stats.update(strategy=arm, variant=label, repeat=rep + 1, sample_count=2,
                         cache_salt=f"{root.name}-{arm}-{rep}", folder=folder,
                         plan_sha256=hashlib.sha256((path / "plan.jsonl").read_bytes()).hexdigest(),
                         preemptions=1 if arm == "baseline" else 0,
                         warnings=["test"] if arm == "kv" and rep == 0 else [],
                         kv_blocks_per_engine=149, kv_blocks_usable=148, kv_budget_bytes=28 * 2**20,
                         admission_admitted=2, admission_reserved_peak=3, admission_usable_blocks=148)
            json_file(path / "summary.json", stats)
            records.append(stats)
    json_file(root / "manifest.json", meta)
    json_file(root / "summary.json", records)
    return root


class TripleTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.base = Path(tmp.name)
        self.out = self.base / "out"

    def test_matched_changes_order_and_files(self):
        run = _fixture(self.base / "a")
        second = _fixture(self.base / "b", repeats=1, model="second")
        triples, groups = compare([run, second], self.out)
        self.assertEqual((len(triples), len(groups)), (4, 2))
        self.assertEqual(triples[1]["order"], "kv/span/baseline")
        g = groups[0]
        self.assertTrue(g["balanced"])
        self.assertFalse(groups[1]["balanced"])
        self.assertEqual(g["span_3"], 1)
        self.assertEqual(g["warned_triples"], 1)
        self.assertEqual(g["baseline_preemptions_sum"], 3)
        self.assertIsNone(g["kv_rescheduled_tokens_sum"])
        self.assertEqual(g["span_inflight_peak"], 2)
        self.assertEqual(g["span_longest_queue_ms"], 25)
        self.assertEqual(g["span_short_ready_ms"], 750)
        self.assertEqual(g["span_tail_ms"], 750)
        # Paired changes (+20%, +33.3%, -50%) differ from the ratio of the medians.
        self.assertAlmostEqual(g["span_vs_baseline_pct"], 20)
        self.assertEqual(g["span_vs_baseline_wins"], 2)
        self.assertEqual(g["span_vs_baseline_pct_min"], -50)
        self.assertAlmostEqual(g["span_vs_baseline_pct_max"], 100 / 3)
        self.assertAlmostEqual(g["span_vs_baseline_loo_min"], -15)
        self.assertAlmostEqual(g["span_vs_baseline_loo_max"], 80 / 3)
        self.assertIsNone(groups[1]["span_vs_baseline_loo_min"])
        self.assertEqual(g["span_vs_kv_pct"], 0)
        self.assertEqual(g["span_vs_kv_ties"], 1)
        self.assertEqual(g["span_vs_kv_wins"], 1)
        self.assertAlmostEqual(g["kv_vs_baseline_pct"], -100 / 6)
        files = ["triples.csv", "aggregate.csv", "tables.md", "index.html"]
        before = [(self.out / f).read_bytes() for f in files]
        view = (self.out / "index.html").read_text(encoding="utf-8")
        self.assertEqual(view.count("data-batch="), 4)
        self.assertIn("请求时序对照", view)
        self.assertNotIn("_spans", triples[0])
        compare([run, second], self.out)
        self.assertEqual(before, [(self.out / f).read_bytes() for f in files])

    def test_tied_trajectories_and_touching_endpoints(self):
        calls = [dict(trajectory=a, budget=n, output_tokens=n, turn=t, start_s=s, end_s=s+1,
                      client_queue_ms=q, ready_latency_ms=1000+q)
                 for a, n, t, s, q in [("a", 5, 1, 0, 0), ("b", 2, 1, 1, 1000),
                                       ("b", 3, 2, 2, 0)]]
        self.assertEqual(_timeline(calls), dict(longest_queue_ms=500, short_ready_ms=2000,
                                                 inflight_peak=1, tail_ms=2000))
        self.assertIsNone(_timeline(calls[:1])["tail_ms"])

    def test_reject_duplicate_unmatched_and_changed_data(self):
        run = _fixture(self.base / "x")
        with self.assertRaisesRegex(ValueError, "reused window"):
            compare([run, run], self.out)
        path = run / "manifest.json"
        meta = json.loads(path.read_text(encoding="utf-8"))
        meta["servers"]["apc-on-span"]["model"] = "changed"
        json_file(path, meta)
        with self.assertRaisesRegex(ValueError, "model mismatch"):
            compare([run], self.out)
        meta["servers"]["apc-on-span"]["model"] = "tiny"
        json_file(path, meta)
        path = run / "summary.json"
        rows = json.loads(path.read_text(encoding="utf-8"))
        json_file(path, rows[:-1])
        with self.assertRaisesRegex(ValueError, "incomplete run"):
            compare([run], self.out)
        rows[0], rows[3] = rows[3], rows[0]
        json_file(path, rows)
        with self.assertRaisesRegex(ValueError, "interleaved"):
            compare([run], self.out)
        rows[0], rows[3] = rows[3], rows[0]
        json_file(path, rows)
        (run / rows[0]["folder"] / "plan.jsonl").write_bytes(b"")
        with self.assertRaisesRegex(ValueError, "input plan has changed"):
            compare([run], self.out)
        self.assertFalse(self.out.exists())


if __name__ == "__main__":
    unittest.main()
