import csv
import json
import tempfile
import unittest
from pathlib import Path

from rollout_bench.compare import compare


def _fixture(root, model="small", apc="on", kv_mib=28):
    root.mkdir()
    spec = dict(name="mixed", concurrency=2, turns=2, groups=2, samples_per_prompt=1,
                prompt_tokens=96, output_tokens=[8, 16])
    meta = dict(apc=apc, kv_mib=kv_mib, seed=5, fixed_length=True, repetitions=3,
                scenarios=[spec], servers={})
    rows = []
    # Three different throughput ratios with median 5/6. The ratio of the two
    # throughput medians would be 1, which would lose the pairing.
    for strategy, rates in (("baseline", [10, 12, 60]), ("kv", [12, 4, 50])):
        label = f"apc-{apc}-{strategy}"
        meta["servers"][label] = {"model": model, "scheduler_file": f"{label}.jsonl"}
        for rep, rate in enumerate(rates, 1):
            rows.append(dict(
                variant=label, strategy=strategy, scenario=spec["name"], repeat=rep,
                plan_sha256="a" * 64, cache_salt=f"{root.name}-{strategy}-{rep}",
                concurrency=2, turns=2, planned_requests=4, successful_requests=4,
                requests=4, failed_requests=0, skipped_requests=0,
                planned_trajectories=2, completed_trajectories=2, input_tokens=500,
                output_tokens=48, makespan_s=48 / rate, output_tokens_s=rate,
                ready_latency_ms_p95=120, latency_ms_p95=110, ttft_ms_p95=20,
                prefix_hit_rate=.2 if apc == "on" else None, preemptions=1,
                prefix_hits_tokens=100 if apc == "on" else 0, prefix_queries_tokens=500 if apc == "on" else 0,
                kv_blocks_usable=143, kv_budget_bytes=kv_mib * 2**20,
                kv_active_mib_peak=20, kv_active_ratio_peak=.8, history_refill_tokens=8,
                admission_deferrals=2 if strategy == "kv" else 0, admission_backfills=0,
            ))
    (root / "manifest.json").write_text(json.dumps(meta), encoding="utf-8")
    (root / "summary.json").write_text(json.dumps(rows[::-1]), encoding="utf-8")
    return root


class ComparisonTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.base = Path(tmp.name)
        self.out = self.base / "compared"
        self.run = _fixture(self.base / "first")

    def test_paired_medians_and_reproducible_tables(self):
        runs = [self.run, _fixture(self.base / "second", "large", kv_mib=27.125),
                _fixture(self.base / "off", apc="off")]
        pairs, groups = compare(runs, self.out)
        self.assertEqual((len(pairs), len(groups)), (9, 3))
        result = groups[0]
        self.assertEqual(result["model"], "small")
        self.assertAlmostEqual(result["throughput_ratio"], 5 / 6)
        self.assertAlmostEqual(result["throughput_ratio_min"], 1 / 3)
        self.assertEqual(result["throughput_ratio_max"], 1.2)
        self.assertEqual(result["kv_wins"], 1)
        self.assertEqual(result["baseline_first"], 0)
        self.assertEqual(pairs[0]["first_strategy"], "kv")
        self.assertEqual(result["delta_output_tokens_s"], -8)
        self.assertIsNone(result["kv_rescheduled_tokens"])
        self.assertIsNone(groups[-1]["delta_prefix_hit_rate"])
        with (self.out / "pairs.csv").open(encoding="utf-8-sig", newline="") as stream:
            rows = list(csv.DictReader(stream))
            self.assertEqual(len(rows), 9)
        overview = (self.out / "index.html").read_text(encoding="utf-8")
        self.assertIn("9 对实测", overview)
        self.assertIn("<strong>72</strong>", overview)
        self.assertIn('value="request_reuse_rate"', overview)
        self.assertEqual(float(rows[0]["throughput_ratio"]), 1.2)
        self.assertEqual(rows[-1]["baseline_prefix_hit_rate"], "")
        text = (self.out / "tables.md").read_text(encoding="utf-8")
        for content in ("0.833×", "就绪 P95", "27.125 MiB", "—", "前缀缓存关"):
            self.assertIn(content, text)
        before = (self.out / "aggregate.csv").read_bytes()
        compare(runs, self.out)
        self.assertEqual((self.out / "aggregate.csv").read_bytes(), before)

    def test_multiple_runs_with_same_model(self):
        second = _fixture(self.base / "more")
        pairs, groups = compare([self.run, second], self.out)
        self.assertEqual(len(pairs), 6)
        self.assertEqual(groups[0]["pairs"], 6)
        self.assertEqual(groups[0]["kv_wins"], 2)
        with self.assertRaisesRegex(ValueError, "reused window"):
            compare([self.run, self.run], self.out)

    def test_invalid_pairs_are_rejected_before_writing(self):
        path = self.run / "summary.json"
        original = path.read_text(encoding="utf-8")
        for key, value in (("plan_sha256", "b" * 64), ("input_tokens", 499),
                           ("output_tokens", 40), ("failed_requests", 1),
                           ("strategy", "baseline"), ("schedule_balance_error", 1),
                           ("prefix_hit_rate", .1), ("kv_budget_bytes", 1024), ("output_tokens_s", 999),
                           ("ready_latency_ms_p95", 20), ("latency_ms_p95", float("nan"))):
            with self.subTest(field=key):
                rows = json.loads(original)
                rows[0][key] = value
                path.write_text(json.dumps(rows), encoding="utf-8")
                with self.assertRaises(ValueError):
                    compare([self.run], self.out)
                self.assertFalse(self.out.exists())
        path.write_text(json.dumps(json.loads(original)[1:]), encoding="utf-8")
        with self.assertRaises(ValueError):
            compare([self.run], self.out)

    def test_model_mismatch(self):
        path = self.run / "manifest.json"
        meta = json.loads(path.read_text(encoding="utf-8"))
        meta["servers"]["apc-on-kv"]["model"] = "other"
        path.write_text(json.dumps(meta), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "model mismatch"):
            compare([self.run], self.out)


if __name__ == "__main__":
    unittest.main()
