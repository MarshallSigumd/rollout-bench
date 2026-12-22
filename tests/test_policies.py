"""Exercise the admission decisions through the same event loop as live runs."""
import unittest

from rollout_bench.admission import Admission
from rollout_bench.bench import _schedule
from rollout_bench.local import block_bytes
from rollout_bench.runner import prepare, dispatch, summarize
from rollout_bench.workloads import Scenario
from types import SimpleNamespace
from test_runner import Stub


class PolicyTests(unittest.TestCase):
    def test_known_models_and_capacity(self):
        qwen = dict(hidden_size=896, num_attention_heads=14, num_key_value_heads=2, num_hidden_layers=24)
        smol = dict(hidden_size=576, num_attention_heads=9, num_key_value_heads=3, num_hidden_layers=30)
        self.assertEqual(block_bytes(qwen), 196608)
        self.assertEqual(block_bytes(smol), 368640)

    def test_admission_backfill_preserves_outputs_and_accounts_for_wait(self):
        spec = Scenario("capacity", 8, 1, 8, 272, (192, 64, 192, 64, 128, 256, 64, 64))
        policy = Admission(148, 16, True)
        client = Stub()
        rows, _, duration = dispatch(spec, client, prepare(spec, client, 1), "one", True, policy)
        stats = policy.stats()
        self.assertEqual(stats["admission_admitted"], 8)
        self.assertGreaterEqual(stats["admission_backfills"], 1)
        self.assertGreaterEqual(stats["admission_deferrals"], 1)
        self.assertLessEqual(stats["admission_reserved_peak"], 148)
        _, summary = summarize(spec, rows, duration)
        self.assertEqual(summary["output_tokens"], 1024)
        for row in rows:
            self.assertAlmostEqual(row["ready_latency_ms"], row["client_queue_ms"] + row["latency_ms"])
        self.assertGreater(summary["ready_latency_ms_p95"], summary["latency_ms_p95"])

    def test_no_deadlock_with_tool_wait(self):
        spec = Scenario("tools", 5, 1, 4, 96, (10, 20), turns=2, tool_wait_ms=3)
        policy = Admission(16, 16, True)
        client = Stub()
        rows, _, _ = dispatch(spec, client, prepare(spec, client, 1), "salt", True, policy)
        self.assertEqual(len(rows), 10)
        self.assertTrue(all(not row["error"] for row in rows))

    def test_repeats_are_counterbalanced(self):
        policies = [("x", "baseline"), ("y", "kv")]
        result = list(_schedule(SimpleNamespace(repeat=4), ["A", "B"], policies))
        for scenario in ("A", "B"):
            sequence = [p for _, name, _, p in result if name == scenario]
            self.assertEqual(sequence[::2].count("baseline"), 2)
            self.assertEqual(sequence[1::2].count("baseline"), 2)
            for i in range(0, 8, 2):
                self.assertEqual(set(sequence[i:i+2]), {"baseline", "kv"})
