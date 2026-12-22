"""No GPU or vLLM installation needed to verify the scheduler accounting."""

import json
import tempfile
import unittest
from pathlib import Path

from rollout_bench.scheduler_stats import ReplayCounter, read_stats


class ReplayCounterTests(unittest.TestCase):
    def test_prefix_hit_and_new_decode_position_excluded(self):
        c = ReplayCounter()
        c.preempt("r", 67)
        c.schedule("r", 64, 4)
        self.assertNotIn("r", c.pending)
        self.assertEqual(c.finish("r"), 3)
        self.assertEqual(c.finish("never_preempted"), 0)

    def test_full_reuse_after_preemption(self):
        c = ReplayCounter()
        c.preempt("r", 64)
        c.schedule("r", 64, 1)
        self.assertEqual(c.finish("r"), 0)

    def test_repeat_preemption_and_chunking(self):
        c = ReplayCounter()
        c.preempt("r", 100)
        c.schedule("r", 16, 32)
        c.preempt("r", 48)
        c.schedule("r", 32, 32)
        c.schedule("r", 64, 40)
        self.assertEqual(c.finish("r"), 32 + 32 + 36)
        self.assertFalse(c.pending)
        self.assertFalse(c.tokens)

    def test_interleaved_abort_and_id_reuse(self):
        c = ReplayCounter()
        c.preempt("a", 128)
        c.preempt("b", 40)
        c.schedule("a", 0, 5)
        self.assertEqual(c.finish("a"), 5)
        self.assertNotIn("a", c.pending)
        c.schedule("b", 32, 10)
        self.assertEqual(c.finish("b"), 8)
        self.assertEqual(c.finish("a"), 0)


class SchedulerWindowTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "probe.jsonl"
        self.row = dict(id="a", status="FINISHED_LENGTH_CAPPED", preemptions=2,
                        replayed=29, blocks_total=17, block_bytes=262144, active_peak=12,
                        scheduled_delta=120)

    def write_rows(self, *rows):
        self.path.write_bytes(b"".join((json.dumps(r) + "\n").encode() for r in rows))

    def test_byte_offset_peak_and_block_geometry(self):
        warmup = dict(self.row, id="warmup", active_peak=16)
        self.write_rows(warmup)
        offset = self.path.stat().st_size
        second = dict(self.row, id="b", active_peak=2, preemptions=1, replayed=0,
                      scheduled_delta=0)
        self.write_rows(warmup, self.row, second)
        stats = read_stats(self.path, offset, 2)
        self.assertFalse(stats["scheduler_warnings"])
        self.assertEqual(stats["scheduler_requests"], 2)
        self.assertEqual(stats["scheduler_preemptions"], 3)
        self.assertEqual(stats["preempted_requests"], 2)
        self.assertEqual(stats["rescheduled_requests"], 1)
        self.assertEqual(stats["rescheduled_tokens"], 29)
        self.assertEqual(stats["scheduled_tokens"], 120)
        self.assertEqual(stats["rescheduled_ratio"], 29 / 120)
        self.assertEqual(stats["kv_active_mib_peak"], 3)
        self.assertEqual(stats["kv_pool_mib"], 4.25)
        self.assertEqual(stats["kv_blocks_usable"], 16)
        self.assertEqual(stats["kv_active_ratio_peak"], 0.75)

    def test_failed_or_unreliable_windows_return_null(self):
        self.assertTrue(read_stats(self.path, 0)["scheduler_warnings"])
        self.path.write_bytes(b'{"broken":')
        self.assertTrue(read_stats(self.path, 0)["scheduler_warnings"])
        for rows in (
            [], [self.row], [self.row, self.row],
            [self.row, dict(self.row, id="b", replayed=512)],
            [self.row, dict(self.row, id="b", blocks_total=33)],
            [self.row, dict(self.row, id="b", active_peak=17)],
            [self.row, dict(self.row, id="b", status="FINISHED_ABORTED")],
            [self.row, dict(self.row, id="b", preemptions=0)],
        ):
            with self.subTest(rows=rows):
                self.write_rows(*rows)
                stats = read_stats(self.path, 0, 2)
                self.assertTrue(stats["scheduler_warnings"])
                self.assertIsNone(stats["rescheduled_tokens"])
                self.assertIsNone(stats["kv_active_mib_peak"])


if __name__ == "__main__":
    unittest.main()
