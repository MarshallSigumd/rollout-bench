"""CPU-only checks against fixed windows and hand-computed boundary examples."""
from __future__ import annotations

import json
import unittest

from rollout_bench.metrics7 import _Copies, _width, extract
from rollout_bench.study3 import ROOT, load


def archived(series, job, name):
    source = ROOT/"experiments"/series
    folder = source/job
    meta = json.loads((folder/"manifest.json").read_bytes())
    raw = load(folder/"raw"/(name+".json.gz"))
    plan = load(source/"frozen"/(meta["model"]+".json.gz"))[raw["case"]]
    return raw, plan, meta


def fixed(arm):
    return archived("round6-supplement", "roots-00/attempt-000", "166-long_tool-"+arm)


class TestMetrics7(unittest.TestCase):
    def test_fixed_roots(self):
        raw, plan, meta = fixed("keep_root6")
        extra, calls, steps = extract(raw, plan, meta)
        self.assertEqual((len(calls), len(steps)), (16, 708))
        self.assertEqual(extra["return_output_peak"], 3)
        self.assertEqual(extra["return_output_steps"], 624)
        self.assertEqual(extra["four_output_steps"], 0)
        self.assertEqual(extra["physical_peak"], 121)
        self.assertEqual(extra["duplicate_peak"], 3)
        self.assertEqual(extra["shared_duplicate_peak"], 0)
        self.assertEqual(extra["version_count"], 316)
        self.assertEqual(extra["rank7_trajectory"], "g0003-s000")
        self.assertEqual(extra["rank8_trajectory"], "g0003-s001")
        self.assertAlmostEqual(extra["rank8_end_ms"], extra["last_topic_end_ms"])
        self.assertAlmostEqual(extra["all_group_ms"], 1000*raw["duration"])
        self.assertEqual(sum(s["output_width"] for s in steps), 2048)
        self.assertEqual(sum(s["return_output_width"] for s in steps), 1536)
        self.assertIsNone(steps[-1]["adjacent_ms"])
        self.assertEqual(sum(c["tail_miss"] for c in calls), 128)
        fields = ("hit_same", "hit_other", "replaced_miss", "resident_miss", "tail_miss",
                  "apc_off_miss")
        for c in calls:
            self.assertEqual(sum(c[k] for k in fields), c["history_tokens"])
            self.assertLessEqual(c["first_step"], c["first_output_step"])
            self.assertLessEqual(c["first_output_step"], c["release_step"])
            self.assertLessEqual(c["decision_end_ms"], c["issue_ms"]+.001)
            self.assertLessEqual(c["issue_ms"], c["first_token_ms"])
            self.assertLessEqual(c["first_token_ms"], c["end_ms"])
            self.assertLessEqual(c["first_hard_decision"], c["decision"])
            self.assertIn(c["decision"], c["hard_fit_decisions"])
            self.assertEqual(c["topic_common_blocks"], 31 if c["turn"] == 1 else 32)
        later = next(c for c in calls if c["turn"] == 2 and c["trajectory"] == "g0001-s000")
        self.assertEqual(later["first_hard_decision"], 10)
        self.assertIn(14, later["hard_fit_decisions"])
        self.assertEqual(later["decision"], 17)

    def test_from_first_token_and_decode(self):
        extra, _, steps = extract(*fixed("affinity"))
        self.assertEqual(len(steps), 516)
        self.assertEqual(extra["four_output_steps"], 333)
        self.assertEqual(extra["four_decode_steps"], 331)
        self.assertEqual(extra["four_output_steps"],
                         sum(s["return_output_width"] >= 4 for s in steps))
        self.assertEqual(extra["four_decode_steps"],
                         sum(s["return_decode_width"] >= 4 and s["pure"] for s in steps))
        self.assertTrue(all(s["return_width_gap"] >= 0 for s in steps))
        self.assertEqual(extra["version_count"], sum(s["allocated"] for s in steps))

    def test_preemptions_do_not_count_as_output(self):
        raw, plan, meta = archived("round5/formal", "qwen-main", "040-grouped-cohort")
        extra, calls, steps = extract(raw, plan, meta)
        self.assertEqual(sum(c["replay"] for c in calls), 379)
        self.assertEqual(sum(s["preemptions"] for s in steps), 6)
        self.assertEqual(sum(s["output_width"] for s in steps), 2048)
        self.assertIsNone(extra["four_decode_share"])
        self.assertIsNone(extra["return_queue_p95"])
        self.assertLessEqual(extra["first_group_ms"], extra["half_group_ms"])
        self.assertLessEqual(extra["half_group_ms"], extra["all_group_ms"])
        self.assertEqual(extra["physical_peak"], 148)

    def test_mixed_runs_and_missing_interval(self):
        pairs = [(4, 0), (4, 4), (4, 4), (0, 0), (3, 3), (4, 4)]
        rows = [dict(return_output_width=o, pure_return_width=p, client_return_inflight=4,
                     adjacent_ms=1 if j < 5 else None) for j, (o, p) in enumerate(pairs)]
        e = _width(rows)
        self.assertEqual(e["four_output_share"], 4/5)
        self.assertEqual(e["four_decode_share"], 3/5)
        self.assertEqual(e["four_decode_within"], 3/4)
        self.assertEqual(e["four_output_longest"], 3)
        self.assertEqual(e["four_decode_longest"], 2)
        self.assertEqual(e["four_decode_runs"], 2)
        self.assertEqual(e["four_decode_gaps"], 2)

    def test_versions_physical_copies_and_reference_counts(self):
        copies = _Copies({k: {"input_tokens": 17} for k in range(3)},
                         {0: (5,), 1: (5,), 2: (5,)})
        row = dict(active=2, usable=3, tasks=[[0, 0, 16], [1, 0, 16]],
                   blocks=[[0, [], [0], []], [1, [], [1], []]])
        s = copies.run(row)
        self.assertEqual((s["duplicates"], s["shared_duplicates"], s["refs"]), (1, 1, 2))
        copies.release(0)
        s = copies.run(dict(active=2, usable=3, tasks=[[2, 16, 1]], blocks=[[2, [1], [2], []]]))
        self.assertEqual((s["duplicates"], s["resident_duplicates"], s["max_refs"]), (0, 1, 2))
        self.assertEqual(s["slot_changes"][0][1], [[1, 2]])
        copies.release(2)
        copies.release(1)
        self.assertFalse(copies.refs)

    def test_corrupt_shared_input_and_pool(self):
        raw, plan, meta = fixed("keep_root6")
        plan[0]["prompt_ids"][0] += 1
        with self.assertRaisesRegex(ValueError, "shared slot"):
            extract(raw, plan, meta)
        with self.assertRaisesRegex(ValueError, "pool drift"):
            extract(raw, plan, dict(meta, pool=147))


if __name__ == "__main__":
    unittest.main()
