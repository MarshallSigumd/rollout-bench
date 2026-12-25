"""CPU-only, hand-calculated examples of four-arm matched reporting."""

import gzip
import json
import re
import tempfile
import unittest
from pathlib import Path
from statistics import median

from rollout_bench.round3_view import COMPARISONS, LABEL, build, build_view


def _trials(repeats=4, **conditions):
    rates = {"baseline": (120, 50, 80, 40), "kv": (40, 50, 30, 35),
             "span": (60, 90, 100, 80), "affinity": (60, 55, 96, 80)}
    rows = []
    for rep in range(repeats):
        for arm in list(rates)[rep:] + list(rates)[:rep]:
            row = dict(model="qwen", scenario="task", description="数学推理", kind="math", pool=148,
                       apc="on", strategy=arm, fixed=True, ordering="interleaved", repeat=rep + 1,
                       plan_hash=f"plan{rep}", audit_pass=True, groups=2, samples_per_prompt=2,
                       concurrency=4, turns=1, requests=4, successful_requests=4, planned_requests=4,
                       planned_trajectories=4, completed_trajectories=4, skipped_requests=0,
                       failed_requests=0, budget_tokens=128, output_tokens=128, input_tokens=256,
                       capped=4, scheduled_steps=96 if arm == "baseline" else 64, warnings=[],
                       output_tokens_s=rates[arm][rep], makespan_s=128 / rates[arm][rep],
                       preemptions=int(arm == "baseline"), active_mean=2.0, first_reuse_rate=0.5,
                       gpu_util_pct_mean=52.0, reward_mean=None)
            row.update(conditions)
            row["cache_salt"] = f"{row['model']}-{row['scenario']}-{row['pool']}-{rep}-{arm}"
            rows.append(row)
    return rows


class RoundThreeViewTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.out = self.root / "out"

    def test_archived_timeline_and_paired_effects(self):
        source = Path(__file__).resolve().parents[1] / "experiments" / "round3" / "qwen-core"
        rows = json.loads((source / "summary.json").read_bytes())
        timeline = json.loads(gzip.decompress((source / "timeline.json.gz").read_bytes()))
        pairs, groups = build([source], self.out)
        page = (self.out / "index.html").read_text(encoding="utf-8")
        traces = [json.loads(t) for t in re.findall('<script type="application/json">(.+?)</script>', page)]
        self.assertEqual((len(pairs), len(groups), len(traces)), (16, 4, 4))
        indexed = {(r["scenario"], r["repeat"], r["strategy"]): r for r in rows}
        recovered = 0
        for group, trace in zip(groups, traces):
            self.assertTrue(group["balanced"])
            self.assertEqual(len(trace), group["n"])
            benefits = {(a, b): [] for a, b in COMPARISONS}
            for repeat, packed in enumerate(trace, 1):
                batch = {arm: indexed[group["scenario"], repeat, arm] for arm in LABEL}
                for a, b in COMPARISONS:
                    benefits[a, b].append(100 * (batch[b]["makespan_s"] / batch[a]["makespan_s"] - 1))
                self.assertEqual(len(packed), 4)
                for arm, (end, deltas, changes, work) in zip(LABEL, packed):
                    row = batch[arm]
                    self.assertEqual(end, round(1e6 * row["makespan_s"]))
                    states = {i: values for i, *values in changes}
                    events = {i: values for i, *values in work}
                    t, decoded = 0, []
                    for i, delta in enumerate(deltas):
                        t += delta
                        if i in states:
                            state = states[i]
                        decoded.append([t / 1000, *state, *events.get(i, [0, 0])])
                    self.assertEqual(decoded, timeline[row["window"]])
                    recovered += len(decoded)
            for (a, b), values in benefits.items():
                key = a + "_vs_" + b
                self.assertAlmostEqual(group[key + "_pct"], median(values))
                loo = [median(values[:i] + values[i+1:]) for i in range(len(values))]
                self.assertAlmostEqual(group[key + "_loo_min"], min(loo))
                self.assertAlmostEqual(group[key + "_loo_max"], max(loo))
        self.assertEqual(recovered, 43142)

    def test_paired_change_step_decomposition_order_and_overwrite(self):
        rows = _trials()
        rows[2]["warnings"] = ["<unverified>"]
        cases = []
        for name, data in (("primary", rows), ("replication", _trials(1, model="smol"))):
            source = self.root / name
            source.mkdir()
            (source / "summary.json").write_text(json.dumps(data), encoding="utf-8")
            cases.append(source)
        pairs, groups = build(cases, self.out)
        self.assertEqual((len(pairs), len(groups)), (5, 2))
        self.assertTrue(groups[0]["balanced"])
        self.assertFalse(groups[1]["balanced"])
        self.assertEqual(groups[0]["warned_windows"], 1)
        self.assertEqual(pairs[1]["order"], "kv/span/affinity/baseline")
        self.assertEqual(groups[0]["baseline_preemptions_sum"], 4)
        self.assertIsNone(groups[0]["span_rescheduled_tokens_sum"])
        # Changes -50%, +10%, +20%, +100% have median 15%, not 70/65-1.
        self.assertAlmostEqual(groups[0]["affinity_vs_baseline_pct"], 15)
        self.assertEqual(groups[0]["affinity_vs_baseline_wins"], 3)
        self.assertAlmostEqual(groups[0]["affinity_vs_baseline_loo_min"], 10)
        self.assertAlmostEqual(groups[0]["affinity_vs_baseline_loo_max"], 20)
        self.assertIsNone(groups[1]["affinity_vs_baseline_loo_min"])
        self.assertEqual(groups[0]["affinity_vs_kv_wins"], 4)
        self.assertEqual(groups[0]["affinity_vs_span_ties"], 2)
        for p in pairs:
            for other in ("baseline", "kv", "span"):
                key = f"affinity_vs_{other}"
                self.assertAlmostEqual(1 + p[key + "_pct"] / 100,
                                       (1 + p[key + "_steps_s_pct"] / 100) *
                                       (1 + p[key + "_output_per_step_pct"] / 100))
        files = ("index.html", "tables.md", "pairs.csv", "aggregate.csv")
        before = [(self.out / s).read_bytes() for s in files]
        build(cases, self.out)
        self.assertEqual(before, [(self.out / s).read_bytes() for s in files])
        page = before[0].decode("utf-8")
        for s in ("80 个成功请求", "+15.00%", "52.00", "50.00", "前缀亲和", "逐组 CSV", "&lt;unverified&gt;",
                  'href="pairs.csv"', 'href="aggregate.csv"', 'data-ref="span"', "调度步数"):
            self.assertIn(s, page)
        self.assertNotIn("<unverified>", page)
        self.assertNotIn("https://", page)
        self.assertNotIn(str(self.root), page)

    def test_natural_output_has_no_speed_claim_even_when_token_counts_match(self):
        rows = _trials(2, fixed=False, description="<script>attack()</script>", reward_mean=.5)
        rows[3].update(output_tokens=96, makespan_s=1.6, capped=2)
        pairs, groups = build_view(self.out, rows)
        self.assertTrue(all(p["affinity_vs_baseline_pct"] is None for p in pairs))
        self.assertFalse(groups[0]["comparable"])
        self.assertIsNone(groups[0]["affinity_vs_span_wins"])
        self.assertEqual(groups[0]["affinity_output_tokens_sum"], 224)
        self.assertEqual(groups[0]["affinity_stop_rate"], .25)
        page = (self.out / "index.html").read_text(encoding="utf-8")
        self.assertIn("不计算加速比例", page)
        self.assertIn("&lt;script&gt;attack()", page)
        self.assertNotIn("<script>attack()", page)
        self.assertNotIn("吞吐变化分解", page)
        self.assertNotIn("+10.00%", page)
        self.assertNotIn('<section class="trace"', page)

    def test_timeline_keeps_every_step_and_validates_totals(self):
        rows = _trials(2)
        series = {}
        for r in rows:
            window = str(r["repeat"]) + "-" + r["strategy"]
            r.update(window=window, scheduled_steps=4, prefill_tokens=7, rescheduled_tokens=2,
                     active_mean=1.5, actual_mean=7)
            reserved = 155 if r["strategy"] == "baseline" else 120
            series[window] = [[.125, reserved, 9, 2, 7, 0], [.530, reserved, 9, 2, 0, 0],
                              [1.332, 20, 5, 1, 0, 2], [2.222, 20, 5, 1, 0, 0]]
        (self.root / "summary.json").write_text(json.dumps(rows), encoding="utf-8")
        path = self.root / "timeline.json.gz"
        path.write_bytes(gzip.compress(json.dumps(series).encode()))
        pairs, _ = build([self.root], self.out)
        self.assertNotIn("_chart", pairs[0])
        self.assertNotIn("_chart", (self.out / "pairs.csv").read_text(encoding="utf-8-sig"))
        page = (self.out / "index.html").read_text(encoding="utf-8")
        self.assertIn('引擎逐步轨迹', page)
        batches = json.loads(re.search('<script type="application/json">(.+?)</script>', page)[1])
        self.assertEqual(len(batches), 2)
        self.assertEqual(batches[1][0][1:], [[125, 405, 802, 890],
                                             [[0, 155, 9, 2], [2, 20, 5, 1]],
                                             [[0, 7, 0], [2, 0, 2]]])
        series["1-kv"][2][-1] = 3
        path.write_bytes(gzip.compress(json.dumps(series).encode()))
        with self.assertRaisesRegex(ValueError, "timeline total"):
            build([self.root], self.out)
        series["1-kv"][2][-1] = 2
        series["1-kv"][3][2] = 8
        path.write_bytes(gzip.compress(json.dumps(series).encode()))
        with self.assertRaisesRegex(ValueError, "timeline mean"):
            build([self.root], self.out)
        series.pop("1-kv")
        path.write_bytes(gzip.compress(json.dumps(series).encode()))
        with self.assertRaisesRegex(ValueError, "windows differ"):
            build([self.root], self.out)

    def test_manifest_checks_order_workload_and_total_budget(self):
        from rollout_bench.study3 import windows
        case = dict(name="task", kind="math", groups=2, samples_per_prompt=2,
                    ordering="interleaved", fixed=True, concurrency=4, description="数学推理",
                    prompt_tokens=64, output_tokens=[16, 48], tool_wait_ms=0)
        meta = dict(model="qwen", pool=148, apc="on", repeats=2, cases=[case])
        inputs = {(r["repeat"], r["strategy"]): r for r in _trials(2)}
        rows = [dict(inputs[rep, arm], window=name, tool_wait_ms=0)
                for _, rep, arm, name in windows(meta)]
        manifest = self.root / "manifest.json"
        summary = self.root / "summary.json"
        manifest.write_text(json.dumps(meta), encoding="utf-8")
        summary.write_text(json.dumps(rows), encoding="utf-8")
        _, groups = build([self.root], self.out)
        self.assertEqual(groups[0]["budget_pattern"], [16, 48])
        self.assertEqual(groups[0]["prompt_target"], 64)
        for invalid, reason in ((rows[:4], "incomplete"), (rows[::-1], "order"),
                                ([dict(r, input_tokens=260) for r in rows], "prompt size"),
                                ([dict(r, tool_wait_ms=5) for r in rows], "conditions"),
                                ([dict(r, budget_tokens=127) for r in rows], "budget")):
            summary.write_text(json.dumps(invalid), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, reason):
                build([self.root], self.out)

    def test_feedback_gains_cannot_be_reported_as_speedups(self):
        rows = _trials(2, turns=2, kind="feedback", fixed=False, requests=8, successful_requests=8,
                       planned_requests=8, first_reward_mean=.25, reward_mean=.5, capped=4, stopped=4,
                       corrected_count=2, regressed_count=1, first_format_errors=2)
        pairs, groups = build_view(self.out, rows)
        g = groups[0]
        self.assertIsNone(g["affinity_vs_span_pct"])
        self.assertTrue(all(p["affinity_vs_baseline_pct"] is None for p in pairs))
        self.assertEqual(g["affinity_corrected_count_sum"], 4)
        self.assertEqual(g["kv_regressed_count_sum"], 2)
        self.assertEqual(g["baseline_first_format_errors_sum"], 4)
        page = (self.out / "index.html").read_text(encoding="utf-8")
        for term in ("首轮得分中位数", "改对合计", "失分合计", "按首轮答案反馈正误", "25.00%"):
            self.assertIn(term, page)
        self.assertNotIn("吞吐变化分解", page)
        rows[0]["first_format_errors"] = 4
        with self.assertRaisesRegex(ValueError, "format"):
            build_view(self.out, rows)
        rows[0].update(first_format_errors=2, corrected_count=3)
        with self.assertRaisesRegex(ValueError, "feedback"):
            build_view(self.out, rows)

    def test_fixed_generation_with_missing_cap_is_descriptive(self):
        _, groups = build_view(self.out, _trials(1, capped=3))
        self.assertFalse(groups[0]["comparable"])
        self.assertIsNone(groups[0]["affinity_vs_baseline_pct"])
        with self.assertRaisesRegex(ValueError, "stop counts"):
            build_view(self.out, _trials(1, capped=3, stopped=0))

    def test_do_not_filter_unequal_windows_for_summary(self):
        for changes in (dict(input_tokens=253), dict(capped=3)):
            rows = _trials(2)
            rows[0].update(changes)
            pairs, groups = build_view(self.out, rows)
            self.assertIsNone(pairs[0]["affinity_vs_span_pct"])
            self.assertIsNotNone(pairs[1]["affinity_vs_span_pct"])
            self.assertFalse(groups[0]["comparable"])
            self.assertIsNone(groups[0]["affinity_vs_baseline_pct"])

    def test_reject_bad_workload_identity_incomplete_or_unverified_windows(self):
        for change in (dict(plan_hash="edited"), dict(plan_hash=""), dict(audit_pass=False),
                       dict(completed_trajectories=3), dict(failed_requests=1),
                       dict(successful_requests=3), dict(requests=3), dict(budget_tokens=127),
                       dict(output_tokens=127), dict(makespan_s=0), dict(output_tokens_s=1000),
                       dict(kv_blocks_usable=150), dict(strategy="kv"), dict(scheduled_steps=0),
                       dict(repeat=3), dict(first_reuse_rate=1.1), dict(preemptions=float("nan"))):
            with self.subTest(change=change):
                rows = _trials(1)
                rows[0].update(change)
                with self.assertRaises(ValueError):
                    build_view(self.out, rows)
        rows = _trials()
        for bad_rows in ([], rows[:-1], rows + rows, rows[4:]):
            with self.assertRaises(ValueError):
                build_view(self.out, bad_rows)
        self.assertFalse(self.out.exists())


if __name__ == "__main__":
    unittest.main()
