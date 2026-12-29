"""In-memory checks for the offline dashboard and the live progress snapshot."""
from __future__ import annotations

import json
from html.parser import HTMLParser
from pathlib import Path
import unittest
from unittest.mock import patch

from rollout_bench import plots6, progress6, view6
from rollout_bench.archive6 import protection


class Markup(HTMLParser):
    def __init__(self, page):
        super().__init__()
        self.ids = []
        self.targets = []
        self.sources = []
        self.refresh = []
        self.script = []
        self.within = False
        self.feed(page)
        self.close()

    def handle_starttag(self, tag, attrs):
        a = dict(attrs)
        if "id" in a:
            self.ids.append(a["id"])
        if a.get("href", "").startswith("#"):
            self.targets.append(a["href"][1:])
        if "src" in a or tag == "link":
            self.sources.append(a.get("src", a.get("href")))
        if tag == "meta" and a.get("http-equiv") == "refresh":
            self.refresh.append(a["content"])
        self.within = tag == "script"

    def handle_endtag(self, tag):
        if tag == "script":
            self.within = False

    def handle_data(self, text):
        if self.within:
            self.script.append(text)


def tables():
    item = dict(job="core", scenario="multi_eos", strategy="tide", repeat=100,
                flag=1, role="test", fixed=False, output_tokens_s=230, output_tokens=920,
                steps=260, first_p95=3210, second_p95=970, history_miss=.06,
                ref_speed=None, scheduler_preemptions=0, rescheduled_tokens=0,
                prefill=960, kv_active_blocks_peak=99, phase="formal", text="private answer")
    rows = [item, dict(item, role="before"), dict(item, role="after"),
            dict(item, phase="pilot"), dict(item, phase="protection")]
    data = {k+".csv": [] for k in ("summary", "targets", "sensitivity", "guard", "launches")}
    data["windows.csv"] = rows
    return data


class TestOfflinePage(unittest.TestCase):
    def test_supplement_uses_only_paired_affinity_effects(self):
        from xml.etree import ElementTree
        effects, targets = [], []
        for field in ("first_p95", "second_p95", "history_miss", "output_tokens_s"):
            case = "long_tool" if field == "output_tokens_s" else "multi_eos"
            for arm in ("tide", "queue6", "keep_queue6", "root6", "keep_root6"):
                effects.append(dict(metric=field, scenario=case, strategy=arm, n="6",
                                    reference="affinity", low="0.4", high="1.31", paired_median="0.87"))
            targets.append(dict(effects[-1], threshold="0.95"))
        effects.append(dict(effects[-1], reference="root6", paired_median="8"))
        svg = plots6.supplement(effects, targets)
        ElementTree.fromstring(svg)
        self.assertEqual(svg.count(b"0.87  [0.40, 1.31]"), 20)
        with self.assertRaises(ValueError):
            plots6.supplement(effects[1:], targets)

    def test_guard_plot_uses_both_arms_and_matched_ratios(self):
        rows = []
        for i, ref in enumerate((100, 50, 300, 100)):
            for name in ("affinity", "cohort", "tide", "queue6", "nearest6"):
                for enabled in (False, True):
                    r = dict(scenario="multi_eos", repeat=i, flag=i == 0, plan_hash=str(i),
                             strategy=("keep_" if enabled else "") + name, guarded=enabled,
                             moved=int(enabled), fixed=False, first_queue_p95=1, second_p95=2,
                             history_miss=.2, history_refill_tokens=4, block_replaced_miss_tokens=0,
                             block_resident_miss_tokens=0, steps=5, prefill=7, length=1,
                             stop_at_cap=0, output_tokens=8, scheduler_preemptions=0,
                             rescheduled_tokens=0, first_p95=ref if name=="affinity" else
                             (50, 100, 300, 200)[i])
                    rows.append(r)
        data = list(protection(rows))
        primary = [x for x in data if x["reference"] == "affinity" and x["metric"]=="first_p95"]
        self.assertEqual(len(primary), 10)
        self.assertEqual(sum(x["within_policy"] for x in primary), 1)
        self.assertEqual(sum(x["guarded"] for x in primary), 5)
        ratio = next(x for x in primary if x["strategy"]=="queue6")
        self.assertEqual(ratio["paired_median"], 1.5)
        self.assertEqual(ratio["clean_median"], 2)
        self.assertIn(b"1.50</text>", plots6.history({"guard.csv":data}))
        with self.assertRaisesRegex(ValueError, "incomplete guard arms"):
            list(protection(rows[:-1]))

    def test_filter_payload_keep_flagged_and_missing_fields(self):
        data = tables()
        data["summary.csv"] = [dict(scenario="prefix</script>suffix")]
        page = view6.render(data)
        self.assertNotIn("private answer", page)
        self.assertNotIn("prefix</script>suffix", page)
        payload = "".join(Markup(page).script).partition("const data=")[2].lstrip()
        decoded, _ = json.JSONDecoder().raw_decode(payload)
        self.assertEqual(decoded["summary"], data["summary.csv"])
        self.assertEqual(len(decoded["windows"]), 1)
        self.assertEqual(decoded["windows"][0]["flag"], 1)
        self.assertIsNone(decoded["windows"][0]["ref_speed"])
        self.assertEqual(decoded["windows"][0]["scheduler_preemptions"], 0)

    def test_self_contained_unique_targets_and_finite_numbers(self):
        data = tables()
        page = Markup(view6.render(data))
        self.assertFalse(page.sources)
        self.assertFalse(page.refresh)
        self.assertTrue(page.targets)
        self.assertFalse(set(page.targets)-set(page.ids))
        self.assertEqual(len(page.ids), len(set(page.ids)))
        data["windows.csv"][0]["first_p95"] = float("nan")
        with self.assertRaises(ValueError):
            view6.render(data)


def example(fixed):
    case, ref = ("four", "baseline") if fixed else ("multi_eos", "affinity")
    group = [[r, case, arm, f"{r}-{arm}", "test"] for r in (1, 2, 3, 4)
             for arm in ("tide", ref)]
    plan = dict(cases={case: dict(fixed=fixed)}, design=dict(sequence=["a", "b"]),
                jobs={j: dict(series="core", groups=[group]) for j in ("a", "b")})
    with patch.object(progress6, "read", return_value=plan):
        status = progress6.Status(Path("in-memory"))
    for r, a, b in ((1, 70, 100), (2, 300, 200), (3, 1, 1), (4, 150, None)):
        for arm, value in (("tide", a), (ref, b)):
            if value is not None:
                status.metrics["core", case, r, arm] = (
                    None, dict(tps=value, miss=None, first=value, second=None,
                               pre=int(arm == ref), replay=4 if arm == ref else 0))
    return status


class TestProgressPage(unittest.TestCase):
    def test_exact_pairs_median_ratios_and_natural_speed(self):
        # The three complete ratios are 0.7, 1.5 and 1.0. Ratios of medians
        # or totals would disagree. Repeat 4 still lacks a matching control.
        row, = example(True).pairs()
        self.assertEqual(row[2:7], [3, "100.00%", "100.00%", "—", "—"])
        self.assertEqual(row[-2:], ["0 / 3", "0 / 12"])
        natural, = example(False).pairs()
        self.assertEqual(natural[2:5], [3, "—", "100.00%"])

    def test_history_weighted_by_tokens_and_timing_by_turn(self):
        calls = [dict(output_tokens=8, turn=t, ready_latency_ms=ms,
                      history_tokens=hist, history_refill_tokens=loss)
                 for t, ms, hist, loss in ((1, 10, 0, 0), (1, 30, 0, 0),
                                           (2, 11, 300, 60), (2, 11, 100, 0))]
        val = progress6.values(dict(requests=calls, duration=2, server=dict(preemptions=2),
                                    scheduler='{"replayed":3}\n{"replayed":8}'))
        self.assertEqual(val, dict(tps=16, first=29, second=11, miss=.15, pre=2, replay=11))

    def test_snapshot_stops_at_first_unclosed_launch(self):
        status = example(True)
        with patch.object(status, "scan", return_value=(1, False, False, "one")) as scan:
            self.assertEqual(status.snapshot(), (1, 0, 0, "a", "one"))
            scan.assert_called_once_with("a")
        status.complete["a"] = (8, True, True, "eight")
        with patch.object(status, "scan", return_value=(0, False, False, "")) as scan:
            self.assertEqual(status.snapshot(), (8, 1, 1, "b", "eight"))
            scan.assert_called_once_with("b")

    def test_snapshot_escaping_and_refresh(self):
        status = example(True)
        snap = (3, 0, 0, "a<b", "x&y")
        page = progress6.render(status, snap, "<test>", True)
        self.assertIn("a&lt;b", page)
        self.assertIn("x&amp;y", page)
        self.assertIn("&lt;test&gt;", page)
        self.assertEqual(Markup(page).refresh, ["20"])
        self.assertFalse(Markup(progress6.render(status, snap, "", False)).refresh)


if __name__ == "__main__":
    unittest.main()
