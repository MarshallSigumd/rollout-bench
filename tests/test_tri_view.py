import tempfile
import unittest
from pathlib import Path

from rollout_bench.tri_view import build_view


def _trial(model="test", scenario="mixed_c8"):
    row = dict(model=model, scenario=scenario, apc="on", kv_mib=27.9, requests=8,
               span_vs_baseline_pct=-10, span_vs_kv_pct=12.5)
    for arm, speed, count in (("baseline", 100, 1), ("kv", 80, 0), ("span", 90, 0)):
        row[arm + "_output_tokens_s"] = speed
        row[arm + "_preemptions"] = count
        row[arm + "_rescheduled_tokens"] = 272 * count
    return (dict(row, run="run A", repeat=1, order="kv/span/baseline"),
            dict(row, n=1, span_vs_baseline_wins=0, span_vs_kv_wins=1,
                 warned_triples=0, balanced=False))


class TripleViewTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def test_matched_changes_and_local_links(self):
        run = self.root / "run A"
        run.mkdir()
        (run / "report.html").touch()
        triple, group = _trial()
        build_view(self.root, [run], [triple], [group])
        html = (self.root / "index.html").read_text(encoding="utf-8")
        for content in ("24 个请求", "吞吐更高 1 / 1 组", "吞吐更高 0 / 1 组",
                        "重调 272 → 0 → 0 token", "当前准入 → 改进调度 → 原始基线",
                        'href="run%20A/report.html"', 'href="triples.csv"', "—",
                        'class="loss">-10.0%', 'class="gain">+12.5%', "位置未完全均衡"):
            self.assertIn(content, html)
        self.assertNotIn("https://", html)
        self.assertNotIn(str(self.root), html)
        rebuilt = self.root / "recomputed"
        rebuilt.mkdir()
        build_view(rebuilt, [run], [triple], [group])
        self.assertIn('href="../run%20A/report.html"', (rebuilt / "index.html").read_text(encoding="utf-8"))

    def test_controls_missing_data_and_negative_changes(self):
        triples, groups = zip(_trial("A", "mixed_tail_c8"), _trial("B", "mixed_front_c8"),
                              _trial("<em>", "mixed_c8"), _trial("B", "mixed_c8"))
        groups[2].update(baseline_longest_queue_ms=105.05, kv_short_ready_ms=1.25,
                         warned_triples=1, span_vs_baseline_pct=0.0)
        build_view(self.root, [], triples, groups)
        html = (self.root / "index.html").read_text(encoding="utf-8")
        self.assertIn("1 组有采集警告", html)
        self.assertIn("105.05", html)
        self.assertIn("1.25", html)
        self.assertIn('value="0">长短混合 · 最长排第六', html)
        self.assertIn("最长排末尾", html)
        self.assertIn("最长排第一", html)
        self.assertEqual(html.count('data-scenario="'), 3)
        self.assertEqual(html.count('data-metric="short_ready_ms"'), 5)
        self.assertNotIn("<em>", html)
        self.assertIn("&lt;em&gt;", html)


if __name__ == "__main__":
    unittest.main()
