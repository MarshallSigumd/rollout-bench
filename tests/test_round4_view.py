"""Offline checks for paired comparisons, workload gates and dashboard controls."""

from __future__ import annotations

import json
import re
import shutil
import subprocess
import unittest

from rollout_bench.round4_view import render
from rollout_bench.study4 import ARMS


def fixture(design="main", scenario="four", fixed=True, job="comparison", **fields):
    rows = []
    for rep, (base, proposed) in enumerate(((100, 120), (200, 190)), 1):
        for arm in reversed(ARMS[design]):
            rate = proposed if arm == "adaptive" else base
            row = dict(
                job=job, design=design, scenario=scenario, description="问题交错", model="qwen",
                pool=148, apc="on", fixed=fixed, groups=2, samples_per_prompt=2,
                turns=1, concurrency=4, tool_wait_ms=0, requests=4, strategy=arm,
                repeat=rep, planned_requests=4, successful_requests=4, planned_trajectories=4,
                completed_trajectories=4, failed_requests=0, skipped_requests=0, audit_pass=True,
                output_tokens=256, input_tokens=4096, budget_tokens=256, capped=4, stopped=0,
                cache_salt="PRIVATE-SALT", plan_hash="PLAN", output_tokens_s=rate,
                makespan_s=256/rate, scheduled_steps=64, preemptions=0, rescheduled_tokens=0,
                decision_ms=.12, kv_active_blocks_peak=120, gpu_util_pct_mean=78.125,
                first_reuse_rate=.85, client_queue_ms_p95=200, ready_latency_ms_p95=800)
            row.update(fields)
            rows.append(row)
    return rows


def payload(page):
    return json.loads(re.search(r'<script id="archive" type="application/json">(.*?)</script>',
                                page, re.S)[1])


class Round4ViewTests(unittest.TestCase):
    def test_different_jobs_and_repeats_remain_separate(self):
        rows = fixture() + fixture(job="other") + fixture("ablation", job="components")
        page = render([{"design": "calibration"}, *reversed(rows)])
        self.assertNotIn("PRIVATE-SALT", page)
        self.assertNotIn("https://", page)
        self.assertNotIn("http://", page)
        self.assertEqual(render([{"design": "calibration"}, *reversed(rows)]), page)
        self.assertEqual(render(rows), page)
        cases = payload(page)["cases"]
        self.assertEqual(len(cases), 3)
        self.assertEqual({c["job"] for c in cases}, {"other", "comparison", "components"})
        for c in cases:
            self.assertTrue(c["compare"])
            self.assertEqual(c["arms"], ARMS[c["design"]])
            self.assertEqual([b["rep"] for b in c["batches"]], [1, 2])
            base = c["batches"][0]["data"]["span"]
            self.assertEqual(base["first_reuse_rate"], 85)
            self.assertEqual(base["gpu_util_pct_mean"], 78.125)
            self.assertEqual(base["output_per_step"] * base["steps_s"], 100)

    def test_no_gain_for_noncomparable_or_partial_work(self):
        for name, value in [
            ("plan_hash", "other"), ("output_tokens", 250), ("capped", 3),
            ("budget_tokens", 300), ("input_tokens", 800), ("successful_requests", 3),
            ("failed_requests", 1), ("skipped_requests", 1), ("completed_trajectories", 2),
            ("audit_pass", False), ("output_tokens_s", 180),
        ]:
            with self.subTest(name=name):
                rows = fixture()
                rows[0][name] = value
                case = payload(render(rows))["cases"][0]
                self.assertFalse(case["compare"])
                self.assertFalse(case["verified"])
        for rows in [fixture(fixed=False), fixture("pilot")]:
            case = payload(render(rows))["cases"][0]
            self.assertTrue(case["verified"])
            self.assertFalse(case["compare"])

    def test_unmatched_rows_fail_closed(self):
        rows = fixture()
        for sample in ([], rows[:-1], rows + rows[:1], [dict(rows[0], pool=180), *rows[1:]]):
            with self.assertRaises(ValueError):
                render(sample)

    def test_natural_outputs_and_native_demand(self):
        text = '</script><img src="x" onerror="alert(1)">'
        rows = fixture(fixed=False, description=text)
        rows[0].update(output_tokens=100, output_tokens_s=100, makespan_s=1.0,
                       input_tokens=4055, capped=3, stopped=1, route="clustered",
                       native_demand_peak=301, admission_reserved_peak=0)
        rows[1].update(native_demand_peak=0, admission_reserved_peak=144, route="reserve")
        page = render(rows)
        self.assertNotIn(text, page)
        case = payload(page)["cases"][0]
        self.assertEqual(case["description"], text)
        self.assertTrue(case["verified"])
        self.assertFalse(case["compare"])
        data = case["batches"][0]["data"]
        self.assertEqual(data["adaptive"]["native_demand_peak"], 301)
        self.assertNotIn("admission_reserved_peak", data["adaptive"])
        self.assertEqual(data["affinity"]["admission_reserved_peak"], 144)
        self.assertNotIn("native_demand_peak", data["affinity"])

    @unittest.skipUnless(shutil.which("node"), "Optional JavaScript runtime not installed")
    def test_dashboard_script_in_memory(self):
        # A minimal DOM permits exercising the embedded script without a browser,
        # network, JavaScript package dependencies or writing an HTML file.
        history = dict(turns=2, requests=8, planned_requests=8, successful_requests=8,
                       capped=5, stopped=3, history_tokens=100, history_refill_tokens=30,
                       block_history_hit_tokens=70, block_replaced_miss_tokens=10,
                       block_resident_miss_tokens=10, block_tail_miss_tokens=10,
                       block_apc_off_miss_tokens=0)
        rows = fixture() + fixture(scenario="natural", fixed=False, **history)
        rows += fixture("ablation", job="components") + fixture("pilot", job="dev")
        rows += fixture(scenario="regression")
        for row in rows:
            if row["scenario"] == "regression" and row["strategy"] == "adaptive":
                row.update(output_tokens_s=45, makespan_s=256/45)
        html = render(rows)
        prelude = r"""
const assert=require('node:assert/strict');
const elements={};
const document={getElementById(id){
 return elements[id]??={querySelector(){return null;},value:'',textContent:'',innerHTML:''};
}};
document.getElementById('archive').textContent=JSON.stringify(""" + json.dumps(payload(html)) + ");"
        script = re.search(r"<script>(.*?)</script>", html, re.S)[1]
        checks = r"""
assert.equal(design,'main');
assert.equal(selected.scenario,'four');
assert.ok($('kpis').innerHTML.includes('+7.50%')); // median(+20,-5), not 155/150-1
assert.ok($('pair').innerHTML.includes('-5.00%'));
$('rep').onchange({target:{value:'2'}});
assert.ok($('kpis').innerHTML.includes('-5.00%'));
$('filter').value='down';
$('filter').onchange({target:$('filter')});
assert.equal(selected.scenario,'regression');
$('filter').value='natural';
$('filter').onchange({target:$('filter')});
assert.equal(selected.scenario,'natural');
assert.equal($('history').hidden,false);
assert.ok($('mix').innerHTML.includes('70%'));
assert.ok(!$('pair').innerHTML.includes('逐组吞吐变化'));
assert.ok(!$('kpis').innerHTML.includes('%'));
openDesign('ablation');
assert.equal($('components').hidden,false);
assert.ok($('componentTable').innerHTML.includes('保护历史'));
$('metrics').onchange({target:{value:'scheduled_steps'}});
assert.equal($('plotTitle').textContent,'调度步数');
openDesign('pilot');
assert.ok(!$('pair').innerHTML.includes('逐组吞吐变化'));
"""
        proc = subprocess.run(["node", "-"], input=prelude+script+checks,
                              capture_output=True, encoding="utf-8", timeout=15)
        self.assertEqual(proc.returncode, 0, proc.stderr)


if __name__ == "__main__":
    unittest.main()
