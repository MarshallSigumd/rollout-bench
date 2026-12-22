"""Offline fixtures matching the vLLM V1 /metrics exposition format."""

import json
import os
import threading
import unittest
import urllib.error
from http.server import BaseHTTPRequestHandler, HTTPServer
from textwrap import dedent
from unittest.mock import patch

from rollout_bench.telemetry import Monitor, _parse, _read_gpu, _row, _summarize, cache_accounting


def _summary(*texts):
    snapshots = [_parse(text) for text in texts]
    rows = [dict(_row(s), gpu_memory_used_mib=None,
                 gpu_memory_total_mib=None, gpu_util_pct=None) for s in snapshots]
    return _summarize(rows, snapshots, set())


class TelemetryTests(unittest.TestCase):
    def test_waiting_request_lookup_retries(self):
        # Real two-turn sample: lookups precede admission and can be retried.
        row = dict(input_tokens=5001, client_cached_tokens=896, prefix_hits_tokens=2400,
                   prefix_queries_tokens=20660, prefix_caching_enabled=True)
        values = cache_accounting(row)
        self.assertEqual(values["extra_lookup_tokens"], 15659)
        self.assertAlmostEqual(values["request_reuse_rate"], 896 / 5001)
        for bad in ({"prefix_hits_tokens": 880}, {"prefix_queries_tokens": 5001},
                    {"prefix_hits_tokens": 20000}, {"client_cached_tokens": 5200}):
            with self.assertRaises(ValueError):
                cache_accounting({**row, **bad})
        off = dict(input_tokens=100, client_cached_tokens=0, prefix_hits_tokens=0,
                   prefix_queries_tokens=0, prefix_caching_enabled=False)
        self.assertIsNone(cache_accounting(off)["extra_lookup_tokens"])

    def test_multiengine_and_histogram_deltas(self):
        initial = dedent(r'''
        vllm:cache_config_info{engine="0",block_size="16",num_gpu_blocks="512",enable_prefix_caching="True",kv_cache_memory_bytes="None"} 1
        vllm:kv_cache_usage_perc{engine="0"} 0
        vllm:kv_cache_usage_perc{engine="1"} 0
        vllm:num_requests_running{engine="0"} 3
        vllm:num_requests_running{engine="1"} 1
        vllm:num_requests_waiting{engine="0"} 5
        vllm:prefix_cache_hits_total{engine="0",model_name="a,\"b}"} 80
        vllm:prefix_cache_queries_total{engine="0",model_name="a,\"b}"} 100
        vllm:prefix_cache_hits_total{engine="1"} 0
        vllm:prefix_cache_queries_total{engine="1"} 0
        vllm:num_preemptions_total{engine="0"} 33
        vllm:request_queue_time_seconds_sum{engine="0"} 1
        vllm:request_queue_time_seconds_count{engine="0"} 5
        ''')
        end = dedent(r'''
        # TYPE vllm:prefix_cache_queries_total counter
        vllm:kv_cache_usage_perc{engine="0"} 0.9
        vllm:kv_cache_usage_perc{engine="1"} 0.3
        vllm:prefix_cache_hits_total{model_name="a,\"b}",engine="0"} 96 1700000000
        vllm:prefix_cache_queries_total{model_name="a,\"b}",engine="0"} 120
        vllm:prefix_cache_hits_total{engine="1"} 32
        vllm:prefix_cache_queries_total{engine="1"} 8e1
        vllm:num_preemptions_total{engine="0"} 35
        vllm:request_queue_time_seconds_sum{engine="0"} 1.25
        vllm:request_queue_time_seconds_count{engine="0"} 7
        vllm:gpu_prefix_cache_hits_total 5000
        vllm:external_prefix_cache_hits_total 3000
        vllm:prefix_cache_hits_created 9000
        ''')
        summary = _summary(initial, end)
        self.assertEqual(summary["prefix_hits_tokens"], 48)
        self.assertEqual(summary["prefix_queries_tokens"], 100)
        self.assertEqual(summary["prefix_hit_rate"], .48)
        self.assertEqual(summary["preemptions"], 2)
        self.assertEqual(summary["kv_usage_peak"], .9)
        self.assertAlmostEqual(summary["kv_usage_mean"], .3)
        self.assertEqual(summary["queue_ms_mean"], 125)
        self.assertEqual(summary["running_peak"], 4)
        self.assertEqual(summary["waiting_peak"], 5)
        self.assertEqual(summary["kv_block_tokens"], 16)
        self.assertEqual(summary["kv_blocks_per_engine"], 512)
        self.assertTrue(summary["prefix_caching_enabled"])
        self.assertIsNone(summary["kv_budget_bytes"])
        self.assertIsNone(summary["prompt_tokens_recomputed"])

    def test_hidden_reset_and_label_change(self):
        def snapshot(a, b, engine):
            return (f'vllm:prefix_cache_hits_total{{engine="0"}} {a}\n'
                    f'vllm:prefix_cache_hits_total{{engine="1"}} {b}\n'
                    f'vllm:num_preemptions_total{{engine="{engine}"}} 0')
        # Aggregate never decreases and both final values exceed their baselines.
        result = _summary(snapshot(10, 0, 1), snapshot(2, 100, 1), snapshot(12, 100, 2))
        self.assertIsNone(result["prefix_hits_tokens"])
        self.assertIsNone(result["prefix_hit_rate"])
        self.assertIsNone(result["preemptions"])
        self.assertIn("prefix_cache_hits_total: counter reset", result["warnings"])
        self.assertIn("num_preemptions_total: label set changed", result["warnings"])

    def test_no_queries_or_missing_endpoints(self):
        no_queries = "vllm:prefix_cache_hits_total 0\nvllm:prefix_cache_queries_total 0"
        self.assertIsNone(_summary(no_queries, no_queries)["prefix_hit_rate"])
        sample = "vllm:prefix_cache_hits_total 20\nvllm:prefix_cache_queries_total 50"
        self.assertEqual(_summary(no_queries, "", sample)["prefix_hit_rate"], .4)
        for window in [("", no_queries, sample), (no_queries, sample, "")]:
            self.assertIsNone(_summary(*window)["prefix_hit_rate"])
        invalid = "vllm:num_requests_running NaN\nvllm:kv_cache_usage_perc +Inf"
        self.assertEqual(_parse(invalid), {})

    def test_optional_prompt_counters(self):
        def scrape(n):
            return (f'vllm:prompt_tokens_by_source_total{{source="local_compute"}} {n}\n'
                    f'vllm:prompt_tokens_by_source_total{{source="local_cache_hit"}} {20*n}\n'
                    f'vllm:prompt_tokens_recomputed_total {n}\n'
                    f'vllm:prompt_tokens_cached_total {19*n}\n')
        result = _summary(scrape(2), scrape(5))
        self.assertEqual(result["prompt_tokens_local_compute"], 3)
        self.assertEqual(result["prompt_tokens_cached"], 57)
        self.assertEqual(result["prompt_tokens_recomputed"], 3)

    @patch.dict(os.environ, http_proxy="http://127.0.0.1:1", no_proxy="")
    def test_http_window_and_periodic_sampling(self):
        requests = []
        sampled = threading.Event()

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_GET(self):
                requests.append((self.path, self.headers.get("Authorization")))
                count = len(requests)
                body = f"vllm:generation_tokens_total {100 + count}\n".encode()
                self.send_response(200)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                if count >= 2:
                    sampled.set()

        with HTTPServer(("127.0.0.1", 0), Handler) as server:
            worker = threading.Thread(target=server.serve_forever, args=(.01,), daemon=True)
            worker.start()
            try:
                url = f"http://127.0.0.1:{server.server_port}/metrics"
                monitor = Monitor(url, interval=.02, gpu=None, api_key="test-only")
                monitor.start()
                sampled.wait(2)
                rows, result = monitor.stop()
            finally:
                server.shutdown()
                worker.join()
        self.assertGreaterEqual(len(requests), 3)
        self.assertEqual(requests[0], ("/metrics", "Bearer test-only"))
        self.assertEqual(result["generation_tokens"], len(requests) - 1)
        self.assertEqual(rows[0]["elapsed_s"], 0.0)
        self.assertEqual(rows[-1]["generation_tokens_total"], 100 + len(requests))
        self.assertIsNone(result["gpu_util_pct_mean"])
        with self.assertRaises(RuntimeError):
            monitor.stop()

    @patch("rollout_bench.telemetry.subprocess.run", side_effect=FileNotFoundError)
    @patch("rollout_bench.telemetry.urllib.request.urlopen",
           side_effect=urllib.error.URLError("do not record credentials"))
    def test_unavailable_sources(self, _fetch, _smi):
        monitor = Monitor("http://test.invalid/metrics", api_key="test-only")
        monitor.start()
        rows, result = monitor.stop()
        self.assertTrue(result["warnings"])
        self.assertIsNone(result["gpu_memory_used_mib_peak"])
        self.assertIsNone(result["prefix_hit_rate"])
        encoded = json.dumps([rows, result], allow_nan=False)
        self.assertNotIn("credentials", encoded)
        self.assertNotIn("test-only", encoded)

    @patch("rollout_bench.telemetry.subprocess.run")
    def test_partial_gpu_output(self, run):
        run.return_value.stdout = "1000, 6144, [N/A]\n"
        self.assertEqual(_read_gpu("0"), {
            "gpu_memory_used_mib": 1000, "gpu_memory_total_mib": 6144, "gpu_util_pct": None,
        })
        with self.assertRaises(ValueError):
            Monitor(None, interval=0)


if __name__ == "__main__":
    unittest.main()
