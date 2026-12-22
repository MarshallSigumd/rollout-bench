import json
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

from rollout_bench.bench import finish, new_run, run_windows
from rollout_bench.check import check_run
from rollout_bench.client import Completion
from rollout_bench.runner import dispatch, percentile, prepare, summarize
from rollout_bench.workloads import Scenario


class Stub:
    max_context = 2048

    def __init__(self):
        self.calls = []
        self.active = self.peak = 0
        self.lock = threading.Lock()

    def encode(self, text):
        return list(text.encode())

    def complete(self, prompt, budget, seed, salt, fixed):
        with self.lock:
            self.calls.append((prompt.copy(), seed, salt))
            self.active += 1
            self.peak = max(self.peak, self.active)
        time.sleep(.008)
        with self.lock:
            self.active -= 1
        if seed == 99:
            raise RuntimeError("intentional failure")
        return Completion([500 + seed] * budget, 1.0, .2, 16, "length")


class RunnerTests(unittest.TestCase):
    def test_real_history_and_tool_release(self):
        spec = Scenario("tools", 3, 1, 2, 96, (4, 8), 2, 50)
        client = Stub()
        states = prepare(spec, client, 1)
        state = states[0]
        rows, output, duration = dispatch(spec, client, states, "one-window", True)
        self.assertEqual(client.peak, 2)
        self.assertEqual(len(output), 6)
        self.assertEqual(len(rows), 6)
        self.assertEqual(rows[2]["turn"], 1)
        self.assertEqual({c[2] for c in client.calls}, {"one-window"})
        self.assertIn(state.trajectory.prompt_ids + [501] * 4 + state.observations[0],
                      [c[0] for c in client.calls])
        self.assertGreaterEqual(duration, .05)
        traces, summary = summarize(spec, rows, duration)
        self.assertTrue(all(t["completed"] for t in traces))
        self.assertEqual(summary["output_tokens"], 36)
        self.assertEqual(summary["history_refill_tokens"], 3 * (96 - 16) + 16)

    def test_excludes_failed_and_skipped(self):
        client = Stub()
        spec = Scenario("err", 2, 1, 1, 96, (4,), 2)
        rows, _, seconds = dispatch(spec, client, prepare(spec, client, 99), "x", True)
        _, stats = summarize(spec, rows, seconds)
        self.assertEqual(stats["completed_trajectories"], 1)
        self.assertEqual(stats["failed_requests"], 1)
        self.assertEqual(stats["skipped_requests"], 1)
        self.assertEqual(stats["output_tokens"], 8)

    def test_context_limit_and_percentiles(self):
        with self.assertRaises(ValueError):
            prepare(Scenario("large", 1, 1, 1, 1024, (1025,)), Stub(), 0)
        self.assertIsNone(percentile([], .95))
        self.assertEqual(percentile([20], .95), 20)
        self.assertEqual(percentile([100, 0], .95), 95)


class Endpoint(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def reply(self, obj):
        data = obj if isinstance(obj, bytes) else json.dumps(obj).encode()
        self.send_response(200)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.path == "/v1/models":
            self.reply({"data": [{"id": "tiny", "max_model_len": 1024}]})
        elif self.path == "/version":
            self.reply({"version": "0.12.0"})
        elif self.path == "/metrics":
            self.reply(b'vllm:kv_cache_usage_perc{engine="0"} 0.25\n')
        else:
            self.send_error(404)

    def do_POST(self):
        req = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if self.path == "/tokenize":
            self.reply({"tokens": list(req["prompt"].encode())})
            return
        if self.path != "/v1/completions":
            self.send_error(404)
            return
        prompt = req["prompt"]
        n = req["max_tokens"]
        records = [{"choices": [{"token_ids": [3] * n, "prompt_token_ids": prompt,
                                 "finish_reason": "length"}]},
                   {"choices": [], "usage": {"prompt_tokens": len(prompt), "completion_tokens": n}}]
        self.reply(("".join("data: " + json.dumps(r) + "\n\n" for r in records)
                    + "data: [DONE]\n\n").encode())


class IntegrationTests(unittest.TestCase):
    def test_localhost_protocol_and_artifacts(self):
        with ThreadingHTTPServer(("127.0.0.1", 0), Endpoint) as server, TemporaryDirectory() as tmp:
            worker = threading.Thread(target=server.serve_forever, args=(.01,), daemon=True)
            worker.start()
            try:
                args = SimpleNamespace(suite="smoke", config=None, only=["tool_turns"], seed=42,
                                       repeat=1, warmup=1, interval=.1, timeout=5, out=Path(tmp),
                                       allow_eos=False)
                out, meta, scenarios = new_run(args, {"mode": "external"})
                rows = []
                for label in ["apc-off", "apc-on"]:
                    rows += run_windows(args, out, meta, scenarios, label,
                                        f"http://127.0.0.1:{server.server_port}", details=True)
                self.assertEqual(finish(out, meta, rows), 0)
                self.assertEqual(rows[0]["successful_requests"], 12)
                self.assertNotEqual(rows[0]["cache_salt"], rows[1]["cache_salt"])
                self.assertEqual(rows[0]["plan_sha256"], rows[1]["plan_sha256"])
                html = (out / "report.html").read_text(encoding="utf-8")
                self.assertIn("相同输入计划", html)
                self.assertIn("apc-on/01-tool_turns/requests.csv", html)
                self.assertTrue((out / "apc-on/01-tool_turns/samples.csv").exists())
                self.assertEqual(check_run(out), (2, 24, 384))
                file = out / "apc-on/01-tool_turns/tokens.jsonl"
                file.write_text("", encoding="utf-8")
                with self.assertRaisesRegex(ValueError, "missing requests"):
                    check_run(out)
            finally:
                server.shutdown()
                worker.join()
