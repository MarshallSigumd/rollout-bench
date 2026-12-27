"""CPU-only tests of the fifth-round live view and its retained block lineage."""

import importlib.util
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace as Obj
from unittest.mock import patch

from rollout_bench.probe5 import LiveReader, _Publisher
from rollout_bench.round3_stats import read_records
from rollout_bench.round4_probe import analyze_blocks


def _mock_engine(env):
    spec = importlib.util.spec_from_file_location(
        "fixtures4", Path(__file__).with_name("test_round4_probe.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    load = mod.fixtures.module
    with patch.dict(sys.modules, {"vllm.v1.core.sched.scheduler": Obj(Scheduler=mod.MockScheduler)}):
        sys.modules["rollout_bench.scheduler"] = load("scheduler")
        step = load("round3_probe")
        sys.modules["rollout_bench.round3_probe"] = step
        sys.modules["rollout_bench.round4_probe"] = load("round4_probe")
        with patch.dict(os.environ, env), patch.object(step, "version", return_value="0.12.0"):
            scheduler = load("probe5").LiveScheduler()
    scheduler.apc = True
    return scheduler


class LiveTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.live = Path(tmp.name) / "live"
        self.steps = self.live.with_name("step")
        self.end = self.live.with_name("end")
        self.reader = LiveReader(self.live)
        self.addCleanup(self.reader.close)

    def engine(self):
        e = _mock_engine(dict(ROLLOUT_LIVE_FILE=str(self.live),
                              ROLLOUT_STEP_LOG=str(self.steps),
                              ROLLOUT_SCHED_LOG=str(self.end)))
        self.addCleanup(e.shutdown)
        return e

    @staticmethod
    def request(e, seed, prompt, out, cached=0):
        req = Obj(request_id="cmpl-" + str(seed), cache_salt="private", blocks=[],
                  num_prompt_tokens=prompt, sampling_params=Obj(seed=seed),
                  num_cached_tokens=cached, num_computed_tokens=cached,
                  max_tokens=out, num_output_tokens=0, num_preemptions=0,
                  status=Obj(name="FINISHED_LENGTH_CAPPED"))
        e.add_request(req)
        return req

    @staticmethod
    def step(e, *tasks):
        counts = {}
        for req, tokens, cached in tasks:
            prefix = (Obj(blocks=(e._pool.blocks[:cached//16],)) if cached else None)
            e.kv_cache_manager.allocate_slots(req, tokens, cached, prefix)
            counts[req.request_id] = tokens
        e._update_after_schedule(Obj(num_scheduled_tokens=counts,
                                     total_num_scheduled_tokens=sum(counts.values())))

    def test_startup_shutdown_and_incoherent_samples(self):
        self.assertIsNone(self.reader.read())
        self.live.touch()
        self.assertIsNone(self.reader.read())
        p = _Publisher(self.live)
        try:
            self.assertIsNone(self.reader.read())
            p.publish(0, "idle", 0, 0, {})
            self.assertEqual(self.reader.read_by_seed()["progress"], {})
            p._mem[27] ^= 1
            self.assertIsNone(self.reader.read())
            req = Obj(sampling_params=Obj(seed=7), num_output_tokens=11)
            p.publish(1, "scheduled", 2, 0, {"a": req, "b": req})
            self.assertEqual(self.reader.read()["progress"], {"a": 11, "b": 11})
            self.assertIsNone(self.reader.read_by_seed())
            p.publish(2, "scheduled", 2, 0, {"a"*70000: req})
            self.assertIsNone(self.reader.read())
            p.publish(3, "scheduled", 2, 0, {"a": req})
            self.assertEqual(self.reader.read_by_seed()["progress"], {7: 11})
            self.assertEqual(self.live.stat().st_size, 65536)
        finally:
            p.close()
        self.assertIsNone(self.reader.read())

    def test_shared_occupancy_and_immediate_partial_release(self):
        e = self.engine()
        self.assertEqual(self.reader.read()["phase"], "idle")
        a = self.request(e, 11, 22, 2)
        self.step(e, (a, 22, 0))
        first = self.reader.read()
        self.assertEqual(first["seeds"], {"cmpl-11": 11})
        self.assertEqual(first["used"], 2)
        self.assertEqual(first["progress"], {"cmpl-11": 0})
        a.num_output_tokens = 1
        b = self.request(e, 12, 22, 1, 16)
        self.step(e, (a, 1, 0), (b, 6, 16))
        live = self.reader.read_by_seed()
        self.assertEqual(live["used"], 3)  # four logical, three physical
        self.assertEqual(live["progress"], {11: 1, 12: 0})
        self.assertEqual(live["phase"], "scheduled")
        self.assertEqual(live["step"], 2)
        self.assertGreaterEqual(live["age_ms"], 0)
        a.num_output_tokens, b.num_output_tokens = 2, 1
        e._free_request(a)
        part = self.reader.read_by_seed()
        self.assertEqual(part["used"], 2)
        self.assertEqual(part["progress"], {12: 1})
        self.assertEqual(part["phase"], "released")
        e._free_request(b)
        self.assertEqual(self.reader.read()["used"], 0)
        self.assertEqual(self.reader.read()["progress"], {})
        steps, done = read_records(self.steps.read_bytes())
        counts, _ = analyze_blocks(dict(
            requests=[dict(seed=s, trajectory=str(s), group="x", turn=1,
                           input_tokens=22, cached_tokens=c) for s,c in [(11, 0), (12, 16)]],
            server=dict(prefix_caching_enabled=True)), steps, done)
        self.assertEqual(counts["block_live_touches"], 1)
        self.assertEqual([row["released"] for row in done], [1, 2])

    def test_preemption_counts_preserve_generated_tokens_and_logs(self):
        e = self.engine()
        req = self.request(e, 9, 24, 3)
        self.step(e, (req, 24, 0))
        req.num_output_tokens = 1
        self.step(e, (req, 1, 0))
        req.num_output_tokens = 2
        e._preempt_request(req, 1.0)
        req.blocks.clear()
        self.step(e, (req, 26, 0))
        live = self.reader.read_by_seed()
        self.assertEqual(live["progress"], {9: 2})
        self.assertEqual(live["preemptions"], 1)
        req.num_output_tokens = 3
        e._free_request(req)
        final = self.reader.read_by_seed()
        self.assertEqual((final["progress"], final["used"], final["preemptions"]), ({}, 0, 1))
        steps, done = read_records(self.steps.read_bytes())
        self.assertEqual(done[0]["replay"], 25)
        self.assertEqual(json.loads(self.end.read_text())["replayed"], 25)
        self.assertEqual(sum(s["preemptions"] for s in steps), 1)
