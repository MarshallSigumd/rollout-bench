"""Exercise both logging layers without starting a vLLM service or using CUDA."""

import importlib.util
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace as Obj
from unittest.mock import patch

from rollout_bench.round3_stats import BlockTrace, Positions, read_records, read_steps
from rollout_bench.scheduler_stats import read_stats


class Pool:
    num_gpu_blocks = 5  # four usable and one null block

    def __init__(self):
        self.blocks = [Obj(block_id=i, ref_cnt=0, cached=False) for i in range(1, 5)]

    def get_num_free_blocks(self):
        return sum(b.ref_cnt == 0 for b in self.blocks)

    def _maybe_evict_cached_block(self, block):
        cached, block.cached = block.cached, False
        return cached

    def get_new_blocks(self, num_blocks):
        chosen = [b for b in self.blocks if not b.ref_cnt][:num_blocks]
        for block in chosen:
            self._maybe_evict_cached_block(block)
            block.ref_cnt += 1
        return chosen

    def touch(self, blocks):
        for b in blocks[0]:
            b.ref_cnt += 1


class BaseScheduler:
    def __init__(self):
        self.kv_cache_manager = Obj(block_pool=Pool())
        self.block_size = 16
        self.scheduler_config = Obj(async_scheduling=False)
        self.vllm_config = Obj(speculative_config=None)
        self.connector = None
        self.parallel_config = Obj(world_size=1, data_parallel_size=1)
        self.kv_cache_config = Obj(kv_cache_tensors=[Obj(size=5120)], kv_cache_groups=[1])
        self.requests = {}

    def add_request(self, request):
        self.requests[request.request_id] = request

    def get_request_counts(self):
        return len(self.requests), 0

    def _update_after_schedule(self, output):
        for key, count in output.num_scheduled_tokens.items():
            self.requests[key].num_computed_tokens += count

    def _preempt_request(self, request, timestamp):
        request.num_preemptions += 1
        request.num_computed_tokens = 0
        for b in request.blocks:
            b.ref_cnt -= 1

    def _free_request(self, request):
        for b in request.blocks:
            b.ref_cnt -= 1
        del self.requests[request.request_id]

    def reset_prefix_cache(self, reset_running_requests=False):
        return not self.requests

    def shutdown(self):
        pass


def module(name):
    path = Path(__file__).resolve().parents[1] / "rollout_bench" / (name + ".py")
    spec = importlib.util.spec_from_file_location("rollout_bench." + name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _trace(directory):
    path, old = directory / "steps.jsonl", directory / "legacy.jsonl"
    # Load the real MeasuredScheduler on top of a stand-in for V1, in isolation.
    with patch.dict(sys.modules, {"vllm.v1.core.sched.scheduler": Obj(Scheduler=BaseScheduler)}):
        sys.modules["rollout_bench.scheduler"] = module("scheduler")
        probe = module("round3_probe")
    env = dict(ROLLOUT_STEP_LOG=str(path), ROLLOUT_SCHED_LOG=str(old))
    with patch.dict(os.environ, env), patch.object(probe, "version", return_value="0.12.0"):
        engine = probe.StepScheduler()

    def step(**tokens):
        engine._update_after_schedule(Obj(total_num_scheduled_tokens=sum(tokens.values()),
                                          num_scheduled_tokens=tokens))

    def request(key, seed, count, cached):
        r = Obj(request_id=key, num_prompt_tokens=35, sampling_params=Obj(seed=seed),
                cache_salt="test", num_cached_tokens=cached, num_computed_tokens=cached,
                max_tokens=count, num_output_tokens=count, num_preemptions=0,
                status=Obj(name="FINISHED_LENGTH_CAPPED"))
        engine.add_request(r)
        return r

    try:
        pool = engine._pool
        engine.reset_prefix_cache()
        a = request("a", 1, 3, 0)
        a.blocks = pool.get_new_blocks(3)
        a.blocks[0].cached = a.blocks[1].cached = True
        step(a=35)
        b = request("b", 2, 2, 32)
        pool.touch((a.blocks[:2],))
        b.blocks = a.blocks[:2] + pool.get_new_blocks(1)
        step(a=1, b=3)
        engine._preempt_request(a, 1.0)
        step(b=1)
        engine._free_request(b)
        # Resume A from position 16 instead of 36. Only the final position
        # advances its decode, 19 prompt and 1 decode position are replayed.
        a.num_computed_tokens = 16
        pool.touch((a.blocks[:1],))
        a.blocks = a.blocks[:1] + pool.get_new_blocks(2)
        step(a=21)
        engine._free_request(a)
        step()  # post-drain bookkeeping
        return path.read_bytes(), read_stats(old, 0, 2)
    finally:
        engine.shutdown()


class ProbeTests(unittest.TestCase):
    def test_old_log_matches_detailed_timeline(self):
        with tempfile.TemporaryDirectory() as d:
            data, legacy = _trace(Path(d))
            steps, done = read_records(data)
        self.assertFalse(legacy["scheduler_warnings"])
        self.assertEqual(len(steps), 4)
        self.assertEqual([s["active"] for s in steps], [3, 4, 3, 3])
        self.assertEqual([s["evicted_same"] for s in steps], [0, 0, 0, 1])
        self.assertEqual([s["hits_live"] for s in steps], [0, 2, 0, 0])
        self.assertEqual([s["hits_idle"] for s in steps], [0, 0, 0, 1])
        self.assertEqual(sum(s["scheduled"] for s in steps), legacy["scheduled_tokens"])
        self.assertEqual(sum(s["replay"] for s in steps), legacy["rescheduled_tokens"])
        self.assertEqual(sum(s["preemptions"] for s in steps), legacy["scheduler_preemptions"])
        self.assertEqual(max(s["active"] for s in steps), legacy["kv_active_blocks_peak"])
        self.assertEqual(done[0]["cached"], 32)
        self.assertEqual(done[1]["resume_cached"], 16)
        self.assertEqual(done[1]["replay"], 20)
        self.assertEqual(done[1]["replay_prefill"], 19)

    def test_partial_prefill_resume_beyond_previous_frontier(self):
        pos = Positions(1, 81)
        pos.schedule(0, 47)
        pos.preempt(47)
        self.assertEqual(pos.schedule(64, 17), (17, 0, 0))
        self.assertEqual(pos.resume_gain, 17)
        self.assertEqual(pos.resume_cached, 64)
        pos.preempt(81)
        self.assertEqual(pos.schedule(16, 32), (32, 32, 32))
        pos.preempt(48)
        self.assertEqual(pos.schedule(32, 52), (49, 49, 49))
        self.assertEqual(pos.replay, 81)

    def test_overwrite_after_salt_rotation_or_mixed_salts(self):
        pool = Pool()
        tracker = BlockTrace(pool)
        tracker.observe_salt("a", False)
        block = pool.get_new_blocks(1)[0]
        block.cached, block.ref_cnt = True, 0
        tracker.take()
        tracker.observe_salt("b", False)
        self.assertIs(pool.get_new_blocks(1)[0], block)
        stats = tracker.take()
        self.assertEqual(stats["evicted"], 1)
        self.assertEqual(stats["evicted_same"], 0)
        tracker.observe_salt("c", True)
        self.assertIsNone(tracker.take()["evicted_same"])
        tracker.detach()
        self.assertEqual(pool.touch.__self__, pool)

    def test_byte_offsets_and_corruptions(self):
        with tempfile.TemporaryDirectory() as d:
            data, _ = _trace(Path(d))
            path = Path(d) / "test.jsonl"
            path.write_bytes(b"skip\n" + data + b"tail")
            self.assertEqual(read_steps(path, 5, 5 + len(data)), read_records(data))
            for start, end in ((-1, 2), (1, 0), (5, len(data)+10)):
                with self.assertRaises(ValueError):
                    read_steps(path, start, end)
        for index, field, new in ((0, "success", False), (1, "active", 4), (1, "allocated", 2),
                                  (1, "scheduled", 33), (2, "hits_live", 1), (2, "step", 4),
                                  (3, "preempted", [[1, 12, 0]]), (-2, "evicted_same", 3),
                                  (-2, "ns", 0), (-1, "seed", 2), (-1, "output", 1),
                                  (-1, "replay_prefill", 8), (-1, "released", 1)):
            rows = [json.loads(line) for line in data.splitlines()]
            rows[index][field] = new
            modified = b"\n".join(json.dumps(r).encode() for r in rows)
            with self.subTest(field=field), self.assertRaises(ValueError):
                read_records(modified)
        for bad in (b"", b"{}", data[:-5], b"\n".join(data.splitlines()[:-1])):
            with self.assertRaises(ValueError):
                read_records(bad)
