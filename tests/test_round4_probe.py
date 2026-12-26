"""Exercise V1-shaped block allocation, release and reuse entirely on CPU."""

import importlib.util
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace as Obj
from unittest.mock import patch

from rollout_bench.round3_stats import read_records
from rollout_bench.round4_probe import analyze_blocks


def _fixtures():
    path = Path(__file__).with_name("test_round3_probe.py")
    spec = importlib.util.spec_from_file_location("fixtures", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


fixtures = _fixtures()


class MockScheduler(fixtures.BaseScheduler):
    def __init__(self):
        super().__init__()
        self.kv_cache_manager.allocate_slots = self.allocate_slots
        for block in self.kv_cache_manager.block_pool.blocks:
            block.block_id += 125000

    def allocate_slots(self, request, num_new_tokens, num_new_computed_tokens=0,
                       new_computed_blocks=None):
        pool = self.kv_cache_manager.block_pool
        if new_computed_blocks:
            pool.touch(new_computed_blocks.blocks)
            request.blocks.extend(new_computed_blocks.blocks[0])
        count = (request.num_computed_tokens + num_new_tokens + 15)//16
        fresh = pool.get_new_blocks(count - len(request.blocks))
        request.blocks.extend(fresh)
        for b in request.blocks[:(request.num_computed_tokens + num_new_tokens)//16]:
            b.cached = self.apc
        return Obj(blocks=(fresh,))


def _run(cached=0, *, apc=True, preempt=False):
    with patch.dict(sys.modules, {"vllm.v1.core.sched.scheduler": Obj(Scheduler=MockScheduler)}):
        sys.modules["rollout_bench.scheduler"] = fixtures.module("scheduler")
        probe = fixtures.module("round3_probe")
        sys.modules["rollout_bench.round3_probe"] = probe
        cls = fixtures.module("round4_probe").BlockScheduler

    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "steps.jsonl"
        env = {"ROLLOUT_STEP_LOG": str(path), "ROLLOUT_SCHED_LOG": str(Path(tmp) / "legacy")}
        with patch.dict(os.environ, env), patch.object(probe, "version", return_value="0.12.0"):
            engine = cls()
        engine.apc = apc
        calls = []
        manager = engine.kv_cache_manager

        def add(seed, tr, turn, prompt, hit=0, out=1):
            req = Obj(request_id=str(seed), cache_salt="redacted", blocks=[],
                      num_prompt_tokens=prompt, sampling_params=Obj(seed=seed),
                      num_cached_tokens=hit, num_computed_tokens=hit,
                      max_tokens=out, num_output_tokens=out, num_preemptions=0,
                      status=Obj(name="FINISHED_LENGTH_CAPPED"))
            engine.add_request(req)
            history = 37 if turn == 2 else 0
            calls.append(dict(seed=seed, trajectory=tr, turn=turn, group="A",
                              input_tokens=prompt, output_tokens=out, cached_tokens=hit,
                              history_tokens=history, history_refill_tokens=max(0, history-hit)))
            return req

        def step(req, count, hit=0):
            if hit:
                prefix = Obj(blocks=(manager.block_pool.blocks[:hit//16],))
                manager.allocate_slots(req, count, hit, prefix)
            else:
                manager.allocate_slots(req, count)
            engine._update_after_schedule(Obj(num_scheduled_tokens={req.request_id: count},
                                              total_num_scheduled_tokens=count))

        try:
            first = add(1, "A1", 1, 35 if preempt else 36, out=2 if preempt else 1)
            step(first, first.num_prompt_tokens)
            if preempt:
                engine._preempt_request(first, 1.0)
                first.blocks.clear()
                first.num_computed_tokens = 32
                step(first, 4, hit=32)
            engine._free_request(first)
            other = add(2, "A2", 1, 16)
            step(other, 16)
            engine._free_request(other)
            again = add(3, "A1", 2, 49, hit=cached)
            step(again, 49-cached, hit=cached)
            engine._free_request(again)
        finally:
            engine.shutdown()
        assert manager.allocate_slots == engine.allocate_slots
        assert manager.block_pool._maybe_evict_cached_block.__self__ is manager.block_pool
        return dict(steps=path.read_text(encoding="utf-8"), requests=calls,
                    server={"prefix_caching_enabled": apc})


class LineageTests(unittest.TestCase):
    def test_prior_overwrite_vs_self_overwrite_vs_boundary(self):
        raw = _run()
        self.assertNotIn("12500", raw["steps"])
        self.assertNotIn("redacted", raw["steps"])
        counts, rows = analyze_blocks(raw)
        self.assertEqual(counts["block_replaced_miss_tokens"], 16)
        self.assertEqual(counts["block_resident_miss_tokens"], 16)
        self.assertEqual(counts["block_tail_miss_tokens"], 5)
        self.assertEqual(counts["block_unique_loss_events"], 1)
        self.assertEqual(rows[0]["overwrite_trajectory"], "A2")
        self.assertEqual(rows[0]["overwrite_purpose"], "prefill")
        self.assertEqual(rows[0]["overwrite_step"], 2)
        self.assertEqual(rows[0]["revisit_step"], 3)
        self.assertIsNone(rows[1]["overwrite_step"])
        self.assertFalse(rows[-1]["source_full"])

    def test_original_and_equivalent_replacement_hits(self):
        raw = _run(32)
        records = read_records(raw["steps"].encode())
        counts, rows = analyze_blocks(raw, *records)
        self.assertEqual(counts["block_unique_loss_events"], 0)
        self.assertEqual(counts["block_history_hit_tokens"], 32)
        self.assertEqual(counts["block_sibling_touches"], 1)
        self.assertEqual(counts["block_idle_touches"], 2)
        self.assertEqual([r["outcome"] for r in rows], ["hit_other", "hit_same", "tail_miss"])
        self.assertNotEqual(rows[0]["version"], rows[0]["hit_version"])

    def test_apc_disabled(self):
        counts, rows = analyze_blocks(_run(apc=False))
        self.assertEqual(counts["block_apc_off_miss_tokens"], 32)
        self.assertEqual(counts["block_replaced_miss_tokens"], 0)
        self.assertEqual(counts["block_unique_loss_events"], 0)

    def test_replay_uses_preemption_release_order(self):
        counts, rows = analyze_blocks(_run(preempt=True))
        self.assertEqual(counts["block_idle_touches"], 2)
        self.assertEqual(rows[0]["release_step"], 2)
        self.assertEqual(rows[0]["overwrite_step"], 3)
        self.assertEqual(rows[0]["revisit_step"], 4)

    def test_block_corruption_rejected_even_if_legacy_totals_valid(self):
        raw = _run()
        records = [json.loads(line) for line in raw["steps"].splitlines()]
        for bad in ([], [[1, [], [0, 0, 1], []]], [[1, [], [0, 1, 2], [0]]],
                    [[2, [], [0, 1, 2], []]], [[1, [], [0, 1, 4], []]]):
            records[0]["blocks"] = bad
            raw["steps"] = "\n".join(map(json.dumps, records))
            read_records(raw["steps"].encode())
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                analyze_blocks(raw)
