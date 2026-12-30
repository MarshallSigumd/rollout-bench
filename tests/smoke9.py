"""CPU integration check using vLLM 0.12.0 classes and synthetic token IDs.

Run in the frozen environment from the project root with PYTHONPATH=.
and CUDA_VISIBLE_DEVICES='' python -B tests/smoke9.py. No model is opened.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace as Obj
from unittest.mock import patch


def main():
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise RuntimeError("This integration test requires CUDA_VISIBLE_DEVICES=''")
    import torch
    from vllm.sampling_params import SamplingParams
    from vllm.utils.hashing import get_hash_fn_by_name
    from vllm.v1.core.kv_cache_utils import get_request_block_hasher, init_none_hash
    from vllm.v1.kv_cache_interface import (
        FullAttentionSpec, KVCacheConfig, KVCacheGroupSpec, KVCacheTensor,
    )
    from vllm.v1.outputs import ModelRunnerOutput
    from vllm.v1.request import Request
    from rollout_bench.protect9 import ARMS, GuardedScheduler, assert_config9, publish9

    assert not torch.cuda.is_initialized()
    config = Obj(
        scheduler_config=Obj(async_scheduling=False, policy="fcfs", max_num_seqs=16,
                             max_num_batched_tokens=2048, enable_chunked_prefill=True,
                             long_prefill_token_threshold=0, is_encoder_decoder=False),
        model_config=Obj(max_model_len=2048, is_encoder_decoder=False),
        cache_config=Obj(num_gpu_blocks=149, enable_prefix_caching=True),
        parallel_config=Obj(data_parallel_rank=0, data_parallel_size=1, world_size=1,
                            decode_context_parallel_size=1, prefill_context_parallel_size=1,
                            pipeline_parallel_size=1),
        observability_config=Obj(kv_cache_metrics=False), speculative_config=None,
        lora_config=None, kv_events_config=None, kv_transfer_config=None, ec_transfer_config=None)
    spec = FullAttentionSpec(block_size=16, num_kv_heads=2, head_size=64, dtype=torch.float16)
    layers = [f"layer-{i}" for i in range(24)]
    cache = KVCacheConfig(149, [KVCacheTensor(149 * spec.page_size_bytes, [k]) for k in layers],
                          [KVCacheGroupSpec(layers, spec)])
    hashing = get_hash_fn_by_name("sha256")
    init_none_hash(hashing)
    hasher = get_request_block_hasher(16, hashing)
    records = []
    with TemporaryDirectory() as tmp, patch.dict(os.environ, {
            "ROLLOUT_SCHED_LOG": str(Path(tmp) / "scheduler.jsonl"),
            "ROLLOUT_STEP_LOG": str(Path(tmp) / "steps.jsonl"),
            "ROLLOUT_LIVE_FILE": str(Path(tmp) / "live.bin")}):
        engine = GuardedScheduler(config, cache, Obj(should_advance=lambda _: False), 16,
                                  mm_registry=Obj(supports_multimodal_inputs=lambda _: False),
                                  log_stats=True)
        steps = Path(tmp) / "steps.jsonl"
        probe = Path(tmp) / "scheduler.jsonl"

        def batch(requests):
            staged = []
            for seed, tokens, budget in requests:
                options = SamplingParams(seed=seed, max_tokens=budget, ignore_eos=True)
                request = Request(str(seed), tokens, options, None, None, cache_salt=salt,
                                  block_hasher=hasher)
                engine.add_request(request)
                staged.append(request)
            while engine.requests:
                output = engine.schedule()
                keys = list(output.num_scheduled_tokens)
                assert keys and not output.preempted_req_ids
                generated = [[100 + int(k)] if engine.requests[k].num_computed_tokens ==
                              engine.requests[k].num_tokens else [] for k in keys]
                # Text generation has no pooler output, including when a
                # chunked prefill has no sampled token in this step.
                response = ModelRunnerOutput(keys, {k: i for i, k in enumerate(keys)},
                                             generated, None, {}, [])
                engine.update_from_output(output, response)
            assert not engine.schedule().num_scheduled_tokens
            return [list(r.all_token_ids) for r in staged]

        try:
            for index, arm in enumerate(["A0", *ARMS, "A0"]):
                salt = f"smoke-{index}"
                pos = steps.stat().st_size
                publish9(probe, salt, arm)
                if index == 0:
                    batch([(0, [5] * 11, 24)])
                elif index == 7:
                    batch([(k, [k] * 752, 16) for k in range(1, 4)])
                else:
                    first = [1] * 512
                    histories = batch([(1, first, 64), (2, first.copy(), 64),
                                       (3, first[:480] + [4] * 32, 64)])
                    # The two identical prompts force duplicate depth-31
                    # copies. Inspect both via the subsequent longer prefixes.
                    batch([(11, histories[0] + [90] * 41, 17),
                           (12, histories[1] + [91] * 41, 17),
                           (13, histories[2] + [92] * 41, 17)])
                    batch([(k, [k] * 512, 32) for k in (4, 5, 6, 7)])
                raw = dict(steps=steps.read_bytes()[pos:].decode(), cache_salt=salt)
                report = assert_config9(raw, arm)
                events = [e for line in raw["steps"].splitlines()
                          for e in json.loads(line)["probe9"]["events"]]
                if index:
                    assert events[0]["hashed"]
                if 0 < index < 7:
                    assert any(len(g) == 2 for e in events if e["event"] == "lookup"
                               for g in e["copies"])
                    assert any(max(e["versions"]) > 1 for e in events if e["event"] == "take")
                    assert report["waiting_takes"] and bool(report["moved"]) == (
                        ARMS[arm][1] != "off")
                records.append([arm, report["requests"], report["steps"], report["versions"],
                                report["waiting_takes"], report["moved"]])
        finally:
            engine.shutdown()
    assert not torch.cuda.is_initialized()
    print(json.dumps(dict(cpu=True, cuda_initialized=False, synthetic=True,
                          columns=["arm", "requests", "steps", "versions", "waiting_takes",
                                   "moved"], records=records)))


if __name__ == "__main__":
    main()
