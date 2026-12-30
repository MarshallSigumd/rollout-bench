"""CPU-only vLLM scheduler / R9 probe / token replay integration.

Run from the workspace with CUDA_VISIBLE_DEVICES='' PYTHONPATH=.:tests and
the pinned vLLM Python environment. Frozen R8 token IDs are supplied to the
scheduler instead of a model. Neither timing nor output metrics are evidence
from new inference. No network or model files are needed.
"""
from __future__ import annotations

from collections import Counter
import gzip
import hashlib
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace as Obj
from unittest.mock import patch

from rollout_bench.replay9 import audit_window
from rollout_bench.replay9_inputs import check

BASE = Path(__file__).resolve().parents[1] / "experiments" / "round8"
# Test each switch independently on an identical first-execution schedule.
INPUTS = [
    ("cal-00", "before-four-affinity", "A0", False),
    ("aa-01", "801-long_tool-blind_A", "A0", True),
    ("aa-01", "801-partial7-blind_A", "A0", True),
    ("p4-00", "850-p8_n1_0-affinity", "A0", False),
    *[("dev-00", "810-fixed0-affinity", arm, True) for arm in ("A0","A1","AS","AD")],
    *[("dev-00", "810-fixed0-hard", arm, True) for arm in ("H1","H0")],
]


def _engine():
    # Same single-group, synchronous geometry as the synthetic smoke test.
    import torch
    from vllm.v1.kv_cache_interface import (
        FullAttentionSpec, KVCacheConfig, KVCacheGroupSpec, KVCacheTensor,
    )
    from rollout_bench.protect9 import GuardedScheduler
    cfg = Obj(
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
    return GuardedScheduler(cfg, cache, Obj(should_advance=lambda _: False), 16,
                            mm_registry=Obj(supports_multimodal_inputs=lambda _: False),
                            log_stats=True)


def _feed(engine, hasher, raw, plan, salt, reader):
    from vllm.sampling_params import SamplingParams
    from vllm.v1.outputs import ModelRunnerOutput
    from vllm.v1.request import Request
    history = {q["id"]:q["prompt_ids"].copy() for q in plan}
    rows = {q["seed"]:q for q in raw["requests"]}
    outputs = {(q["trajectory"], q["turn"]):q for q in raw["tokens"]}
    requests, progress = {}, Counter()
    # Only the archived order and generated IDs are forced. Historical client
    # clocks and samples belong to another process and must never be replayed.
    raw["trace"] = dict(base=reader.read_by_seed(), decisions=[])
    for s in raw["steps"].splitlines():
        row = json.loads(s)
        if row["event"] != "step":
            continue
        for seed, _, _ in row["tasks"]:
            if seed in requests:
                continue
            r = rows[seed]
            tr, turn = r["trajectory"], r["turn"]
            prompt = history[tr].copy()
            if turn == 2:
                old = outputs[tr,1]
                prompt += old["output_ids"]
                obs = old["observation"]
                prompt += obs[int(obs[0] == prompt[-1]):]
            check(len(prompt) == r["input_tokens"], "prompt assembly")
            eos = outputs[tr,turn]["output_ids"][-1] if r["finish_reason"] == "stop" else None
            params = SamplingParams(seed=seed, max_tokens=r["budget"], ignore_eos=eos is None,
                                    stop_token_ids=[eos] if eos is not None else [])
            req = Request(str(seed), prompt, params, None, None, cache_salt=salt,
                          block_hasher=hasher)
            engine.add_request(req)
            requests[seed] = req
        batch = engine.schedule()
        scheduled = reader.read_by_seed()
        keys = list(batch.num_scheduled_tokens)
        check(keys == [str(t[0]) for t in row["tasks"]] and not batch.preempted_req_ids,
              "replay order or unexpected preemption")
        generated = []
        for key in keys:
            seed = int(key)
            req, r = requests[seed], rows[seed]
            if req.num_computed_tokens == req.num_tokens:
                out = outputs[r["trajectory"], r["turn"]]["output_ids"]
                generated.append([out[progress[seed]]])
                progress[seed] += 1
            else:
                generated.append([])
        result = ModelRunnerOutput(keys, {k:i for i,k in enumerate(keys)}, generated, None, {}, [])
        engine.update_from_output(batch, result)
        latest = reader.read_by_seed()
        check(scheduled and latest, "CPU live capture")
        raw["trace"]["decisions"].append(dict(sample=scheduled,barrier=latest))
    check(all(progress[k] == r["output_tokens"] for k,r in rows.items()) and
          not engine.requests and not engine.schedule().num_scheduled_tokens, "drain")


def main():
    check(os.environ.get("CUDA_VISIBLE_DEVICES") == "", "set CUDA_VISIBLE_DEVICES='' first")
    import torch
    from vllm.utils.hashing import get_hash_fn_by_name
    from vllm.v1.core.kv_cache_utils import get_request_block_hasher, init_none_hash
    from rollout_bench.protect9 import ARMS, assert_config9, publish9
    from rollout_bench.probe5 import LiveReader
    check(not torch.cuda.is_initialized(), "CUDA must remain unused")
    checksum = {p:h for h,p in (s.split("  ", 1) for s in
                (BASE/"sha256.txt").read_text(encoding="utf-8").splitlines())}

    def read(path):
        buf = (BASE/path).read_bytes()
        check(hashlib.sha256(buf).hexdigest() == checksum[path], "R8 source checksum")
        return json.loads(gzip.decompress(buf))

    plans = read("frozen/qwen.json.gz")
    hashing = get_hash_fn_by_name("sha256")
    init_none_hash(hashing)
    hasher = get_request_block_hasher(16, hashing)
    records, reference = [], {}
    with TemporaryDirectory() as folder:
        steps = Path(folder)/"steps.jsonl"
        probe = Path(folder)/"scheduler.jsonl"
        with patch.dict(os.environ, {"ROLLOUT_SCHED_LOG":str(probe),
                "ROLLOUT_STEP_LOG":str(steps), "ROLLOUT_LIVE_FILE":str(Path(folder)/"live.bin")}):
            engine = _engine()
            reader = LiveReader(Path(folder)/"live.bin")
            try:
                for i,(job, label, arm, shadow) in enumerate(INPUTS):
                    raw = read(f"{job}/attempt-000/raw/{label}.json.gz")
                    plan = plans[raw["case"]]
                    salt = f"cpu-replay-{i}"
                    publish9(probe, salt, arm)
                    pos = steps.stat().st_size
                    _feed(engine, hasher, raw, plan, salt, reader)
                    with steps.open("rb") as f:
                        f.seek(pos)
                        raw["steps"] = f.read().decode("utf-8")
                    raw["cache_salt"] = salt
                    observed = assert_config9(raw, arm)
                    done = {e["seed"]:e for e in map(json.loads,raw["steps"].splitlines())
                            if e["event"] == "done"}
                    old = "original" if raw["strategy"] == "hard" else "off"
                    for row in raw["requests"]:
                        new = done[row["seed"]]["cached"]
                        if old == ARMS[arm][1]:
                            check(row["cached_tokens"] == new, "legacy hit count mismatch")
                        row["cached_tokens"] = new
                        row["history_refill_tokens"] = max(0, row["history_tokens"]-new)
                    result = audit_window(raw, plan, ARMS[arm][1], shadow=shadow)
                    if shadow:
                        check(not result["shadow_errors"] and result["shadow_ok"],
                              "invalid counterfactual")
                        comparison = {k:x["refill"] for k,x in result["modes"].items()}
                        check(reference.setdefault(label, comparison) == comparison,
                              "replayed policies changed with choice of observation")
                    records.append(dict(source=label, arm=arm, shadow=shadow,
                        events=observed["events"], steps=observed["steps"],
                        versions=observed["versions"], waiting_takes=observed["waiting_takes"],
                        duplicates=result["observed"]["duplicate_publications"],
                        verified=True))
            finally:
                reader.close()
                engine.shutdown()
    check(not torch.cuda.is_initialized(), "unexpected CUDA initialization")
    print(json.dumps(dict(cpu_only=True, archived_samples=True, model_loaded=False,
                          cuda_initialized=False, records=records), sort_keys=True))


if __name__ == "__main__":
    main()
