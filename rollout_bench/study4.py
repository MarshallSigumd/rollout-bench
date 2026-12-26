"""Reproducible five-arm captures, component ablations and observer calibration."""
from __future__ import annotations

import argparse
import json
import secrets
import subprocess
import sys
import time
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path

from .bench import json_file
from .client import Client
from .local import HOME, MODELS, block_bytes, device_info, server
from .round3_stats import read_records
from .runner import dispatch
from .study3 import (ROOT, POLICIES, _tail, digest, freeze, pressure, responder,
                     save, scenario, states_for)
from .telemetry import Monitor

MAIN = [*POLICIES, "adaptive"]
ABLATE = ["span", "affinity", "gate", "fair", "adaptive", "static"]
ARMS = {"main": MAIN, "ablation": ABLATE, "calibration": ["baseline"],
        "pilot": ["span", "affinity", "adaptive"],
        "refinement": ["affinity", "adaptive", "balanced"],
        "release": ["span", "adaptive", "wave"]}


def windows4(meta):
    arms = ARMS[meta["design"]]
    n = len(arms)
    for slot in range(1, meta["repeats"]+1):
        repeat = slot + {"refinement":10, "release":16}.get(meta["design"],0)
        for i, case in enumerate(meta["cases"]):
            # Rotated Latin square followed by its reversal.
            offset = (slot - 1 + i) % n
            ordered = arms[offset:] + arms[:offset]
            if ((slot-1) // n) % 2:
                ordered = ordered[::-1]
            for strategy in ordered:
                yield case, repeat, strategy, f"{repeat:02d}-{case['name']}-{strategy}"


def device(gpu):
    fields = ["temperature.gpu", "clocks.sm", "power.draw", "utilization.gpu"]
    result = subprocess.run(["nvidia-smi", "--id="+gpu, "--query-gpu="+",".join(fields),
                             "--format=csv,noheader,nounits"], timeout=8, text=True,
                            capture_output=True)
    def number(val):
        try:
            return float(val.strip())
        except ValueError:
            return None
    return dict(zip(fields, map(number, result.stdout.split(","))))


def policy4(strategy, pool, apc, spec, *, overlap=True):
    if strategy in POLICIES:
        cls = POLICIES[strategy]
        return cls(pool, 16, apc == "on") if cls else None
    if strategy == "balanced":
        from .balanced import Balanced
        return Balanced(pool, 16, apc == "on", spec.concurrency)
    if strategy == "wave":
        from .wave import Wave
        return Wave(pool, 16, apc == "on", spec.concurrency)
    from .adaptive import Adaptive
    return Adaptive(pool, 16, apc == "on", spec.concurrency, strategy, overlap=overlap)


def capture(meta, out, client, probe, plans, args):
    steps = probe.with_name("steps.jsonl") if args.step_probe else None
    tokenizer = None
    if any(c["kind"] == "feedback" for c in meta["cases"]):
        from tokenizers import Tokenizer
        tokenizer = Tokenizer.from_file(str(args.model_dir/"tokenizer.json"))
    for i in range(meta["warmups"]):
        client.complete(client.encode("Solve 7*8 and explain the answer.\nAnswer:"),
                        24, i, secrets.token_hex(24))
    for case, repeat, arm, name in windows4(meta):
        spec = scenario(case)
        plan = plans[spec.name]
        react = responder(plan, tokenizer) if case["kind"] == "feedback" else None
        states = states_for(plan, repeat)
        salt = secrets.token_hex(24)
        monitor = Monitor(client.url + "/metrics", args.interval, args.gpu)
        trace = {}
        left = probe.stat().st_size if probe else 0
        right = steps.stat().st_size if steps else 0
        policy = policy4(arm, args.pool, args.apc, spec, overlap=meta["design"] != "pilot")
        board = device(args.gpu)
        first = pressure()
        monitor.start()
        try:
            geometry = monitor.cache_config()
            if (geometry["kv_blocks_per_engine"] != args.pool + 1 or
                    geometry["kv_block_tokens"] != 16 or
                    geometry["prefix_caching_enabled"] != (args.apc == "on")):
                raise RuntimeError(f"Wrong geometry {geometry}")
            cpu = time.process_time_ns()
            calls, outputs, duration = dispatch(spec, client, states, salt, case["fixed"],
                                                policy, trace=trace,
                                                chat_observations=spec.turns == 2, react=react)
            cpu = time.process_time_ns() - cpu
        finally:
            samples, server_stats = monitor.stop()
        last = pressure()
        raw = dict(window=name, plan_hash=digest(plan), repeat=repeat, strategy=arm,
                   overlap=meta["design"] != "pilot",
                   device_before=board, client_cpu_ns=cpu,
                   pressure={k: last[k]-v for k, v in first.items()},
                   cache_salt=salt, trace=trace, requests=calls, tokens=outputs,
                   duration=duration, samples=samples, server=server_stats,
                   policy=policy.stats() if policy else {},
                   scheduler=_tail(probe, left).decode() if probe else "",
                   steps=_tail(steps, right).decode() if steps else "")
        save(out/"raw"/(name+".json.gz"), raw)
        if len(calls) != len(plan)*spec.turns or any(c["error"] for c in calls):
            raise RuntimeError([r["error"] for r in calls if r["error"]])
        tokens = sum(c["output_tokens"] for c in calls)
        if case["fixed"] and any(c["output_tokens"] != c["budget"] or
                                 c["finish_reason"] != "length" for c in calls):
            raise ValueError("Fixed work changed")
        if steps:
            series, done = read_records(raw["steps"].encode())
            if len(done) != len(calls):
                raise RuntimeError("Engine did not drain")
        refill = sum(c["history_refill_tokens"] for c in calls)
        print(f"{name} {tokens}/{duration:.2f}s {tokens/duration:.2f} tok/s "
              f"preempt={server_stats['preemptions']} refill={refill}", flush=True)


def run(out, design, cases, model="qwen", pool=148, apc="on", repeats=2, probe="block"):
    if design not in ARMS or not cases or repeats <= 0 or pool < 128 or apc not in ("on","off"):
        raise ValueError("Invalid study settings")
    if design != "calibration" and probe != "block":
        raise ValueError("Require full probe outside calibration")
    name, revision = MODELS[model]
    args = argparse.Namespace(model_dir=HOME/"models"/name, gpu="0", seed=42,
                              startup_timeout=300, pool=pool, apc=apc, interval=0.2,
                              step_probe=probe=="block", no_probe=probe=="stock",
                              round4_probe=probe)
    args.kv_bytes = (pool+1)*block_bytes(json.loads((args.model_dir/"config.json").read_text()))
    packages = {n: version(n) for n in ("vllm", "torch", "transformers", "nvidia-cuda-runtime-cu12")}
    if packages["vllm"] != "0.12.0":
        raise ValueError("Use vLLM 0.12.0")
    out.mkdir(parents=True, exist_ok=False)
    (out/"raw").mkdir()
    if any("variant" in case for case in cases):
        from .round4_data import freeze4
        plans = freeze4(args, cases)
    else:
        plans = freeze(args, cases)
    save(out/"plans.json.gz", plans)
    meta = dict(created_utc=datetime.now(timezone.utc).isoformat(), model=model,
                model_revision=revision, design=design, probe=probe, pool=pool,
                kv_budget_bytes=args.kv_bytes, apc=apc, gpu=device_info(args.gpu),
                seed=args.seed, repeats=repeats, cases=cases, temperature=0.8, top_p=0.95,
                interval_s=args.interval, warmups=4, packages=packages, python=sys.version.split()[0],
                plans_hash=digest(plans), host_kib={a.strip(":"): int(b) for a,b,*_ in
                    map(str.split,Path("/proc/meminfo").read_text().splitlines())
                    if a in ("MemTotal:", "SwapTotal:")})
    json_file(out/"manifest.json", meta)
    with server(args, out, args.apc) as (_, url, log, flags):
        client = Client(url, name, details_enabled=True)
        meta.update(flags=flags, service_model=client.model, max_context=client.max_context)
        json_file(out/"manifest.json", meta)
        capture(meta, out, client, log, plans, args)


def cases4():
    items = json.loads((ROOT/"configs"/"round3.json").read_text(encoding="utf-8"))["cases"]
    data = {x["name"]: x for x in items}
    data["heldout"] = dict(data["four"], name="heldout", variant="heldout", description="独立新题交错")
    data["verify_example"] = dict(data["verify"], name="verify_example",
                                  variant="example", description="带格式示例的首答反馈")
    return data


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("design", choices=ARMS)
    p.add_argument("cases", nargs="+")
    p.add_argument("--probe", default="block", choices=("stock","end","block"))
    p.add_argument("--repeats", type=int, default=2)
    p.add_argument("--pool", type=int, default=148)
    p.add_argument("--model", default="qwen", choices=MODELS)
    p.add_argument("--apc", default="on", choices=("on","off"))
    args = vars(p.parse_args())
    args["cases"] = [cases4()[k] for k in args["cases"]]
    run(**args)
