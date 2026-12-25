"""Four-policy real Rollout captures. Each invocation creates a new archive."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
import random
import secrets
import sys
from dataclasses import asdict
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path

from .admission import Admission, SpanAdmission
from .affinity import AffinityAdmission
from .bench import json_file
from .client import Client
from .local import HOME, MODELS, block_bytes, device_info, server
from .round3_data import build_task
from .round3_stats import read_records
from .runner import State, dispatch
from .telemetry import Monitor
from .workloads import Scenario, Trajectory, build_workload

ROOT = Path(__file__).resolve().parents[1]
POLICIES = dict(baseline=None, kv=Admission, span=SpanAdmission, affinity=AffinityAdmission)
# Each arm occupies each position once, each ordered adjacent pair occurs once.
ORDERS = ((0, 1, 3, 2), (1, 2, 0, 3), (2, 3, 1, 0), (3, 0, 2, 1))


def packed(obj):
    return json.dumps(obj, ensure_ascii=False, separators=(",", ":"),
                      sort_keys=True, allow_nan=False).encode("utf-8")


def digest(obj):
    return hashlib.sha256(packed(obj)).hexdigest()


def save(path, obj):
    with path.open("xb") as f:
        f.write(gzip.compress(packed(obj), compresslevel=5, mtime=0))


def load(path):
    return json.loads(gzip.decompress(path.read_bytes()))


def scenario(case):
    turns = 2 if case["kind"] in ("tool", "feedback") else 1
    if (case["ordering"] not in ("interleaved", "grouped", "random")
            or case["kind"] not in ("math", "reading", "synthetic", "tool", "feedback", "contest")
            or case["kind"] == "feedback" and case["fixed"]
            or type(case["fixed"]) is not bool or case["concurrency"] > 16
            or type(case["prompt_tokens"]) is not int or case["prompt_tokens"] < 0
            or turns == 2 and len(case["output_tokens"]) != 2):
        raise ValueError(f"Invalid case {case}")
    return Scenario(case["name"], case["groups"], case["samples_per_prompt"],
                    case["concurrency"], case["prompt_tokens"] or 1,
                    case["output_tokens"], turns, case["tool_wait_ms"])


def plan_for(case, tokenizer, seed):
    """Freeze actual IDs, all turns' caps, observations and references before timing."""
    spec = scenario(case)
    plan = []
    if case["kind"] == "synthetic":
        encode = lambda text: tokenizer.encode(text, add_special_tokens=False)
        for tr in build_workload(spec, seed, encode):
            if len(tr.prompt_ids) + sum(tr.budgets) > 2048:
                raise ValueError("Would exceed model context, refusing to truncate")
            plan.append(dict(**asdict(tr), observations=[], reference=None, source="synthetic"))
    else:
        for group in range(spec.groups):
            if case["kind"] == "feedback":
                from .feedback import build_feedback
                task = build_feedback(tokenizer, group, case["prompt_tokens"])
            elif case["kind"] == "contest":
                from .contest import build_contest
                task = build_contest(tokenizer, group, case["prompt_tokens"])
            else:
                task = build_task(tokenizer, case["kind"], group, case["prompt_tokens"])
            prompt = task.pop("prompt_ids")
            observation = task.pop("observation_ids")
            for sample in range(spec.samples_per_prompt):
                i = len(plan)
                budgets = (tuple(spec.output_tokens) if spec.turns == 2 else
                           (spec.output_tokens[i % len(spec.output_tokens)],))
                if len(prompt) + sum(budgets) + len(observation) > 2048:
                    raise ValueError("Would exceed model context, refusing to truncate")
                name = f"g{group:04d}"
                tr = Trajectory(f"{name}-s{sample:03d}", name, sample, prompt, budgets,
                                (seed+i) % 2**31)
                plan.append(dict(**asdict(tr), observations=[observation] if observation else [],
                                 **task))
    if case["ordering"] == "interleaved":
        plan.sort(key=lambda item: (item["sample_id"], item["group_id"]))
    if case["ordering"] == "random":
        random.Random(seed).shuffle(plan)
    return plan


def states_for(plan, repeat):
    # Vary sampling RNG across repeats while preserving task and presentation order.
    result = []
    for p in plan:
        tr = Trajectory(p["id"], p["group_id"], p["sample_id"], p["prompt_ids"],
                        tuple(p["budgets"]), (p["seed"] + (repeat-1)*10007) % 2**31)
        result.append(State(tr, p["observations"]))
    return result


def windows(meta):
    for repeat in range(1, meta["repeats"]+1):
        for i, case in enumerate(meta["cases"]):
            for index in ORDERS[(i+repeat-1) % 4]:
                strategy = tuple(POLICIES)[index]
                name = f"{repeat:02d}-{case['name']}-{strategy}"
                yield case, repeat, strategy, name


def _tail(path, start):
    with path.open("rb") as f:
        f.seek(start)
        return f.read()


def responder(plan, tokenizer):
    from .feedback import judge
    tasks = {p["id"]: p for p in plan}

    def react(row, ids):
        task = tasks[row["trajectory"]]
        text = tokenizer.decode(ids, skip_special_tokens=True)
        state = judge(text, task["reference"])
        row.update(feedback=state, first_text=text, first_hash=digest(ids))
        return task["feedback_options"][state]

    return react


def capture(meta, out, client, probe, plans, args):
    steps = probe.with_name("steps.jsonl")
    tokenizer = None
    if any(c["kind"] == "feedback" for c in meta["cases"]):
        from tokenizers import Tokenizer
        tokenizer = Tokenizer.from_file(str(args.model_dir/"tokenizer.json"))
    for i in range(meta["warmups"]):
        client.complete(client.encode("Solve 7*8 and explain the answer.\nAnswer:"),
                        24, i, secrets.token_hex(24))
    for case, repeat, strategy, name in windows(meta):
        print(name, flush=True)
        spec = scenario(case)
        plan = plans[spec.name]
        react = responder(plan, tokenizer) if case["kind"] == "feedback" else None
        states = states_for(plan, repeat)
        salt = secrets.token_hex(24)
        monitor = Monitor(client.url + "/metrics", args.interval, args.gpu)
        trace = {}
        left, right = probe.stat().st_size, steps.stat().st_size
        policy = POLICIES[strategy]
        admission = policy(args.pool, 16, args.apc == "on") if policy else None
        first = pressure()
        monitor.start()
        try:
            geometry = monitor.cache_config()
            if (geometry["kv_blocks_per_engine"] != args.pool + 1 or
                    geometry["kv_block_tokens"] != 16 or
                    geometry["prefix_caching_enabled"] != (args.apc == "on")):
                raise RuntimeError(f"Wrong engine geometry {geometry}")
            calls, outputs, duration = dispatch(spec, client, states, salt, case["fixed"],
                                                admission, trace=trace,
                                                chat_observations=spec.turns == 2, react=react)
        finally:
            samples, server_stats = monitor.stop()
        last = pressure()
        raw = dict(pressure={k: last[k]-v for k, v in first.items()}, window=name, plan_hash=digest(plan), repeat=repeat, strategy=strategy,
                   cache_salt=salt, trace=trace, requests=calls, tokens=outputs,
                   duration=duration, samples=samples, server=server_stats,
                   policy=admission.stats() if admission else {},
                   scheduler=_tail(probe, left).decode(), steps=_tail(steps, right).decode())
        save(out / "raw" / (name+".json.gz"), raw)
        if len(calls) != len(plan)*spec.turns or any(c["error"] for c in calls):
            raise RuntimeError([r["error"] for r in calls if r["error"]])
        trace_steps, done = read_records(raw["steps"].encode())
        if len(done) != len(calls):
            raise RuntimeError("Engine did not drain")
        tokens = sum(c["output_tokens"] for c in calls)
        print(f"  {tokens} tok / {duration:.2f} s = {tokens/duration:.1f} tok/s,"
              f" {len(trace_steps)} steps, {sum(d['preemptions'] for d in done)} preemptions,"
              f" {sum(d['replay'] for d in done)} replay", flush=True)

def pressure():
    """Cumulative host counters for diagnosing memory contention on Linux."""
    row = {}
    for name in ("cpu", "io", "memory"):
        path = Path("/proc/pressure") / name
        if path.is_file():
            for line in path.read_text().splitlines():
                row[name+"_"+line.split()[0]+"_us"] = int(line.split("total=")[1])
    for line in Path("/proc/vmstat").read_text().splitlines():
        k, v = line.split()
        if k in ("pswpin", "pswpout", "pgmajfault"):
            row[k] = int(v)
    return row


def freeze(args, cases):
    # AutoTokenizer does not need torch. Revert the flag for the vLLM child.
    previous = os.environ.get("USE_TORCH")
    os.environ["USE_TORCH"] = "0"
    try:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(args.model_dir, local_files_only=True)
        plans = {case["name"]: plan_for(case, tok, args.seed) for case in cases}
    finally:
        if previous is None:
            del os.environ["USE_TORCH"]
        else:
            os.environ["USE_TORCH"] = previous
    return plans


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=MODELS, default="qwen")
    parser.add_argument("--pool", type=int, default=148, help="usable 16-token KV blocks")
    parser.add_argument("--apc", choices=("on", "off"), default="on")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--repeat", type=int, default=4)
    parser.add_argument("--gpu", default="0")
    parser.add_argument("--interval", type=float, default=0.2)
    parser.add_argument("--out", type=Path, required=True, help="new run directory")
    parser.add_argument("--config", type=Path, default=ROOT/"configs"/"round3.json")
    parser.add_argument("--only", nargs="+")
    parser.add_argument("--warmup", type=int, default=4)
    parser.add_argument("--startup-timeout", type=int, default=300)
    parser.add_argument("--capture-only", action="store_true")
    args = parser.parse_args()
    if args.pool < 128 or args.warmup < 1 or args.repeat < 1 or args.interval <= 0:
        parser.error("Require at least 128 usable blocks, one warmup and one repeat")
    all_cases = json.loads(args.config.read_text(encoding="utf-8-sig"))["cases"]
    cases = [c for c in all_cases if not args.only or c["name"] in args.only]
    if not cases or len(cases) != len({c["name"] for c in cases}) or (
            args.only and len(args.only) != len(cases)):
        parser.error("Empty selection, unknown case or duplicate case")
    model, revision = MODELS[args.model]
    args.model_dir = HOME / "models" / model
    args.step_probe, args.no_probe = True, False
    block = block_bytes(json.loads((args.model_dir / "config.json").read_text()))
    args.kv_bytes = (args.pool+1)*block
    packages = {n: version(n) for n in ("vllm", "torch", "transformers", "nvidia-cuda-runtime-cu12")}
    if packages["vllm"] != "0.12.0":
        parser.error("The engine observer is pinned to vLLM 0.12.0")
    now = datetime.now(timezone.utc)
    out = args.out
    out.mkdir(parents=True, exist_ok=False)
    (out/"raw").mkdir()
    print(f"Freezing {len(cases)} cases in {out}", flush=True)
    plans = freeze(args, cases)
    save(out/"plans.json.gz", plans)
    meta = dict(created_utc=now.isoformat(), model=args.model, model_revision=revision,
                pool=args.pool, kv_budget_bytes=args.kv_bytes, apc=args.apc,
                gpu=device_info(args.gpu), seed=args.seed, repeats=args.repeat, cases=cases,
                temperature=0.8, top_p=0.95, interval_s=args.interval,
                warmups=args.warmup, packages=packages, python=sys.version.split()[0],
                plans_hash=digest(plans), swap_kib=int(next(line.split()[1] for line in
                    Path("/proc/meminfo").read_text().splitlines() if line.startswith("SwapTotal:"))))
    json_file(out/"manifest.json", meta)
    with server(args, out, args.apc) as (_, url, probe, flags):
        client = Client(url, model, details_enabled=True)
        meta.update(flags=flags, service_model=client.model, max_context=client.max_context)
        json_file(out/"manifest.json", meta)
        capture(meta, out, client, probe, plans, args)
    if not args.capture_only:
        from .round3_audit import rebuild
        rebuild(out, write=True, model_dir=args.model_dir)
        print("Verified", out, flush=True)


if __name__ == "__main__":
    main()
