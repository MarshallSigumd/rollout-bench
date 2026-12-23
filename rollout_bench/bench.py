"""Shared command-line options, run metadata and per-window result files."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import platform
import secrets
import sys
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

from . import __version__
from .client import Client
from .report import build_report
from .runner import measure
from .telemetry import Monitor
from .workloads import load_scenarios


def json_file(path: Path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                    encoding="utf-8", newline="\n")


def csv_file(path: Path, rows: list[dict]):
    keys = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=keys, lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({k: json.dumps(v, ensure_ascii=False) if isinstance(v, list) else v
                             for k, v in row.items()})


def options(parser):
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--suite", choices=["smoke", "study", "pressure", "comparison", "mixed"], default="smoke")
    source.add_argument("--config", type=Path, help="use a custom scenario JSON file")
    parser.add_argument("--only", nargs="+", help="subset of scenario names")
    parser.add_argument("--out", type=Path, default=Path("results"), help="parent of new run")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--strategy", choices=["baseline", "kv", "both", "span", "triple"],
                        help="admission policy (mixed: triple, comparison: both, others: baseline)")
    parser.add_argument("--repeat", type=int, default=1)
    parser.add_argument("--warmup", type=int, default=2, help="untimed model calls per server")
    parser.add_argument("--interval", type=float, default=0.1, help="telemetry period in seconds")
    parser.add_argument("--timeout", type=float, default=120, help="request socket timeout in seconds")
    parser.add_argument("--allow-eos", action="store_true", help="allow natural early stops")
    return parser


def _positive(x):
    return math.isfinite(x) and x > 0


def new_run(args, environment: dict):
    if not getattr(args, "strategy", None):
        args.strategy = {"comparison": "both", "mixed": "triple"}.get(args.suite, "baseline")
    if args.warmup < 0 or args.repeat < 1 or not _positive(args.interval) or not _positive(args.timeout):
        raise ValueError("require warmup >= 0, repeat >= 1 and finite positive interval and timeout")
    config = args.config or Path(__file__).resolve().parents[1] / "configs" / f"{args.suite}.json"
    scenarios = load_scenarios(config)
    if args.only:
        missing = set(args.only) - {s.name for s in scenarios}
        if missing:
            raise ValueError(f"unknown scenarios: {sorted(missing)}")
        scenarios = [s for s in scenarios if s.name in args.only]
    now = datetime.now(timezone.utc)
    out = args.out / (now.strftime("%Y%m%dT%H%M%SZ") + "-" + secrets.token_hex(3))
    out.mkdir(exist_ok=False, parents=True)
    print("Results:", out, flush=True)
    meta = {
        "created_utc": now.isoformat(), "rollout_bench": __version__,
        "python": sys.version.split()[0], "os": platform.system(), "platform": platform.machine(),
        "config_file": config.name, "seed": args.seed, "repetitions": args.repeat, "strategy": args.strategy,
        "warmup_requests": args.warmup, "sample_interval_s": args.interval,
        "timeout_s": args.timeout, "fixed_length": not args.allow_eos, "temperature": 0.8,
        "top_p": 0.95, "scenarios": [asdict(s) for s in scenarios], "servers": {},
        **environment,
    }
    json_file(out / "manifest.json", meta)
    return out, meta, scenarios


TRIPLE_ORDERS = ((0, 1, 2), (1, 2, 0), (2, 0, 1), (2, 1, 0), (0, 2, 1), (1, 0, 2))


def _schedule(args, scenarios, policies):
    for repeat in range(1, args.repeat + 1):
        # In a pair use one live engine and alternate which policy runs first.
        for i, spec in enumerate(scenarios):
            if len(policies) == 3:
                indices = TRIPLE_ORDERS[(repeat - 1 + i) % len(TRIPLE_ORDERS)]
                order = [policies[index] for index in indices]
            else:
                order = policies if (repeat + i) % 2 else policies[::-1]
            for label, policy in order:
                yield repeat, spec, label, policy


def run_windows(args, out, meta, scenarios, label, url, *, model=None, api_key=None,
                details=False, gpu=None, scheduler_log=None, server_options=None):
    client = Client(url, model, args.timeout, api_key, details)
    server = {
        "model": client.model, "version": client.version, "max_context": client.max_context,
        "prompt_details_enabled": details, "gpu": gpu, "scheduler_probe": bool(scheduler_log),
        "scheduler_file": label + "-scheduler.jsonl" if scheduler_log else None,
        **(server_options or {}),
    }
    names = {"both": ("baseline", "kv"), "triple": ("baseline", "kv", "span")}
    policies = [(label if args.strategy == "baseline" else f"{label}-{name}", name)
                for name in names.get(args.strategy, (args.strategy,))]
    for variant, _ in policies:
        meta["servers"][variant] = server
    json_file(out / "manifest.json", meta)
    warm = client.encode("Solve 7*8 and explain the answer.\nAnswer:")
    for i in range(args.warmup):
        client.complete(warm, 12, i, secrets.token_hex(24))
    results = []
    for repeat, spec, label, strategy in _schedule(args, scenarios, policies):
        folder = out / label / f"{repeat:02d}-{spec.name}"
        folder.mkdir(parents=True)
        # Same salt inside a window, fresh namespace across scenarios, repetitions and runs.
        salt = secrets.token_hex(24)
        monitor = Monitor(client.url + "/metrics", args.interval, gpu, api_key)
        print(f"[{label} #{repeat}] {spec.name}", flush=True)
        data = measure(spec, client, args.seed, salt, not args.allow_eos, monitor, scheduler_log, strategy)
        for key in ("requests", "trajectories", "samples"):
            csv_file(folder / f"{key}.csv", data[key])
        for key in ("plan", "tokens"):
            with (folder / f"{key}.jsonl").open("w", encoding="utf-8", newline="\n") as f:
                for item in data[key]:
                    print(json.dumps(item, ensure_ascii=False), file=f)
        summary = {"variant": label, "repeat": repeat, **data["summary"],
                   "folder": folder.relative_to(out).as_posix(), "cache_salt": salt,
                   "plan_sha256": hashlib.sha256((folder / "plan.jsonl").read_bytes()).hexdigest()}
        json_file(folder / "summary.json", summary)
        results.append(summary)
        print(f"  {summary['successful_requests']}/{summary['planned_requests']} requests, "
              f"{summary['output_tokens']} tokens in {summary['makespan_s']:.3f}s, "
              f"{summary['output_tokens_s']:.2f} tok/s", flush=True)
        for message in summary["warnings"]:
            print(f"  warning: {message}", flush=True)
        if summary["failed_requests"]:
            print("  first failure:", next(r["error"] for r in data["requests"] if r["error"]))
            # A timed-out request might still be active on the server.
            return results
    return results


def finish(out, meta, rows):
    if not rows:
        return 1
    csv_file(out / "summary.csv", rows)
    json_file(out / "summary.json", rows)
    build_report(out, meta, rows)
    print("Report:", out / "report.html", flush=True)
    return int(any(r["failed_requests"] for r in rows))


def remote_main():
    parser = options(argparse.ArgumentParser(description="Benchmark an existing dedicated vLLM endpoint"))
    parser.add_argument("--url", default="http://127.0.0.1:8000", help="service root without /v1")
    parser.add_argument("--model", help="served model ID (defaults to first one)")
    parser.add_argument("--gpu", help="local physical GPU ID (off by default for a remote engine)")
    parser.add_argument("--details-enabled", action="store_true",
                        help="vLLM 0.12.0 started with --enable-prompt-tokens-details")
    args = parser.parse_args()
    out, meta, scenarios = new_run(args, {"mode": "external"})
    rows = run_windows(args, out, meta, scenarios, "external", args.url, model=args.model,
                       api_key=os.getenv("VLLM_API_KEY"), details=args.details_enabled, gpu=args.gpu)
    return finish(out, meta, rows)
