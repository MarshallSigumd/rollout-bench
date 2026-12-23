"""Audit saved runs without a GPU. Usage: python -m rollout_bench.check results/RUN"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
from statistics import quantiles

from .scheduler_stats import read_stats
from .telemetry import cache_accounting


def _json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _lines(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def _csv(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def _require(condition, reason):
    if not condition:
        raise ValueError(reason)


def _check_delays(calls, row):
    """Rebuild tails from individual responses. Older trials lack ready_latency_ms."""
    _require(max(float(call["end_s"]) for call in calls) == row["makespan_s"],
             "last completion differs from makespan")
    for metric in ("ttft_ms", "latency_ms", "client_queue_ms", "ready_latency_ms"):
        if metric == "ready_latency_ms" and metric not in calls[0] and metric + "_p95" not in row:
            continue
        values = [float(call[metric]) for call in calls]
        p95 = quantiles(values, n=100, method="inclusive")[94] if len(values) > 1 else values[0]
        _require(math.isclose(p95, row[metric + "_p95"], abs_tol=1e-6), f"incorrect {metric} P95")


def check_window(root, meta, row, spec):
    folder = root / row["folder"]
    _require(_json(folder / "summary.json") == row, "summary mismatch")
    plan_file = folder / "plan.jsonl"
    _require(hashlib.sha256(plan_file.read_bytes()).hexdigest() == row["plan_sha256"],
             "input plan has changed")
    planned = _lines(plan_file)
    calls = _csv(folder / "requests.csv")
    tokens = _lines(folder / "tokens.jsonl")
    traces = _csv(folder / "trajectories.csv")
    n = spec["groups"] * spec["samples_per_prompt"]
    turns = spec["turns"]
    _require(n == len(planned) == len(traces) == row["completed_trajectories"], "incomplete trajectories")
    _require(n * turns == len(calls) == len(tokens) == row["successful_requests"], "missing requests")
    samples = _csv(folder / "samples.csv")
    _require(len(samples) == row["sample_count"] >= 2, "missing samples")
    records = {(c["trajectory"], int(c["turn"])): c for c in calls}
    outputs = {(t["trajectory"], t["turn"]): t["output_ids"] for t in tokens}
    keys = {(tr["id"], turn) for tr in planned for turn in range(1, turns + 1)}
    _require(len(keys) == len(calls) and keys == set(outputs) == set(records), "trajectory/turn key mismatch")
    events = []
    pattern = spec["output_tokens"]
    for index, tr in enumerate(planned):
        length = len(tr["prompt_ids"])
        _require(length == spec["prompt_tokens"], "first prompt length mismatch")
        _require(tr["budgets"] == [pattern[(index + t) % len(pattern)] for t in range(turns)],
                 "planned budgets differ from scenario")
        previous_end, history = 0, 0
        for turn in range(1, turns + 1):
            key = tr["id"], turn
            call, ids = records[key], outputs[key]
            _require(int(call["budget"]) == tr["budgets"][turn - 1], "wrong request budget")
            if meta["mode"] == "local":
                seed = (meta["seed"] + index) % (2**31)
                _require(tr["seed"] == seed and int(call["seed"]) == (seed + 1_000_003 * (turn - 1)) % (2**31),
                         "sampling seed differs from plan")
            _require(not call["error"] and int(call["input_tokens"]) == length, "input or stream error")
            _require(int(call["output_tokens"]) == len(ids) > 0, "output ID count mismatch")
            _require(int(call["history_tokens"]) == history, "history size mismatch")
            if meta["fixed_length"]:
                _require(len(ids) == tr["budgets"][turn - 1], "generation budget mismatch")
            start, end = float(call["start_s"]), float(call["end_s"])
            _require(0 <= start < end <= row["makespan_s"], "invalid request timeline")
            _require(0 <= float(call["ttft_ms"]) <= (end - start) * 1000 + .001, "invalid TTFT")
            ready_at = 0.0 if turn == 1 else previous_end + spec["tool_wait_ms"] / 1000
            for label, elapsed in (("latency_ms", end - start),
                                   ("client_queue_ms", start - ready_at),
                                   ("ready_latency_ms", end - ready_at)):
                if label in call:
                    _require(math.isclose(float(call[label]), elapsed * 1000, abs_tol=.001),
                             f"incorrect {label} for {key}")
            if turn > 1:
                _require(start + .0001 >= previous_end + spec["tool_wait_ms"] / 1000,
                         "tool delay is shorter than configured")
            previous_end = end
            events.extend([(start, 1), (end, -1)])
            if turn < turns:
                history = length + len(ids)
                length = history + len(tr["observations"][turn - 1])
    _check_delays(calls, row)
    running = 0
    for _, change in sorted(events):
        running += change
        _require(0 <= running <= spec["concurrency"], "in-flight limit violated")
    generated = sum(map(len, outputs.values()))
    _require(generated == row["output_tokens"] and
             math.isclose(generated / row["makespan_s"], row["output_tokens_s"]), "throughput mismatch")
    server = meta["servers"][row["variant"]]
    if meta["mode"] == "local":
        for key in ("preemptions", "prefix_hits_tokens", "prefix_queries_tokens", "kv_usage_peak",
                    "gpu_memory_used_mib_peak", "generation_tokens", "prompt_tokens"):
            _require(row.get(key) is not None, f"missing {key}")
        _require(row["generation_tokens"] == generated, "server/client token mismatch")
        _require(row["input_tokens"] == row["prompt_tokens"], "server/client prompt mismatch")
        _require(row["client_cached_tokens"] == sum(int(c["cached_tokens"]) for c in calls),
                 "cached tokens differ from request records")
        _require(row["input_tokens"] == sum(int(c["input_tokens"]) for c in calls),
                 "input tokens differ from request records")
        for source, key in (("prefix_cache_hits_total", "prefix_hits_tokens"),
                            ("prefix_cache_queries_total", "prefix_queries_tokens"),
                            ("num_preemptions_total", "preemptions"),
                            ("generation_tokens_total", "generation_tokens"),
                            ("prompt_tokens_total", "prompt_tokens")):
            delta = float(samples[-1][source]) - float(samples[0][source])
            _require(row[key] == delta, f"raw counter mismatch for {source}")
        for key, value in cache_accounting(row).items():
            if key in row:
                _require(row[key] == value, f"incorrect {key}")
    if row.get("strategy") in ("kv", "span"):
        _require(row["admission_admitted"] == len(calls), "missing KV admission decision")
        _require(0 < row["admission_reserved_peak"] <= row["admission_usable_blocks"],
                 "invalid reservation peak")
        _require(row["admission_usable_blocks"] == row["kv_blocks_per_engine"] - 1,
                 "admission capacity differs from service configuration")
    if server["scheduler_probe"]:
        scheduler = root / server.get("scheduler_file", row["variant"] + "-scheduler.jsonl")
        stats = read_stats(scheduler, row["scheduler_log_start"], len(calls), row["scheduler_log_end"])
        _require(not stats.pop("scheduler_warnings"), "scheduler log cannot be verified")
        for key, value in stats.items():
            _require(row[key] == value, f"scheduler mismatch for {key}")
        _require(row["preemptions"] == row["scheduler_preemptions"], "preemption counters disagree")
        expected = (sum(int(c["input_tokens"]) - int(c["cached_tokens"]) for c in calls)
                    + generated - len(calls) + stats["rescheduled_tokens"])
        _require(expected == stats["scheduled_tokens"], "scheduler token accounting mismatch")


def check_run(root: Path):
    meta = _json(root / "manifest.json")
    rows = _json(root / "summary.json")
    specs = {s["name"]: s for s in meta["scenarios"]}
    variants = set(meta["servers"])
    if meta["mode"] == "local":
        modes = ("off", "on") if meta["apc"] == "both" else (meta["apc"],)
        suffix = {"baseline": [""], "kv": ["-kv"], "both": ["-baseline", "-kv"],
                  "span": ["-span"], "triple": ["-baseline", "-kv", "-span"]}
        _require(variants == {"apc-" + m + s for m in modes for s in suffix[meta.get("strategy", "baseline")]},
                 "missing APC or admission variant")
    expected = {(name, variant, rep) for name in specs for variant in variants
                for rep in range(1, meta["repetitions"] + 1)}
    _require(rows and len(rows) == len(expected), "incomplete run")
    hashes, salts = {}, set()
    for row in rows:
        try:
            name = row["scenario"]
            expected.remove((name, row["variant"], row["repeat"]))
            if meta["mode"] == "local":
                policy = row["variant"].split("-")[2:] or ["baseline"]
                _require(policy == [row.get("strategy", "baseline")], "strategy differs from variant")
            _require(row["cache_salt"] not in salts, "reused cache namespace")
            salts.add(row["cache_salt"])
            _require(hashes.setdefault(name, row["plan_sha256"]) == row["plan_sha256"],
                     "plan changed between repetitions or variants")
            check_window(root, meta, row, specs[name])
        except (ValueError, KeyError, IndexError, OSError) as exc:
            raise ValueError(f"{row['folder']}: {exc}") from exc
    return len(rows), sum(r["requests"] for r in rows), sum(r["output_tokens"] for r in rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", type=Path, nargs="+")
    for path in parser.parse_args().paths:
        windows, requests, tokens = check_run(path)
        print(f"OK {path}: {windows} windows, {requests} requests, {tokens} generated tokens")
