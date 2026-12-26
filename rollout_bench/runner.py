"""Run a finite burst of trajectories with a cap on in-flight model calls."""

from __future__ import annotations

import heapq
import time
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from dataclasses import asdict, dataclass, field
from pathlib import Path
from statistics import fmean

from .client import Client
from .scheduler_stats import read_stats
from .telemetry import Monitor, cache_accounting
from .workloads import Scenario, Trajectory, build_workload, observation_ids


@dataclass
class State:
    trajectory: Trajectory
    observations: list[list[int]]
    prompt: list[int] = field(init=False)
    turn: int = 1
    history: int = 0
    ready: float = 0

    def __post_init__(self):
        self.prompt = self.trajectory.prompt_ids.copy()


def prepare(scenario: Scenario, client: Client, seed: int) -> list[State]:
    states = []
    for tr in build_workload(scenario, seed, client.encode):
        observations = [observation_ids(tr, t, client.encode) for t in range(1, scenario.turns)]
        total = len(tr.prompt_ids) + sum(tr.budgets) + sum(map(len, observations))
        if client.max_context and total > client.max_context:
            raise ValueError(f"{scenario.name}/{tr.id} needs {total} tokens, "
                             f"model limit is {client.max_context}")
        states.append(State(tr, observations))
    return states


def _request(state: State, client: Client, salt: str, fixed: bool, zero: float):
    tr, turn = state.trajectory, state.turn
    budget = tr.budgets[turn - 1]
    seed = (tr.seed + 1_000_003 * (turn - 1)) % (2**31)
    row = {
        "trajectory": tr.id, "group": tr.group_id, "sample": tr.sample_id, "turn": turn,
        "seed": seed, "input_tokens": len(state.prompt), "budget": budget,
        "history_tokens": state.history, "output_tokens": 0, "cached_tokens": None,
        "history_refill_tokens": None, "ttft_ms": None, "tpot_ms": None,
        "finish_reason": None, "error": None,
    }
    start = time.perf_counter()
    ids = []
    try:
        result = client.complete(state.prompt, budget, seed, salt, fixed)
        end = time.perf_counter()
        ids = result.ids
        row.update(output_tokens=len(ids), cached_tokens=result.cached_tokens,
                   ttft_ms=result.ttft_ms, tpot_ms=result.tpot_ms,
                   finish_reason=result.finish_reason)
        if result.cached_tokens is not None:
            row["history_refill_tokens"] = max(0, state.history - result.cached_tokens)
    except Exception as exc:
        end = time.perf_counter()
        row["error"] = f"{type(exc).__name__}: {exc}"[:500]
    ready_at = max(state.ready, zero)
    row.update(start_s=start - zero, end_s=end - zero, latency_ms=(end - start) * 1000,
               client_queue_ms=(start - ready_at) * 1000,
               ready_latency_ms=(end - ready_at) * 1000)
    return row, ids, end


def dispatch(scenario: Scenario, client: Client, states: list[State], salt: str, fixed: bool,
             admission=None, *, trace=None, chat_observations=False, react=None):
    """Resume a ready agent first. A waiting tool consumes no inference slot."""
    ready = list(states)
    sleeping = []
    inflight = {}
    rows, token_trace = [], []
    timed_choice = getattr(admission, "choose_at", None)
    with ThreadPoolExecutor(max_workers=scenario.concurrency) as pool:
        zero = time.perf_counter()
        if trace is not None:
            trace.update(zero=zero, decisions=[])
        while ready or inflight or sleeping:
            while len(inflight) < scenario.concurrency:
                # Resumed turns always precede untouched trajectories in both policies.
                now = time.perf_counter()
                while sleeping and sleeping[0][0] <= now:
                    ready.append(heapq.heappop(sleeping)[2])
                    ready.sort(key=lambda s: (s.turn == 1, s.ready))
                if not ready:
                    break
                if trace is not None:
                    before = time.perf_counter_ns()
                if timed_choice:
                    index = timed_choice(ready, list(inflight.values()), now-zero, len(sleeping))
                else:
                    index = admission.choose(ready, list(inflight.values())) if admission else 0
                if trace is not None:
                    after = time.perf_counter_ns()
                    trace["decisions"].append(dict(
                        ns=after, cost_ns=after-before, waiting=len(ready),
                        active=[s.trajectory.id for s in inflight.values()],
                        index=index, chosen=ready[index].trajectory.id if index is not None else None,
                        turn=ready[index].turn if index is not None else None))
                    if timed_choice:
                        trace["decisions"][-1].update(at_s=now-zero, detail=admission.last)
                if index is None:
                    if not inflight and not (timed_choice and sleeping):
                        raise RuntimeError("KV admission stalled with no active request")
                    break
                state = ready.pop(index)
                future = pool.submit(_request, state, client, salt, fixed, zero)
                inflight[future] = state
            timeout = None
            if sleeping and len(inflight) < scenario.concurrency:
                timeout = max(0, sleeping[0][0] - time.perf_counter())
            if not inflight:
                time.sleep(timeout)
                continue
            done, _ = wait(inflight, timeout=timeout, return_when=FIRST_COMPLETED)
            for future in done:
                state = inflight.pop(future)
                row, ids, end = future.result()
                rows.append(row)
                token_trace.append({"trajectory": row["trajectory"], "turn": state.turn,
                                    "output_ids": ids})
                if row["error"] or state.turn == scenario.turns:
                    continue
                state.prompt.extend(ids)
                state.history = len(state.prompt)
                observation = (react(row, ids) if react is not None
                               else state.observations[state.turn - 1])
                # A chat observation starts with the assistant's closing
                # delimiter. Natural generation may already include that ID.
                if chat_observations and observation and ids[-1] == observation[0]:
                    observation = observation[1:]
                state.prompt.extend(observation)
                state.turn += 1
                state.ready = end + scenario.tool_wait_ms / 1000
                heapq.heappush(sleeping, (state.ready, state.trajectory.id, state))
    rows.sort(key=lambda r: r["start_s"])
    return rows, token_trace, max(r["end_s"] for r in rows)


def percentile(numbers: list[float], p: float):
    """Linear interpolation at (n-1)*p, matching numpy's default."""
    if not numbers:
        return None
    ordered = sorted(numbers)
    index = (len(ordered) - 1) * p
    lower = int(index)
    return ordered[lower] + (ordered[min(lower + 1, len(ordered) - 1)] - ordered[lower]) * (index - lower)


def distributions(values: list[float], key: str):
    summary = {key + "_mean": fmean(values) if values else None}
    for q in (50, 95, 99):
        summary[f"{key}_p{q}"] = percentile(values, q / 100)
    return summary


def summarize(scenario: Scenario, rows: list[dict], duration: float) -> tuple[list[dict], dict]:
    by_id = {}
    for r in rows:
        by_id.setdefault(r["trajectory"], []).append(r)
    traces = []
    for name, calls in by_id.items():
        ok = len(calls) == scenario.turns and all(not r["error"] for r in calls)
        traces.append({
            "trajectory": name, "group": calls[0]["group"], "completed": ok,
            "turns": len(calls), "start_s": calls[0]["start_s"], "end_s": calls[-1]["end_s"],
            "latency_ms": 1000 * (calls[-1]["end_s"] - calls[0]["start_s"]),
            "output_tokens": sum(r["output_tokens"] for r in calls),
        })
    good = [r for r in rows if not r["error"]]
    completed = [t for t in traces if t["completed"]]
    planned = scenario.groups * scenario.samples_per_prompt
    generated = sum(r["output_tokens"] for r in good)
    refills = [r["history_refill_tokens"] for r in good if r["turn"] > 1]
    total_refill = sum(refills) if refills and None not in refills else None
    cached = [r["cached_tokens"] for r in good]
    summary = dict(
        scenario=scenario.name, concurrency=scenario.concurrency, turns=scenario.turns,
        planned_trajectories=planned, completed_trajectories=len(completed),
        planned_requests=planned * scenario.turns, requests=len(rows), successful_requests=len(good),
        failed_requests=len(rows) - len(good), skipped_requests=planned * scenario.turns - len(rows),
        makespan_s=duration, input_tokens=sum(r["input_tokens"] for r in good),
        output_tokens=generated, output_tokens_s=generated / duration,
        requests_s=len(good) / duration, trajectories_s=len(completed) / duration,
        history_refill_tokens=total_refill,
        client_cached_tokens=sum(cached) if cached and None not in cached else None,
    )
    for key in ("ttft_ms", "tpot_ms", "latency_ms", "client_queue_ms", "ready_latency_ms",
                "output_tokens"):
        summary.update(distributions([r[key] for r in good if r[key] is not None], key))
    summary.update(distributions([t["latency_ms"] for t in completed], "trajectory_ms"))
    return traces, summary


def measure(scenario: Scenario, client: Client, seed: int, salt: str, fixed: bool,
            monitor: Monitor, scheduler_log: Path | None = None, strategy="baseline") -> dict:
    states = prepare(scenario, client, seed)
    plan = [dict(asdict(s.trajectory), observations=s.observations) for s in states]
    offset = scheduler_log.stat().st_size if scheduler_log else None
    monitor.start()
    admission = None
    try:
        if strategy in ("kv", "span"):
            from .admission import Admission, SpanAdmission
            geometry = monitor.cache_config()
            policy = SpanAdmission if strategy == "span" else Admission
            admission = policy(geometry["kv_blocks_per_engine"] - 1,
                               geometry["kv_block_tokens"], geometry["prefix_caching_enabled"])
        elif strategy != "baseline":
            raise ValueError(f"unknown strategy {strategy!r}")
        rows, tokens, seconds = dispatch(scenario, client, states, salt, fixed, admission)
    finally:
        samples, server = monitor.stop()
    traces, summary = summarize(scenario, rows, seconds)
    summary["strategy"] = strategy
    if admission:
        summary.update(admission.stats())
    else:
        summary.update(admission_deferrals=0, admission_backfills=0)
    summary.update(server)
    if scheduler_log:
        summary.update(read_stats(scheduler_log, offset, summary["successful_requests"]))
        summary.update(scheduler_log_start=offset, scheduler_log_end=scheduler_log.stat().st_size)
    warnings = summary["warnings"]
    warnings.extend(summary.pop("scheduler_warnings", []))
    # Each synchronous, non-speculative step samples one fresh output per
    # finished prefill or decode. The final sampled token is never fed back.
    if summary.get("scheduled_tokens") is not None and summary["client_cached_tokens"] is not None:
        expected = (summary["input_tokens"] - summary["client_cached_tokens"]
                    + summary["output_tokens"] - summary["successful_requests"]
                    + summary["rescheduled_tokens"])
        summary["schedule_balance_error"] = summary["scheduled_tokens"] - expected
        if summary["schedule_balance_error"]:
            warnings.append("scheduled tokens do not balance with request IDs, prefix hits and replay")
    try:
        summary.update(cache_accounting(summary))
    except ValueError as exc:
        warnings.append(str(exc))
    for left, right in (("generation_tokens", "output_tokens"), ("prompt_tokens", "input_tokens"),
                        ("preemptions", "scheduler_preemptions")):
        if summary.get(left) is not None and summary.get(right) is not None:
            if summary[left] != summary[right]:
                warnings.append(f"{left} differs from {right}, check for other traffic or timing")
    return {"summary": summary, "requests": rows, "samples": samples, "trajectories": traces,
            "plan": plan, "tokens": tokens}
