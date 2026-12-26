"""Verify raw study3 captures and recover metrics offline without vLLM."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
from collections import defaultdict
from pathlib import Path
from statistics import fmean, pstdev

from .admission import Admission
from .bench import csv_file, json_file
from .decision_check import check_decisions
from .local import HOME, MODELS
from .round3_data import reward
from .round3_stats import read_records
from .runner import percentile, summarize
from .scheduler_stats import read_stats
from .study3 import digest, freeze, load, save, scenario, states_for, windows
from .telemetry import cache_accounting


def require(ok, why):
    if not ok:
        raise ValueError("Invalid capture: " + why)


def verify_plan(case, plan, seed):
    spec = scenario(case)
    expected = [(i, j) for i in range(spec.groups) for j in range(spec.samples_per_prompt)]
    if case["ordering"] == "random":
        random.Random(seed).shuffle(expected)
    elif case["ordering"] == "interleaved":
        expected.sort(key=lambda pos: pos[1])
    require(len(plan) == len(expected), "trajectory count")
    prompts = {}
    for p, (i, j) in zip(plan, expected):
        ix = i*spec.samples_per_prompt+j
        pattern = spec.output_tokens
        budgets = list(pattern) if spec.turns == 2 else [pattern[ix % len(pattern)]]
        require(p["id"] == f"g{i:04d}-s{j:03d}" and p["group_id"] == f"g{i:04d}"
                and p["sample_id"] == j and p["seed"] == (seed+ix) % 2**31 and
                p["budgets"] == budgets, "ordering, identifiers or budgets")
        require((not case["prompt_tokens"] or len(p["prompt_ids"]) == spec.prompt_tokens)
                and p["prompt_ids"] == prompts.setdefault(i, p["prompt_ids"])
                and len(p["observations"]) == spec.turns-1 and
                len(p["prompt_ids"])+sum(budgets)+sum(map(len, p["observations"])) <= 2048,
                "prompt or history size")
    require(len(set(map(tuple, prompts.values()))) == spec.groups, "duplicate task across groups")


def realized_plan(raw, plan, tokenizer=None):
    """Reconstruct only the realized feedback, leaving the frozen plan intact."""
    from .feedback import judge
    first = {r["trajectory"]: r for r in raw["requests"] if r["turn"] == 1}
    generated = {r["trajectory"]: r["output_ids"] for r in raw["tokens"] if r["turn"] == 1}
    result = []
    for p in plan:
        row, ids = first[p["id"]], generated[p["id"]]
        require(row["first_hash"] == digest(ids) and
                judge(row["first_text"], p["reference"]) == row["feedback"], "feedback mismatch")
        if tokenizer:
            require(tokenizer.decode(ids, skip_special_tokens=True) == row["first_text"],
                    "first response mismatch")
        result.append(dict(p, observations=[p["feedback_options"][row["feedback"]]]))
    return result


def joined(raw, case, plan, done):
    """Rebuild every prompt, including generated history, from immutable inputs."""
    calls = {(r["trajectory"], r["turn"]): r for r in raw["requests"]}
    outputs = {(r["trajectory"], r["turn"]): r["output_ids"] for r in raw["tokens"]}
    completions = {d["seed"]: d for d in done}
    require(len(calls) == len(raw["requests"]) == len(outputs) == len(raw["tokens"])
            == len(completions) == len(done) == len(plan)*scenario(case).turns,
            "not one successful record per planned request")
    prompts = {}
    for state in states_for(plan, raw["repeat"]):
        tr = state.trajectory
        ready = 0
        for turn, budget in enumerate(tr.budgets, 1):
            key = (tr.id, turn)
            r, ids = calls[key], outputs[key]
            seed = (tr.seed + 1000003*(turn-1)) % 2**31
            d = completions[seed]
            require(seed not in prompts and r["seed"] == seed and not r["error"]
                    and r["sample"] == tr.sample_id and r["group"] == tr.group_id,
                    "identity or seed mismatch")
            require(d["budget"] == r["budget"] == budget and
                    d["prompt"] == r["input_tokens"] == len(state.prompt) and
                    d["cached"] == r["cached_tokens"] and
                    d["output"] == r["output_tokens"] == len(ids) and
                    r["history_tokens"] == state.history and
                    r["history_refill_tokens"] == max(0, state.history-d["cached"]),
                    "client, plan and engine lengths differ")
            reason = r["finish_reason"]
            require((reason == "length" and d["status"] == "FINISHED_LENGTH_CAPPED" and
                     len(ids) == budget) or (not case["fixed"] and reason == "stop"
                     and d["status"] == "FINISHED_STOPPED"), "inconsistent stop reason or budget")
            require(ready <= r["start_s"] <= r["end_s"] <= raw["duration"] and
                    abs(r["ready_latency_ms"]-1000*(r["end_s"]-ready)) < .01 and
                    abs(r["client_queue_ms"]-1000*(r["start_s"]-ready)) < .01 and
                    abs(r["latency_ms"]-1000*(r["end_s"]-r["start_s"])) < .01,
                    "inconsistent request clock")
            ready = r["end_s"] + case["tool_wait_ms"]/1000
            prompts[seed] = state.prompt.copy()
            if turn < len(tr.budgets):
                state.prompt.extend(ids)
                state.history = len(state.prompt)
                obs = state.observations[turn-1]
                state.prompt.extend(obs[1:] if ids[-1] == obs[0] else obs)
    require(max(c["end_s"] for c in calls.values()) == raw["duration"], "wrong makespan")
    return prompts, outputs


def prefix_costs(calls, prompts):
    """First-turn full block duplicate work, independent of the APC switch.

    Count actual first-pass misses of blocks on a repeated exact token path.
    The last prompt position is always private here. Calculated before replay.
    """
    prefix = Admission(10**6, 16, True)
    root = {}
    first = [r for r in calls if r["turn"] == 1]
    opportunities = 16 * sum(prefix._shared(root, prompts[r["seed"]], True) for r in first)
    hits = sum(r["cached_tokens"] for r in first)
    # Only count the part unique to this question toward sibling hits. A
    # common system prompt, or even a common demo, gets no within-group credit.
    by_group = {r["group"]: prompts[r["seed"]] for r in first}
    common = {}
    for group, prompt in by_group.items():
        others = {}
        for other, ids in by_group.items():
            if other != group:
                prefix._shared(others, ids, True)
        common[group] = 16 * prefix._shared(others, prompt, False)
    sibling_hits = sum(max(0, r["cached_tokens"] - common[r["group"]]) for r in first)
    sibling_possible = sum(((len(p)-1)//16*16-common[g]) *
                           (sum(r["group"] == g for r in first)-1)
                           for g, p in by_group.items())
    history = sum(r["history_tokens"] for r in calls)
    refill = sum(r["history_refill_tokens"] for r in calls)
    require(0 <= hits <= opportunities and 0 <= sibling_hits <= sibling_possible,
            "unexpected reuse outside first-turn prefix tree")
    return dict(duplicate_prefill_tokens=opportunities-hits, first_shareable_tokens=opportunities,
                first_reuse_rate=hits/sum(r["input_tokens"] for r in first),
                sibling_hit_tokens=sibling_hits, sibling_possible_tokens=sibling_possible,
                sibling_yield=sibling_hits/sibling_possible if sibling_possible else None,
                history_tokens=history, history_reuse_rate=1-refill/history if history else None)


def timeline(raw, steps, prompts, meta):
    """Align the process-shared monotonic clock with admission until SSE completion."""
    zero = raw["trace"]["zero"]
    trace = raw["trace"]["decisions"]
    starts = {(d["chosen"], d["turn"]): d["ns"] for d in trace if d["chosen"]}
    require(len(starts) == len(raw["requests"]), "admission trace size")
    reservations = Admission(meta["pool"], 16, meta["apc"] == "on")
    intervals = []
    for c in raw["requests"]:
        start = starts[c["trajectory"], c["turn"]]
        require(start/1e9 <= zero + c["start_s"] + 1e-6, "submission after request started")
        intervals.append((start, round((zero+c["end_s"])*1e9), c["seed"],
                          (c["input_tokens"] + c["budget"] + 14)//16))
    series, cache = [], {}
    for row in steps:
        now = row["ns"]
        live = tuple((seed, n) for left, right, seed, n in intervals if left <= now <= right)
        if live not in cache:
            tree = {}
            cache[live] = sum(n-reservations._shared(tree, prompts[seed], True)
                              for seed, n in live)
        require(all(any(t[0] == seed for seed, _ in live) for t in row["tasks"]),
                "scheduled outside client interval")
        series.append([round((now/1e9-zero)*1000, 3), cache[live], row["active"],
                       len(row["tasks"]), row["prefill"], row["replay"]])
    return series


def quality(plan, outputs, answers):
    """Compute verifiable exact-match signals and within-prompt relative rewards."""
    groups = defaultdict(list)
    distinct = defaultdict(set)
    for p in plan:
        key, group = p["id"], p["group_id"]
        ids = outputs[key, len(p["budgets"])]
        distinct[group].add(tuple(ids))
        require(answers[key]["hash"] == digest(ids), "decoded response mismatch")
        if p["reference"] is not None:
            groups[group].append((key, reward(answers[key]["text"], p["reference"])))
    scores, mixed = {}, 0
    for items in groups.values():
        values = [r for _, r in items]
        mean, std = fmean(values), pstdev(values)
        mixed += std > 0
        for key, value in items:
            scores[key] = (value, (value-mean)/std if std else 0.0)
    return scores, dict(
        distinct_rate=sum(map(len, distinct.values()))/len(plan),
        reward_mean=fmean(r[0] for r in scores.values()) if scores else None,
        informative_groups=mixed if groups else None)

def validate_engine(raw, summary, steps, done, meta):
    n = len(done)
    stats = read_stats(raw["scheduler"].encode(), 0, n)
    require(not stats.pop("scheduler_warnings"), "missing scheduler data")
    events = {e["id"]: e for e in map(json.loads, raw["scheduler"].splitlines())}
    for d in done:
        e = events[d["id"]]
        require((e["preemptions"], e["replayed"], e["status"]) ==
                (d["preemptions"], d["replay"], d["status"]), "release event mismatch")
    require(all(s["usable"] == meta["pool"] for s in steps) and
            stats["kv_blocks_usable"] == meta["pool"] and
            raw["server"]["kv_blocks_per_engine"] == meta["pool"] + 1 and
            raw["server"]["kv_budget_bytes"] == meta["kv_budget_bytes"] and
            raw["server"]["prefix_caching_enabled"] == (meta["apc"] == "on"),
            "changed engine settings")
    gain = sum(d["resume_gain"] for d in done)
    predicted = (summary["input_tokens"] - summary["client_cached_tokens"] +
                 summary["output_tokens"] - n + stats["rescheduled_tokens"] - gain)
    require(stats["scheduled_tokens"] == sum(r["scheduled"] for r in steps) == predicted,
            "token balance")
    samples = raw["samples"]
    require(len(samples) >= 2 and samples[0]["running"] == samples[-1]["running"] == 0
            and samples[0]["waiting"] == samples[-1]["waiting"] == 0,
            "engine not idle at both boundaries")
    for gauge, key, value in (
        ("num_preemptions_total", "preemptions", stats["scheduler_preemptions"]),
        ("generation_tokens_total", "generation_tokens", summary["output_tokens"]),
        ("prompt_tokens_total", "prompt_tokens", summary["input_tokens"]),
        ("prefix_cache_hits_total", "prefix_hits_tokens", raw["server"]["prefix_hits_tokens"]),
        ("prefix_cache_queries_total", "prefix_queries_tokens", raw["server"]["prefix_queries_tokens"])
    ):
        require(samples[-1][gauge] - samples[0][gauge] == raw["server"][key] == value,
                "disagreement with independent service metrics: "+key)
    return {**stats, "resume_gain": gain, "schedule_balance_error": 0}


def analyze(meta, case, plan, raw, answers):
    steps, done = read_records(raw["steps"].encode())
    if case["kind"] == "feedback":
        plan = realized_plan(raw, plan)
    check_decisions(plan, case, raw["repeat"], raw["strategy"], meta["pool"], meta["apc"], raw)
    prompts, outputs = joined(raw, case, plan, done)
    spec = scenario(case)
    rows = raw["requests"]
    trajectories, summary = summarize(spec, rows, raw["duration"])
    engine = validate_engine(raw, summary, steps, done, meta)
    scores, extra = quality(plan, outputs, answers)
    series = timeline(raw, steps, prompts, meta)
    parallel = [t[3] for t in series]
    gaps = sorted(t["end_s"] for t in trajectories)
    short, long = min(r["budget"] for r in rows), max(r["budget"] for r in rows)
    def p95(n):
        return percentile([r["ready_latency_ms"] for r in rows if r["budget"] == n], .95)
    def total(key):
        return sum(r[key] for r in steps)
    strategy = raw["strategy"]
    capped = sum(r["finish_reason"] == "length" for r in rows)
    # Descriptive only: these values are never seen by admission.
    true_lengths = [r["output_tokens"] for r in rows]
    cap_errors = [r["budget"] - r["output_tokens"] for r in rows]
    summary.update({k: case[k] for k in ("kind", "description", "ordering", "fixed",
                                         "groups", "samples_per_prompt", "tool_wait_ms")})
    summary.update({k: meta[k] for k in ("model", "pool", "apc")})
    summary.update({k: raw[k] for k in ("strategy", "repeat", "window", "cache_salt")})
    summary.update(raw["server"])
    summary.update(engine)
    summary.update(cache_accounting(summary))
    summary.update(prefix_costs(rows, prompts))
    summary.update(extra)
    if case["kind"] == "feedback":
        changes = [(int(r["feedback"] == "correct"), scores[r["trajectory"]][0])
                   for r in rows if r["turn"] == 1]
        summary.update(first_reward_mean=fmean(a for a, b in changes),
                       corrected_count=changes.count((0, 1)), regressed_count=changes.count((1, 0)),
                       first_format_errors=sum(r.get("feedback") == "format" for r in rows))
    summary.update(dict(admission_deferrals=0, admission_backfills=0, affinity_moves=0,
                        extra_live_matches=0))
    summary.update(raw["policy"])
    summary.update(
        plan_hash=raw["plan_hash"], budget_tokens=sum(sum(p["budgets"]) for p in plan),
        capped=capped, stopped=len(rows)-capped, scheduled_steps=len(steps),
        active_mean=fmean(parallel), tail_active_mean=fmean(parallel[-math.ceil(len(steps)*.2):]),
        actual_mean=fmean(r[2] for r in series), reserved_mean=fmean(r[1] for r in series),
        reserve_under_steps=sum(t[2] > t[1] for t in series),
        prefill_tokens=total("prefill"), decode_tokens=total("decode"),
        replay_prefill_tokens=total("replay_prefill"), evicted_blocks=total("evicted_same"),
        evicted_all=total("evicted"), hits_live=total("hits_live"), hits_idle=total("hits_idle"),
        release_blocks=sum(d["released"] for d in done),
        decision_ms=sum(d["cost_ns"] for d in raw["trace"]["decisions"])/1e6,
        decision_count=len(raw["trace"]["decisions"]),
        short_p95_ms=p95(short) if short < long else None,
        long_p95_ms=p95(long) if short < long else None,
        last_gap_ms=1000*(gaps[-1]-gaps[-2]) if len(gaps) > 1 else 0,
        cap_mae=fmean(cap_errors), length_cv=pstdev(true_lengths)/fmean(true_lengths),
        memory_stall_fraction=raw["pressure"].get("memory_full_us", 0)/1e6/raw["duration"],
        host_pressure=raw["pressure"], audit_pass=True)
    require(not case["fixed"] or summary["output_tokens"] == summary["budget_tokens"],
            "shortened fixed generation")
    if summary.get("route") == "wave":
        # Only this explicitly experimental arm models early release. Column
        # one is simultaneous final demand. Column two is physical occupancy.
        require(strategy=="wave" and meta.get("design")=="release" and
                case["kind"]=="synthetic" and case["fixed"],"unexpected release route")
        estimates = {(d["detail"]["estimate"],d["detail"]["full"])
                     for d in raw["trace"]["decisions"]}
        require(len(estimates)==1,"changed release plan")
        estimate, full = estimates.pop()
        measured = max(t[2] for t in series)
        require(estimate <= meta["pool"] < full and
                max(t[1] for t in series) <= summary["native_demand_peak"] <= full and
                measured == summary["kv_active_blocks_peak"] <= meta["pool"],
                "release demand or physical capacity")
        summary.update(release_estimate=estimate, release_full_demand=full,
                       release_excess=max(0,measured-estimate))
    elif strategy != "baseline" and summary.get("route") not in ("clustered", "unique", "room"):
        require(summary["admission_reserved_peak"] <= meta["pool"] and
                max(t[1] for t in series) <= meta["pool"], "overcommit")
    requests = []
    by_seed = {r["seed"]: r for r in done}
    for r in rows:
        d = by_seed[r["seed"]]
        final = r["turn"] == spec.turns
        score, relative = scores.get(r["trajectory"], (None, None)) if final else (None, None)
        requests.append(dict(window=raw["window"], **r, reward=score, relative_reward=relative,
                             **{k: d[k] for k in ("prefill", "decode", "replay", "replay_prefill",
                                                  "preemptions", "released", "resume_cached")}))
    return summary, series, requests


def decode(raw, plan, tokenizer):
    outputs = {(r["trajectory"], r["turn"]): r["output_ids"] for r in raw["tokens"]}
    answers = {}
    for p in plan:
        ids = outputs[p["id"], len(p["budgets"])]
        answers[p["id"]] = dict(hash=digest(ids), text=tokenizer.decode(ids, skip_special_tokens=True))
    return answers


def rebuild(folder, *, write=False, model_dir=None):
    meta = json.loads((folder/"manifest.json").read_text(encoding="utf-8"))
    plans = load(folder/"plans.json.gz")
    require(meta["plans_hash"] == digest(plans), "modified input plan")
    require(meta["service_model"] == MODELS[meta["model"]][0] and
            meta["model_revision"] == MODELS[meta["model"]][1], "model identity")
    wanted = list(windows(meta))
    require({name+".json.gz" for *_, name in wanted} ==
            {p.name for p in (folder/"raw").glob("*.json.gz")}, "extra or missing windows")
    tokenizer = None
    if model_dir:
        from tokenizers import Tokenizer
        tokenizer = Tokenizer.from_file(str(model_dir/"tokenizer.json"))
        if not write:
            args = argparse.Namespace(model_dir=model_dir, seed=meta["seed"])
            require(digest(freeze(args, meta["cases"])) == meta["plans_hash"],
                    "frozen tasks differ from source data and native tokenizer")
    for case in meta["cases"]:
        verify_plan(case, plans[case["name"]], meta["seed"])
    answers_file = folder/"answers.json.gz"
    answers = {} if write else load(answers_file)
    seen, timelines, summaries, requests = set(), {}, [], []
    for case, repeat, strategy, name in wanted:
        path = folder/"raw"/(name+".json.gz")
        raw = load(path)
        plan = plans[case["name"]]
        require((raw["window"], raw["repeat"], raw["strategy"]) == (name, repeat, strategy)
                and raw["plan_hash"] == digest(plan) and raw["cache_salt"] not in seen,
                "plan, run namespace or strategy mismatch")
        seen.add(raw["cache_salt"])
        if tokenizer:
            if case["kind"] == "feedback":
                realized_plan(raw, plan, tokenizer)
            decoded = decode(raw, plan, tokenizer)
            if write:
                answers[name] = decoded
            else:
                require(answers[name] == decoded, "decoded text differs")
        try:
            row, timelines[name], calls = analyze(meta, case, plan, raw, answers[name])
        except (ValueError, KeyError, TypeError) as exc:
            raise ValueError(f"{path}: {exc}") from exc
        row["raw_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
        summaries.append(row)
        requests.extend(calls)
    if write:
        save(answers_file, answers)
        save(folder/"timeline.json.gz", timelines)
        csv_file(folder/"requests.csv", requests)
        json_file(folder/"summary.json", summaries)
    else:
        require(timelines == load(folder/"timeline.json.gz"), "timeline modified")
        require(summaries == json.loads((folder/"summary.json").read_text(encoding="utf-8")),
                "summary differs from raw data")
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            regenerated = Path(tmp)/"requests.csv"
            csv_file(regenerated, requests)
            require(regenerated.read_bytes() == (folder/"requests.csv").read_bytes(),
                    "request table differs from raw data")
    return len(summaries), len(requests), sum(r["output_tokens"] for r in summaries)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sources", type=Path, nargs="+")
    parser.add_argument("--write", action="store_true", help="first build from fresh captures")
    parser.add_argument("--decode", action="store_true", help="verify with local model tokenizer")
    args = parser.parse_args()
    for folder in args.sources:
        model_dir = None
        if args.write or args.decode:
            model_dir = HOME/"models"/json.loads((folder/"manifest.json").read_text())["service_model"]
        print(folder, rebuild(folder, write=args.write, model_dir=model_dir), flush=True)


if __name__ == "__main__":
    main()
