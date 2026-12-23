"""Audit matched baseline, KV and span trials and compare them offline."""

from __future__ import annotations

import argparse
import math
from collections import defaultdict
from html import escape
from pathlib import Path
from statistics import median

from .bench import csv_file
from .check import _csv, _json, check_run
from .compare import GROUP, METRICS, _fmt, _pair, _require, _table, _validate
from .workloads import Scenario


ARMS = ("baseline", "kv", "span")
LABELS = {"baseline": "原始基线", "kv": "当前准入", "span": "改进调度"}
CONTRASTS = (("span", "baseline"), ("span", "kv"), ("kv", "baseline"))
KEYS = (*GROUP, "seed", "kv_blocks_usable", "concurrency", "turns", "requests",
        "input_tokens", "output_tokens", "plan_sha256")
MEASURES = (*METRICS, "kv_active_blocks_peak", "inflight_peak", "longest_queue_ms",
            "short_ready_ms", "tail_ms")


def _timeline(calls):
    """Use actual start/end events, counting simultaneous ends before starts."""
    budgets = defaultdict(int)
    finishes = defaultdict(float)
    first_wait = {}
    events = []
    for call in calls:
        budget = int(call["budget"])
        _require(budget == int(call["output_tokens"]) > 0, "per-request budget mismatch")
        trajectory = call["trajectory"]
        budgets[trajectory] += budget
        finishes[trajectory] = max(finishes[trajectory], float(call["end_s"]))
        if int(call["turn"]) == 1:
            first_wait[trajectory] = float(call["client_queue_ms"])
        events.extend(((float(call["start_s"]), 1), (float(call["end_s"]), -1)))
    live = peak = 0
    for _, change in sorted(events):
        live += change
        peak = max(peak, live)
    longest = max(budgets.values())
    shortest = min(int(c["budget"]) for c in calls)
    ends = sorted(finishes.values())
    return {
        "inflight_peak": peak,
        "tail_ms": (ends[-1] - ends[-2]) * 1000 if len(ends) > 1 else None,
        "longest_queue_ms": median(first_wait[k] for k, n in budgets.items() if n == longest),
        "short_ready_ms": median(float(c["ready_latency_ms"]) for c in calls
                                 if int(c["budget"]) == shortest),
    }


def _triple(root, meta, rows, spec, salts):
    by_arm = {r["strategy"]: r for r in rows}
    spans = {}
    _require(set(by_arm) == set(ARMS), "missing or duplicate strategy")
    for r in rows:
        _validate(r, spec, meta["apc"])
        _require(r["cache_salt"] and r["cache_salt"] not in salts, "reused window (cache_salt)")
        salts.add(r["cache_salt"])
        calls = _csv(root / r["folder"] / "requests.csv")
        r.update(_timeline(calls))
        if spec.turns == 1 and len(calls) <= 16:
            spans[r["strategy"]] = sorted(
                (c["trajectory"], int(c["budget"]), float(c["start_s"]), float(c["end_s"]))
                for c in calls)

    # Reuse all two-arm checks, especially model flags, KV geometry and plan identity.
    ref = _pair(root, meta, by_arm["baseline"], by_arm["kv"])
    _pair(root, meta, by_arm["baseline"], by_arm["span"])
    result = {key: ref[key] for key in ("run", "repeat", *KEYS)}
    result["order"] = "/".join(r["strategy"] for r in rows)
    result["_spans"] = spans
    for arm in ARMS:
        result[arm + "_warnings"] = by_arm[arm].get("warnings", [])
        for key in MEASURES:
            result[arm + "_" + key] = by_arm[arm].get(key)
    for arm, other in CONTRASTS:
        ratio = by_arm[arm]["output_tokens_s"] / by_arm[other]["output_tokens_s"]
        _require(math.isfinite(ratio), "invalid throughput ratio")
        result[f"{arm}_vs_{other}_pct"] = 100 * (ratio - 1)
    return result


def _load(root, settings, salts):
    meta = _json(root / "manifest.json")
    _require(meta["strategy"] == "triple" and meta["apc"] in ("on", "off"),
             "triple strategy with a single APC setting required")
    _require(meta["fixed_length"] is True, "fixed output budgets required")
    specs = {s["name"]: Scenario(**s) for s in meta["scenarios"]}
    _require(specs and len(specs) == len(meta["scenarios"]), "missing or duplicate scenario")
    # Validate raw token streams, request timelines, counters and scheduler logs before
    # computing any relative effects. A partially failed run must not lose a slow arm.
    check_run(root)
    rows = _json(root / "summary.json")
    remaining = {(name, rep) for name in specs for rep in range(1, meta["repetitions"] + 1)}
    _require(remaining and len(rows) == len(remaining) * 3, "incomplete run")
    results = []
    for i in range(0, len(rows), 3):
        group = rows[i:i + 3]
        name, rep = group[0]["scenario"], group[0]["repeat"]
        _require((name, rep) in remaining and
                 all((r["scenario"], r["repeat"]) == (name, rep) for r in group),
                 f"{name} #{rep}: interleaved or duplicate triple")
        remaining.remove((name, rep))
        triple = _triple(root, meta, group, specs[name], salts)
        key = tuple(triple[k] for k in GROUP)
        server = meta["servers"][group[0]["variant"]]
        config = (specs[name], tuple(triple[k] for k in KEYS),
                  meta.get("model_revision"), meta.get("temperature"), meta.get("top_p"),
                  meta.get("hardware", {}).get("gpu_name"), meta.get("packages"),
                  meta.get("warmup_requests"), meta.get("sample_interval_s"),
                  server.get("version"), server.get("flags"), server.get("scheduler_probe"))
        _require(settings.setdefault(key, config) == config,
                 f"{name} #{rep}: incompatible plans or settings across repeats")
        results.append(triple)
    return results


def _aggregate(triples):
    grouped = defaultdict(list)
    for row in triples:
        grouped[tuple(row[k] for k in GROUP)].append(row)
    for rows in grouped.values():
        result = {key: rows[0][key] for key in KEYS}
        result["n"] = len(rows)
        result["warned_triples"] = sum(any(r[a + "_warnings"] for a in ARMS) for r in rows)
        orders = [r["order"].split("/") for r in rows]
        for arm in ARMS:
            for i in range(3):
                result[f"{arm}_{i + 1}"] = sum(order[i] == arm for order in orders)
            for key in MEASURES:
                col = arm + "_" + key
                values = [r[col] for r in rows]
                result[col] = None if None in values else median(values)
                if key in ("preemptions", "rescheduled_tokens", "scheduled_tokens"):
                    result[col + "_sum"] = None if None in values else sum(values)
        result["balanced"] = all(result[f"{a}_{i}"] * 3 == len(rows)
                                 for a in ARMS for i in (1, 2, 3))
        for arm, other in CONTRASTS:
            prefix = f"{arm}_vs_{other}"
            values = [r[prefix + "_pct"] for r in rows]
            result[prefix + "_pct"] = median(values)
            result[prefix + "_pct_min"] = min(values)
            result[prefix + "_pct_max"] = max(values)
            # The minimum leave-one-out median drops the highest observation.
            # The maximum drops the lowest. Keep even the slowest run in the main estimate.
            ordered = sorted(values)
            result[prefix + "_loo_min"] = median(ordered[:-1]) if len(ordered) > 1 else None
            result[prefix + "_loo_max"] = median(ordered[1:]) if len(ordered) > 1 else None
            result[prefix + "_wins"] = sum(x > 0 for x in values)
            result[prefix + "_ties"] = values.count(0)
        yield result


def _markdown(groups):
    lines = ["# 三种调度策略的同轮对照", "",
             "每次重复中，三种策略共用相同的输入计划和输出预算。"
             "每项指标按窗口取中位数，累计列按窗口求和。横线表示不适用或缺测。", "",
             "长轨迹等待取生成预算总和最长的轨迹在首轮发出前的排队时间，并列时取中位数。"
             "短请求时延取预算最短的请求从就绪到完成的时延中位数，包含排队。"
             "在途峰值按客户端请求起止事件计算。尾段为最后两条轨迹的完成时间差。", "",
             "吞吐变化先在同一组三次测量中按前者除以后者再减一，换算为百分比，再跨组取中位数。"
             "范围为观测到的最小值至最大值，胜场统计吞吐严格更高的组数。"
             "留一范围表示每次去掉一整组后重算中位数所得的最小值和最大值，反映结果对单组数据的敏感度。", "",
             "原始结果见 [逐组数据](triples.csv) 和 [分组汇总](aggregate.csv)。"
             "逐组数据保留执行顺序及各策略的采集警告。", ""]
    for g in groups:
        lines.extend([f"## {escape(g['model'])} · {g['scenario']}", "",
                      f"{g['n']} 组，前缀缓存{'开启' if g['apc'] == 'on' else '关闭'}，"
                      f"KV 预算 {g['kv_mib']:g} MiB，并发上限 {g['concurrency']}。"
                      f"每个窗口 {g['requests']} 个请求，输出 {g['output_tokens']:,} 个 token。", ""])
        _table(lines, ["策略", "吞吐 token/s", "整批 s", "在途峰值", "长轨迹等待 ms",
                       "短请求时延 ms", "尾段 ms", "就绪 P95 ms"],
               ([LABELS[a], _fmt(g[a + "_output_tokens_s"]), _fmt(g[a + "_makespan_s"], 1, 3),
                 _fmt(g[a + "_inflight_peak"], 1, 1), _fmt(g[a + "_longest_queue_ms"]),
                 _fmt(g[a + "_short_ready_ms"]), _fmt(g[a + "_tail_ms"]),
                 _fmt(g[a + "_ready_latency_ms_p95"])]
                for a in ARMS))
        _table(lines, ["策略", "活跃 KV 峰值 %", "抢占累计", "重调 token 累计", "总调度 token 累计",
                       "排在第 1 / 2 / 3 位的次数"],
               ([LABELS[a], _fmt(g[a + "_kv_active_ratio_peak"], 100, 1),
                 *(_fmt(g[f"{a}_{k}_sum"], 1, 0) for k in
                   ("preemptions", "rescheduled_tokens", "scheduled_tokens")),
                 " / ".join(str(g[f"{a}_{i}"]) for i in (1, 2, 3))] for a in ARMS))
        _table(lines, ["吞吐对照", "变化中位数", "最小值", "最大值", "留一范围", "胜场 / 组数"],
               ([f"{LABELS[a]} 相对 {LABELS[b]}",
                 *(f"{g[f'{a}_vs_{b}_pct{s}']:+.2f}%" for s in ("", "_min", "_max")),
                 " 至 ".join(f"{g[f'{a}_vs_{b}_loo_{s}']:+.2f}%" for s in ("min", "max"))
                 if g["n"] > 1 else "—",
                 f"{g[f'{a}_vs_{b}_wins']} / {g['n']}"] for a, b in CONTRASTS))
        lines.extend([f"三个执行位置的次数{'均衡' if g['balanced'] else '不均衡'}。"
                      f"有 {g['warned_triples']} 组包含采集警告。", ""])
    return "\n".join(lines)


def compare(paths: list[Path], out: Path):
    triples, settings, salts = [], {}, set()
    for path in paths:
        try:
            triples.extend(_load(path, settings, salts))
        except (ValueError, KeyError, IndexError, TypeError, OSError) as exc:
            raise ValueError(f"{path}: {exc}") from exc
    _require(triples, "no triples")
    # Only the offline view needs individual request start/finish events.
    view_rows = triples
    triples = [{key: v for key, v in row.items() if key != "_spans"} for row in view_rows]
    groups = list(_aggregate(triples))
    from .tri_view import build_view
    out.mkdir(parents=True, exist_ok=True)
    csv_file(out / "triples.csv", triples)
    csv_file(out / "aggregate.csv", groups)
    (out / "tables.md").write_text(_markdown(groups), encoding="utf-8", newline="\n")
    build_view(out, paths, view_rows, groups)
    return triples, groups


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path, nargs="+")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    try:
        triples, groups = compare(args.runs, args.out)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    print(f"{len(triples)} triples, {len(groups)} groups -> {args.out}")


if __name__ == "__main__":
    main()
