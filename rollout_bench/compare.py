"""Compare paired baseline/KV runs offline from manifest.json and summary.json."""

from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from html import escape
from pathlib import Path
from statistics import median

from .bench import csv_file
from .overview import build_overview
from .telemetry import cache_accounting
from .workloads import Scenario


STRATEGIES = ("baseline", "kv")
GROUP = ("model", "apc", "kv_mib", "scenario")
METRICS = (
    "output_tokens_s", "makespan_s", "ttft_ms_p95", "tpot_ms_p50",
    "latency_ms_p95", "client_queue_ms_p95", "ready_latency_ms_p95", "trajectory_ms_p95",
    "kv_active_mib_peak", "kv_active_ratio_peak", "kv_usage_peak",
    "gpu_memory_used_mib_peak", "preemptions", "scheduled_tokens", "rescheduled_tokens",
    "rescheduled_ratio", "prefix_hits_tokens", "prefix_queries_tokens", "prefix_hit_rate",
    "history_refill_tokens", "admission_deferrals", "admission_backfills",
    "request_reuse_rate", "extra_lookup_tokens", "client_cached_tokens",
)


def _require(ok, reason):
    if not ok:
        raise ValueError(reason)


def _validate(row: dict, spec: Scenario, apc: str) -> None:
    n = spec.groups * spec.samples_per_prompt
    calls = n * spec.turns
    pattern = spec.output_tokens
    budget = sum(pattern[(i + t) % len(pattern)] for i in range(n) for t in range(spec.turns))
    _require(row["variant"] == f"apc-{apc}-{row['strategy']}", "variant/strategy mismatch")
    _require(row.get("prefix_caching_enabled") in (None, apc == "on"), "APC mismatch")
    _require(row["concurrency"] == spec.concurrency and row["turns"] == spec.turns,
             "workload mismatch")
    _require(row["completed_trajectories"] == row["planned_trajectories"] == n and
             row["requests"] == row["planned_requests"] == row["successful_requests"] == calls
             and row["failed_requests"] == row["skipped_requests"] == 0, "incomplete window")
    _require(row["output_tokens"] == budget, "generation budget mismatch")
    _require(row["makespan_s"] > 0 and math.isclose(row["output_tokens_s"], budget / row["makespan_s"]),
             "throughput mismatch")
    _require(row["ready_latency_ms_p95"] >= row["latency_ms_p95"], "invalid ready latency")
    _require(row.get("schedule_balance_error") in (None, 0), "scheduler accounting mismatch")
    hits, queries = row.get("prefix_hits_tokens"), row.get("prefix_queries_tokens")
    if hits is not None and queries is not None:
        match = (queries > 0 and math.isclose(hits / queries, row["prefix_hit_rate"])
                 or queries == hits == 0 and row.get("prefix_hit_rate") is None)
        _require(match, "prefix hit rate mismatch")
    for key, value in cache_accounting(row).items():
        _require(row.setdefault(key, value) == value, f"inconsistent {key}")
    for left, right in (("generation_tokens", "output_tokens"), ("prompt_tokens", "input_tokens"),
                        ("preemptions", "scheduler_preemptions")):
        if row.get(left) is not None and row.get(right) is not None:
            _require(row[left] == row[right], f"{left} differs from {right}")
    for key in METRICS:
        value = row.get(key)
        if value is not None:
            _require(math.isfinite(value) and value >= 0, f"invalid {key}")
            if key in ("prefix_hit_rate", "kv_active_ratio_peak", "kv_usage_peak", "rescheduled_ratio"):
                _require(value <= 1, f"invalid {key}")


def _pair(root, meta, a, b):
    for key in ("plan_sha256", "input_tokens", "output_tokens", "kv_blocks_total", "kv_blocks_usable",
                "kv_block_bytes", "kv_budget_bytes"):
        _require(a.get(key) == b.get(key), f"paired {key} mismatch")
    _require(a["plan_sha256"], "missing plan hash")
    if a.get("kv_budget_bytes") is not None:
        _require(a["kv_budget_bytes"] == meta["kv_mib"] * 2**20, "KV budget mismatch")
    servers = [meta["servers"][r["variant"]] for r in (a, b)]
    for key in ("model", "version", "max_context", "gpu", "scheduler_probe", "flags"):
        _require(servers[0].get(key) == servers[1].get(key), f"server {key} mismatch")
    ratio = b["output_tokens_s"] / a["output_tokens_s"]
    pair = {
        "run": root.name, "model": servers[0]["model"], "apc": meta["apc"], "kv_mib": meta["kv_mib"],
        "kv_blocks_usable": a.get("kv_blocks_usable"), "seed": meta["seed"],
        **{k: a[k] for k in ("scenario", "concurrency", "turns", "repeat",
            "plan_sha256", "requests", "input_tokens", "output_tokens")},
        "throughput_ratio": ratio, "throughput_change_pct": (ratio - 1) * 100,
        "baseline_warnings": a.get("warnings", []), "kv_warnings": b.get("warnings", []),
    }
    for key in METRICS:
        x, y = a.get(key), b.get(key)
        pair["baseline_" + key], pair["kv_" + key] = x, y
        pair["delta_" + key] = None if x is None or y is None else y - x
    return pair


def _load(root, settings, salts):
    meta = json.loads((root / "manifest.json").read_text(encoding="utf-8-sig"))
    rows = json.loads((root / "summary.json").read_text(encoding="utf-8-sig"))
    _require(meta["fixed_length"] is True, "paired comparison requires fixed generation lengths")
    _require(meta["apc"] in ("on", "off"), "one APC setting per run is required")
    specs = [Scenario(**s) for s in meta["scenarios"]]
    _require(len({s.name for s in specs}) == len(specs), "duplicate scenario")
    indexed = {(r["scenario"], r["repeat"], r["strategy"]): r for r in rows}
    _require(rows and len(indexed) == len(rows), "empty or duplicate measurement")
    first = {}
    for row in rows:
        first.setdefault((row["scenario"], row["repeat"]), row["strategy"])
    pairs = []
    for spec in specs:
        for rep in range(1, meta["repetitions"] + 1):
            try:
                a, b = [indexed.pop((spec.name, rep, strategy)) for strategy in STRATEGIES]
                for row in (a, b):
                    _validate(row, spec, meta["apc"])
                    _require(row["cache_salt"] not in salts, "reused window (cache_salt)")
                    salts.add(row["cache_salt"])
                pair = _pair(root, meta, a, b)
                pair["first_strategy"] = first[spec.name, rep]
                key = tuple(pair[k] for k in GROUP)
                server = meta["servers"][a["variant"]]
                reference = (spec, pair["plan_sha256"], pair["input_tokens"], pair["seed"],
                             pair["kv_blocks_usable"], meta.get("model_revision"), meta.get("temperature"),
                             meta.get("top_p"), meta.get("hardware", {}).get("gpu_name"),
                             server.get("version"), server.get("flags"))
                _require(settings.setdefault(key, reference) == reference,
                         "incompatible plans or settings across repeats")
                pairs.append(pair)
            except (KeyError, TypeError, ValueError) as exc:
                raise ValueError(f"{spec.name} #{rep}: {exc}") from exc
    _require(not indexed, "unexpected scenario, repetition or strategy")
    return pairs


def _aggregate(pairs):
    groups = defaultdict(list)
    for pair in pairs:
        groups[tuple(pair[k] for k in GROUP)].append(pair)
    for group in groups.values():
        ratios = [p["throughput_ratio"] for p in group]
        record = {key: group[0][key] for key in (*GROUP, "seed", "kv_blocks_usable", "concurrency", "turns",
                  "requests", "input_tokens", "output_tokens", "plan_sha256")}
        record.update(pairs=len(group), kv_wins=sum(x > 1 for x in ratios), ties=ratios.count(1),
                      baseline_first=sum(p["first_strategy"] == "baseline" for p in group),
                      throughput_ratio=median(ratios), throughput_change_pct=(median(ratios) - 1) * 100,
                      throughput_ratio_min=min(ratios), throughput_ratio_max=max(ratios),
                      warned_pairs=sum(bool(p["baseline_warnings"] or p["kv_warnings"]) for p in group))
        for key in METRICS:
            for prefix in ("baseline_", "kv_", "delta_"):
                column = prefix + key
                values = [pair[column] for pair in group]
                record[column] = None if None in values else median(values)
        yield record


def _fmt(value, scale=1, decimals=2, signed=False):
    if value is None:
        return "—"
    return format(value * scale, f"{'+' if signed else ''},.{decimals}f")


def _both(row, key, scale=1, decimals=2):
    values = [_fmt(row[s + "_" + key], scale, decimals) for s in STRATEGIES]
    return "—" if values == ["—", "—"] else " → ".join(values)


def _table(lines, headings, data):
    lines.extend(["| " + " | ".join(headings) + " |", "|:---|" + "---:|" * (len(headings) - 1)])
    lines.extend("| " + " | ".join(map(str, row)) + " |" for row in data)
    lines.append("")


def _markdown(records):
    lines = ["# Rollout 策略对照实验附表", "",
             "箭头左侧为基线，右侧为 KV 准入策略。每对使用同一模型、输入计划、并发上限和固定输出预算。",
             "各指标取重复测量的中位数。比值、差值先在每对内计算，再取中位数。差值为 KV 策略减基线。",
             "吞吐比为 KV 策略除以基线，范围为观测最小至最大值。胜场仅统计比值大于 1 的配对，未作显著性检验。",
             "横线表示该项不适用或存在缺测。原始配对和未舍入数据见 `pairs.csv` 与 `aggregate.csv`。", ""]
    sections = defaultdict(list)
    for r in records:
        sections[(r["model"], r["apc"], r["kv_mib"])].append(r)
    for (model, apc, budget), rows in sections.items():
        blocks = rows[0]["kv_blocks_usable"]
        capacity = f" · {blocks} 个可用块" if blocks else ""
        lines.extend([f"## {escape(model)} · 前缀缓存{'开' if apc == 'on' else '关'} · KV 预算 {budget:g} MiB{capacity}",
                      "", "### 整轮完成时间与输出吞吐", ""])
        _table(lines, ["场景", "并发", "输出 token", "token/s", "整轮 s", "吞吐比", "比值范围", "胜场/配对"],
               ([r["scenario"], r["concurrency"], r["output_tokens"], _both(r, "output_tokens_s"),
                 _both(r, "makespan_s", 1, 3), f"{r['throughput_ratio']:.3f}×",
                 f"{r['throughput_ratio_min']:.3f}–{r['throughput_ratio_max']:.3f}",
                 f"{r['kv_wins']}/{r['pairs']}"] for r in rows))
        lines.extend(["### 请求与轨迹时延", "",
                      "单位为毫秒。请求时延从发出算起，就绪时延还包含客户端准入等待。轨迹从首次请求发出到最后一轮结束。", ""])
        _table(lines, ["场景", "首 token P95", "请求 P95", "就绪 P95", "轨迹 P95"],
               ([r["scenario"], *(_both(r, k, 1, 1) for k in ("ttft_ms_p95", "latency_ms_p95",
                 "ready_latency_ms_p95", "trajectory_ms_p95"))] for r in rows))
        lines.extend(["### 缓存与重算", "",
                      "活跃峰值按调度步统计。重算为抢占恢复后重复调度的 token 数，历史补算为多轮历史中未命中的 token 数。", ""])
        _table(lines, ["场景", "活跃峰值 MiB", "活跃峰值 %", "查询命中 %", "请求复用 %", "抢占次数", "重算 token", "历史补算 token"],
               ([r["scenario"], _both(r, "kv_active_mib_peak"), _both(r, "kv_active_ratio_peak", 100, 1),
                 _both(r, "prefix_hit_rate", 100, 1), _both(r, "request_reuse_rate", 100, 1), _both(r, "preemptions", 1, 1),
                 _both(r, "rescheduled_tokens", 1, 1), _both(r, "history_refill_tokens", 1, 1)] for r in rows))
        lines.extend(["### 配对变化与准入行为", "",
                      "末列的推迟指没有就绪请求能放入剩余预算的决策次数，回填指跳过队首并接纳后续请求的次数。", ""])
        _table(lines, ["场景", "整轮 Δs", "就绪 P95 Δms", "活跃峰值 ΔMiB", "命中 Δ百分点",
                       "抢占 Δ次数", "重算 Δtoken", "推迟 / 回填"],
               ([r["scenario"], _fmt(r["delta_makespan_s"], 1, 3, True),
                 _fmt(r["delta_ready_latency_ms_p95"], 1, 1, True),
                 _fmt(r["delta_kv_active_mib_peak"], 1, 2, True), _fmt(r["delta_prefix_hit_rate"], 100, 1, True),
                 _fmt(r["delta_preemptions"], 1, 1, True), _fmt(r["delta_rescheduled_tokens"], 1, 1, True),
                 " / ".join(_fmt(r["kv_admission_" + k], 1, 1) for k in ("deferrals", "backfills"))] for r in rows))
        warned = sum(r["warned_pairs"] for r in rows)
        if warned:
            lines.extend([f"本组有 {warned} 对包含采集警告，详见 `pairs.csv` 的 `baseline_warnings` 和 `kv_warnings` 列。", ""])
    return "\n".join(lines)


def compare(paths: list[Path], out: Path):
    settings, salts, pairs = {}, set(), []
    for path in paths:
        try:
            pairs.extend(_load(path, settings, salts))
        except (ValueError, KeyError, TypeError, OSError) as exc:
            raise ValueError(f"{path}: {exc}") from exc
    _require(pairs, "no pairs")
    records = list(_aggregate(pairs))
    markdown = _markdown(records)
    out.mkdir(parents=True, exist_ok=True)
    csv_file(out / "pairs.csv", pairs)
    csv_file(out / "aggregate.csv", records)
    (out / "tables.md").write_text(markdown, encoding="utf-8", newline="\n")
    build_overview(out, paths, pairs, records)
    return pairs, records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path, nargs="+")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    try:
        pairs, records = compare(args.runs, args.out)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    print(f"{len(pairs)} pairs, {len(records)} groups -> {args.out}")


if __name__ == "__main__":
    main()
