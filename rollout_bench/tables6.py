"""Paired inference for the pre-registered round-six formal windows only.

Each draw resamples whole repeats, with the same indices for both count
metrics. Unidentified ratios and their intervals stay blank, even for 0/0.
Raw pairs are never removed from the primary statistics.
"""
from __future__ import annotations

from collections import Counter
from functools import lru_cache
from itertools import product
import json
from math import isfinite
from pathlib import Path
from random import Random
from statistics import median

from .analysis5 import SPEED, split, summary
from .round3_audit import require
from .runner import percentile

CONFIG = Path(__file__).resolve().parents[1] / "configs" / "round6_campaign.json"
PRE = "scheduler_preemptions"
REPLAY = "rescheduled_tokens"
COUNTS = (PRE, REPLAY)
NATURAL = ("first_p95", "first_queue_p95", "second_p95", "history_miss",
           "history_refill_tokens", "block_replaced_miss_tokens", "block_tail_miss_tokens",
           "block_resident_miss_tokens", "ready_latency_ms_p95", *COUNTS)
FIXED = (SPEED, "scheduled_tokens", "prefill", "steps", "group_span_ms", "ttft_ms_p95",
         "client_ms", "client_queue_ms_p95", "latency_ms_p95", "max_bypass",
         "kv_active_blocks_peak", "output_per_step", "shortest_p95")
HIGH = (SPEED, "output_per_step")
KEY = ("job", "scenario", "reference")


@lru_cache(maxsize=24)
def _draws(n):
    if n <= 4:
        return tuple(product(range(n), repeat=n))
    rng = Random(61071)
    return tuple(tuple(rng.choices(range(n), k=n)) for _ in range(5000))


@lru_cache(maxsize=24)
def _middle(n):
    # Sort the draws once by rank, then look up the two middle order
    # statistics of each resample of the sorted observations.
    return tuple((idx[(n-1)//2], idx[n//2]) for idx in map(sorted, _draws(n)))


def _interval(dist, omitted):
    if not omitted or None in dist or None in omitted:
        return dict(low=None, high=None, loo_min=None, loo_max=None)
    return dict(low=percentile(dist, .025), high=percentile(dist, .975),
                loo_min=min(omitted), loo_max=max(omitted))


def uncertainty(values):
    """Percentile interval and leave-one-out range for a paired median."""
    n = len(values)
    if n < 2 or None in values:
        return _interval([], [])
    ordered = sorted(values)
    dist = [(ordered[i]+ordered[j])/2 for i, j in _middle(n)]
    omitted = [median(ordered[:k]+ordered[k+1:]) for k in range(n)]
    return _interval(dist, omitted)


def _totals(groups):
    """One group for a count ratio, two aligned groups for the 20% OR gate."""
    n = len(groups[0])
    require(all([x["repeat"] for x in g] == [x["repeat"] for x in groups[0]]
                for g in groups), "unpaired count endpoints")

    def ratio(indices):
        ratios = []
        for group in groups:
            den = sum(group[i]["control"] for i in indices)
            if den:
                ratios.append(sum(group[i]["tide"] for i in indices)/den)
        return min(ratios, default=None)

    point = ratio(range(n))
    if n < 2 or point is None:
        return point, _interval([], [])
    dist = [ratio(ids) for ids in _draws(n)]
    omitted = [ratio([i for i in range(n) if i != k]) for k in range(n)]
    return point, _interval(dist, omitted)


def _check(rows, design):
    expected = {(j["name"], case, k, arm): j["model"] for j in design["jobs"]
                for b in j["blocks"] for case in b["cases"] for arm in b["arms"]
                for k in range(j["first"], j["first"]+j["repeats"])}
    keys = [(r["job"], r["scenario"], r["repeat"], r["strategy"]) for r in rows]
    require(len(keys) == len(expected) and set(keys) == expected.keys(),
            "formal matrix is incomplete, duplicated or contains foreign windows")
    for key, r in zip(keys, rows):
        require(r["model"] == expected[key] and r.get("role", "test") == "test" and
                r["requests"] == r["successful_requests"] == r["planned_requests"] and
                r["completed_trajectories"] == r["planned_trajectories"] and
                r["length"]+r["stop_at_cap"] <= r["requests"], "wrong sample or role")
        require(r["flag"] in (0, 1) and (r["flag"] or
                r["memory_stall"] <= design["controls"]["max_stall"]), "missing device flag")
        speed = r.get("ref_speed")
        require((speed is None and r["flag"]) or
                (speed is not None and isfinite(speed) and speed > 0), "invalid reference speed")
        if r["fixed"]:
            require(r["length"] == r["requests"] and r["budget_tokens"] == r["output_tokens"],
                    "fixed work changed")


def _enrich(r):
    bands = sorted(int(k[4:]) for k, v in r.items()
                   if k.startswith("p95_") and k[4:].isdigit() and v is not None)
    require(bands and r["steps"] > 0, "missing budget band or no engine steps")
    return dict(r, output_per_step=r["output_tokens"]/r["steps"],
                shortest_budget=bands[0], shortest_p95=r[f"p95_{bands[0]}"])


def _sum_map(group, field):
    counts = Counter()
    for r in group:
        counts.update(r.get(field) or {})
    return dict(sorted(counts.items()))


def _summary(rows, bands):
    groups = split(rows, ["job", "scenario", "strategy"])
    result = summary(rows)
    for row in result:
        g = groups[row["job"], row["scenario"], row["strategy"]]
        if not row["fixed"]:
            row.pop(SPEED, None)
        for name in (*bands, "output_per_step", "shortest_p95", "latency_ms_p95",
                     "block_resident_miss_tokens", "process_mib"):
            vals = [r[name] for r in g if r.get(name) is not None]
            if vals:
                row[name] = median(vals)
        row.update(shortest_budget=g[0]["shortest_budget"],
                   launches=len({r["launch"] for r in g}), flagged=sum(r["flag"] for r in g),
                   max_bypassed=max(r["max_bypass"] for r in g),
                   routes=dict(sorted(Counter(r["route6"] or "-" for r in g).items())),
                   reasons=_sum_map(g, "reason6"), sum_release6=sum(r["release6"] for r in g),
                   sum_cold6=sum(r["cold6"] for r in g))
    return result


def _pairs(rows, bands):
    pairs, comparisons = [], {}
    for (job, case, repeat), group in split(rows, ["job", "scenario", "repeat"]).items():
        arms = {r["strategy"]: r for r in group}
        require(len(arms) == len(group) and "tide" in arms, "duplicate or missing candidate")
        new = arms.pop("tide")
        for ref, ctl in arms.items():
            require(all(ctl[k] == new[k] for k in ("model", "plan_hash", "fixed", "requests",
                    "budget_tokens", "pool", "apc", "shortest_budget")), "unmatched pair")
            if new["fixed"]:
                require(ctl["input_tokens"] == new["input_tokens"], "changed input")
            comparisons.setdefault((job, case, ref), []).append((new, ctl))
            metrics = NATURAL+FIXED+bands if new["fixed"] else NATURAL
            for m in metrics:
                a, b = new.get(m), ctl.get(m)
                require((a is None) == (b is None), "metric missing in one arm: "+m)
                if a is None:
                    continue
                require(isfinite(a) and isfinite(b), "nonfinite "+m)
                ratio = a/b if b else None
                adj = None
                if m == SPEED and new.get("ref_speed") and ctl.get("ref_speed"):
                    adj = ratio * ctl["ref_speed"]/new["ref_speed"]
                pairs.append(dict(job=job, scenario=case, repeat=repeat, reference=ref,
                                  launch=new["launch"], control_launch=ctl["launch"],
                                  metric=m, fixed=new["fixed"], tide=a, control=b, delta=a-b,
                                  ratio=ratio, flagged=bool(ctl["flag"] or new["flag"]),
                                  adjusted_ratio=adj))
    return pairs, comparisons


def _effects(pairs):
    effects, sensitivity = [], []
    by_metric = split(pairs, [*KEY, "metric"])
    for (job, case, ref, m), group in by_metric.items():
        vals = [r["ratio"] for r in group]
        clean = [r["ratio"] for r in group if not r["flagged"]]
        adjusted = [r["adjusted_ratio"] for r in group if r["adjusted_ratio"] is not None]
        benefit = 1 if m in HIGH else -1
        worst = None if None in vals else min(group, key=lambda r: benefit*r["ratio"])
        common = dict(job=job, scenario=case, reference=ref, metric=m, n=len(group),
                      flagged=len(group)-len(clean), clean_n=len(clean),
                      paired_median=median(vals) if None not in vals else None,
                      clean_median=median(clean) if clean and None not in clean else None,
                      adjusted_n=len(adjusted), adjusted_median=median(adjusted) if adjusted else None,
                      **uncertainty(vals))
        effects.append(dict(common, wins=sum(r["delta"]*benefit > 0 for r in group),
                            ties=sum(r["delta"] == 0 for r in group),
                            worst=worst and worst["ratio"], worst_repeat=worst and worst["repeat"],
                            tide_sum=sum(r["tide"] for r in group),
                            reference_sum=sum(r["control"] for r in group),
                            added_with_zero_control=sum(r["tide"] for r in group if not r["control"])))
        if m == SPEED:
            row = dict(common)
            for prefix, values in (("clean", clean), ("adjusted", adjusted)):
                row.update({prefix+"_"+k: v for k, v in uncertainty(values).items()})
            sensitivity.append(row)
    return effects, sensitivity, by_metric


def _gates(effects, pairs, targets):
    table = {tuple(x[k] for k in (*KEY, "metric")): x for x in effects}
    checks = []

    def check(job, case, ref, m, threshold, *, zero_guard=False):
        key = (job, case, ref, m)
        e = table[key]
        total = m in COUNTS
        larger = m == SPEED
        if total:
            v, ci = _totals([pairs[key]])
        else:
            v = e["paired_median"]
            ci = {k: e[k] for k in ("low", "high", "loo_min", "loo_max")}
        bound = ci["low" if larger else "high"]
        zero_ok = not zero_guard or not e["added_with_zero_control"]
        point = ((v >= threshold if larger else v <= threshold) if v is not None
                 else total and e["reference_sum"] == e["tide_sum"] == 0)
        stable = (None if bound is None else
                  point and zero_ok and (bound >= threshold if larger else bound <= threshold))
        checks.append(dict(job=job, scenario=case, reference=ref, metric=m, n=e["n"],
                         estimand="totals" if total else "median of paired ratios",
                         ratio=v, tide_sum=e["tide_sum"], reference_sum=e["reference_sum"],
                         threshold=threshold, relation=">=" if larger else "<=", passed=point and zero_ok,
                         stable=stable, added_with_zero_control=e["added_with_zero_control"] if total else None,
                         zero_guard=zero_guard, **ci))

    for m, limit in zip(("history_miss", "first_p95", "second_p95"), targets["history"], strict=True):
        check("core", "multi_eos", "affinity", m, limit)
    for case in ("tool_wait", "long_tool"):
        check("core", case, "affinity", SPEED, targets["fixed_tools"])
    for m, limit in zip((SPEED, *COUNTS, "group_span_ms"), targets["grouped"], strict=True):
        check("core", "grouped", "adaptive", m, limit)
    speed, either, both = targets["grouped_cohort"]
    check("core", "grouped", "cohort", SPEED, speed)
    for m in COUNTS:
        check("core", "grouped", "cohort", m, both)
    g = [pairs["core", "grouped", "cohort", m] for m in COUNTS]
    ratio, ci = _totals(g)
    checks.append(dict(job="core", scenario="grouped", reference="cohort",
                       metric="min_preemption_replay_ratio", n=len(g[0]),
                       estimand="minimum of defined total ratios",
                       ratio=ratio, threshold=either, relation="<=",
                       passed=ratio is not None and ratio <= either,
                       stable=ci["high"] <= either if ci["high"] is not None else None, **ci))
    speed, short, rest, all_limit = targets["mixed"]
    check("core", "mixed_c8", "span", SPEED, speed)
    for size in (64, 128, 192, 256):
        check("core", "mixed_c8", "span", f"p95_{size}", short if size == 64 else rest)
    check("core", "mixed_c8", "span", "ready_latency_ms_p95", all_limit)
    for m in COUNTS:
        check("core", "mixed_c8", "span", m, 1, zero_guard=True)
    for case in ("stream_front", "stream_tail"):
        for m, limit in zip((SPEED, "p95_64"), targets["arrival"], strict=True):
            check("arrival", case, "span", m, limit)
    gain, retain = targets["share"]
    check("core", "four", "baseline", SPEED, gain)
    for case in ("four", "random", "fanout", "unseen6"):
        check("transfer" if case == "unseen6" else "core", case, "affinity", SPEED, retain)
    large_gain, native, high_value = targets["large"]
    check("large-mixed", "mixed_c32", "adaptive", SPEED, large_gain)
    for m in COUNTS:
        check("large-mixed", "mixed_c32", "adaptive", m, 1, zero_guard=True)
    check("large-long", "long_c32", "baseline", SPEED, native)
    check("large-extra", "independent_c32", "baseline", SPEED, native)
    for job, case in (("core", "four"), ("large-shared", "shared_c32"),
                      ("large-mixed", "mixed_c32"), ("large-tool", "tool_c32")):
        check(job, case, "cohort", SPEED, high_value)
    return checks


def _branches(ref, new, ctl):
    """Evidence of using the switch, independent of timing and wins."""
    if ref == "no_width":
        return new["route6"] == "opening" and ctl["cold6"] > 0
    if ref == "no_handoff":
        return new["route6"] in ("return", "affinity") and ctl["route6"] == "cohort"
    if ref == "no_arrival":
        return new["route6"] == "arrivals"
    if ref == "no_route":
        return new["route6"] != "opening" and ctl["route6"] == "opening"
    return None


def _drilldown(comparisons, effects):
    table = {tuple(x[k] for k in (*KEY, "metric")): x for x in effects}
    regressions, ablations = [], []
    for key, group in comparisons.items():
        job, case, ref = key
        candidate, control = zip(*group)
        speed = table.get((*key, SPEED), {})
        item = dict(job=job, scenario=case, reference=ref, n=len(group), fixed=candidate[0]["fixed"],
                    flagged=sum(bool(a["flag"] or b["flag"]) for a, b in group),
                    speed_ratio=speed.get("paired_median"), speed_low=speed.get("low"),
                    speed_high=speed.get("high"), worst_speed=speed.get("worst"),
                    worst_repeat=speed.get("worst_repeat"),
                    below_95=sum(a[SPEED] < .95*b[SPEED] for a, b in group) if speed else None,
                    shortest_budget=candidate[0]["shortest_budget"],
                    order_changes=sum(a["order6"] != b["order6"] for a, b in group),
                    route_changes=sum(a["route6"] != b["route6"] for a, b in group))
        for m in ("shortest_p95", "ready_latency_ms_p95", "first_p95", "second_p95", "history_miss"):
            item[m+"_ratio"] = table.get((*key, m), {}).get("paired_median")
        for prefix, rows in (("tide_", candidate), ("control_", control)):
            for m in (*COUNTS, "history_refill_tokens", "block_replaced_miss_tokens",
                      "release6", "cold6", "output_tokens", "length", "stop_at_cap"):
                item[prefix+m] = sum(r[m] or 0 for r in rows) if rows[0].get(m) is not None else None
            for m in ("steps", "prefill", "kv_active_blocks_peak", "output_per_step",
                      "first_p95", "second_p95", "shortest_p95", "ready_latency_ms_p95"):
                item[prefix+m] = median(r[m] for r in rows) if rows[0].get(m) is not None else None
            item[prefix+"max_bypassed"] = max(r["max_bypass"] for r in rows)
            item[prefix+"routes"] = dict(sorted(Counter(r["route6"] or "-" for r in rows).items()))
            item[prefix+"drain"] = sum((r.get("reason6") or {}).get("drain", 0) for r in rows)
        if job in ("ablate", "ablate-3b"):
            activated = [_branches(ref, a, b) for a, b in group]
            ablations.append(dict(item, active_pairs=sum(activated) if None not in activated else None,
                                  tide_reasons=_sum_map(candidate, "reason6"),
                                  control_reasons=_sum_map(control, "reason6")))
        else:
            regressions.append(item)
    return regressions, ablations


def build(rows):
    """Validate the exact formal matrix; return filename -> rows for archive5.table."""
    design = json.loads(CONFIG.read_bytes())
    rows = sorted(rows, key=lambda r: (r["job"], r["scenario"], r["repeat"], r["strategy"]))
    _check(rows, design)
    rows = list(map(_enrich, rows))
    bands = tuple(sorted({k for r in rows for k in r if k.startswith("p95_") and k[4:].isdigit()}))
    pairs, comparisons = _pairs(rows, bands)
    effects, sensitivity, by_metric = _effects(pairs)
    targets = _gates(effects, by_metric, design["targets"])
    regressions, ablations = _drilldown(comparisons, effects)
    return {"summary.csv": _summary(rows, bands), "pairs.csv": pairs,
            "effects.csv": effects, "targets.csv": targets, "sensitivity.csv": sensitivity,
            "regressions.csv": regressions, "ablation.csv": ablations}


def markdown(tables):
    """A compact, offline-readable counterpart of the full formal matrix."""
    out = ["# 第六轮 · 各策略实测与验收明细", "",
           "[报告](../../docs/round6.md) · [方法](../../docs/round6-methods.md) · "
           "[看板](index.html) · [逐窗口](windows.csv) · [逐请求](requests.csv) · "
           "[分档指标](stages.csv) · [消融](ablation.csv) · [退化明细](regressions.csv)", "",
           "## 预定门槛", "",
           "比值均以 Tide 为分子。吞吐和时延使用配对比值中位数，抢占与重调用合计数之比。"
           "零对零仅核对有无新增，区间留空。留一范围每次去掉一个重复。"
           "所有带标记的配对均保留。详见[验收原表](targets.csv)和[逐对统计](pairs.csv)。", ""]

    def num(x, d=3):
        return "—" if x is None else f"{x:,.{d}f}"

    def interval(row, a, b):
        return "—" if row[a] is None else f"{num(row[a])} – {num(row[b])}"

    def line(*values):
        out.append("| " + " | ".join(map(str, values)) + " |")

    def head(fields, left):
        cols = fields.split()
        line(*cols)
        line(*(["---"]*left+["---:"]*(len(cols)-left)))

    head("场景 对照 指标 批数 比值 95%区间 留一范围 门槛 点估计 区间达标", 3)
    labels = {SPEED:"吞吐", PRE:"抢占", REPLAY:"重调", "history_miss":"历史未命中率",
              "first_p95":"首轮 P95", "second_p95":"二轮 P95", "group_span_ms":"同题跨度 P95",
              "min_preemption_replay_ratio":"抢占或重调", "ready_latency_ms_p95":"全体 P95"}
    for r in tables["targets.csv"]:
        line(r["scenario"], r["reference"], labels.get(r["metric"], r["metric"]),
             r["n"], num(r["ratio"]), interval(r,"low","high"), interval(r,"loo_min","loo_max"),
             r["relation"] + " " + num(r["threshold"], 2), "通过" if r["passed"] else "未过",
             "—" if r["stable"] is None else "通过" if r["stable"] else "未过")
    out.extend(["", "## 定长对照和自然结束任务", "",
                "表内吞吐以生成 token/s 为单位，仅比较固定组。步数、吞吐、首轮和二轮 P95 "
                "均为各窗口指标的中位数，时延单位为毫秒。标记数按窗口计。"
                "调用、预算、输出、抢占、重调位置、历史补算位置、length 和满额 stop 为所有批次合计。"
                "同一行的预算与输出包含全部轮次。", ""])
    data = split(tables["summary.csv"], ["job"])
    for job in json.loads(CONFIG.read_bytes())["jobs"]:
        name = job["name"]
        rows = data[name,]
        out.extend([f"### {name} · {rows[0]['model']} · {rows[0]['pool']} 块 · APC {rows[0]['apc']}", ""])
        head("场景 策略 批数 标记 吞吐 步数 首轮P95 二轮P95 抢占 重调 历史补算 调用 预算 输出 length 满额stop", 2)
        for r in rows:
            line(r["scenario"], r["strategy"], r["n"], r["flagged"], num(r.get(SPEED), 1),
                 num(r["steps"], 1), num(r["first_p95"], 1), num(r.get("second_p95"), 1),
                 *(num(r.get("sum_"+k), 0) for k in (PRE, REPLAY, "history_refill_tokens",
                   "requests", "budget_tokens", "output_tokens", "length", "stop_at_cap")))
        out.append("")
    return "\n".join(out).encode()
