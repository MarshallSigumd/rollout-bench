"""Compare four policies from audited round-three windows, without a GPU."""

from __future__ import annotations

import argparse
import gzip
import json
import math
from collections import defaultdict
from html import escape
from pathlib import Path
from statistics import median

from .bench import csv_file
from .report import fmt


LABEL = {"baseline": "原始基线", "kv": "KV 准入", "span": "长请求优先", "affinity": "前缀亲和"}
MODELS = {"qwen": "Qwen2.5-0.5B", "smol": "SmolLM2-135M"}
ORDER = {"interleaved": "交错", "grouped": "成组", "random": "随机"}
KINDS = {"math": "数学推理", "reading": "长文阅读", "tool": "预设计算器", "contest": "竞赛数学",
         "feedback": "按首轮答案反馈正误并改答", "synthetic": "合成对照"}
COMPARISONS = (("affinity", "baseline"), ("affinity", "span"), ("affinity", "kv"),
               ("kv", "baseline"), ("span", "baseline"), ("span", "kv"))
CASE = ("model", "pool", "apc", "scenario")
SPEC = (*CASE, "description", "kind", "ordering", "fixed", "groups", "samples_per_prompt",
        "turns", "concurrency", "requests", "budget_tokens")
PLAN = ("prompt_target", "budget_pattern", "tool_wait_ms")
SUMS = ("input_tokens", "output_tokens", "capped", "scheduled_tokens", "prefill_tokens",
        "duplicate_prefill_tokens", "preemptions", "rescheduled_tokens", "replay_prefill_tokens",
        "history_refill_tokens", "evicted_blocks", "scheduled_steps", "hits_live", "hits_idle",
        "evicted_all", "affinity_moves", "extra_live_matches", "sibling_possible_tokens",
        "sibling_hit_tokens", "informative_groups", "first_format_errors", "corrected_count",
        "regressed_count")
# The displayed percentage fields are stored as fractions. Other units stay native.
SECTIONS = {
    "吞吐与并行": (
        ("output_tokens_s", "输出吞吐", "token/s"),
        ("makespan_s", "整批耗时", "s"),
        ("trajectories_s", "轨迹吞吐", "条/s"),
        ("active_mean", "每步调度请求数", "条"),
        ("tail_active_mean", "末 20% 步调度请求数", "条"),
        ("scheduled_steps", "调度步数", "步"),
        ("output_per_step", "每步有效输出", "token/步"),
        ("steps_s", "整批平均步速", "步/s"),
        ("decision_ms", "客户端决策总耗时", "ms"),
    ),
    "缓存与重算": (
        ("prefill_tokens", "预填充计算", "token"),
        ("duplicate_prefill_tokens", "首轮重复预填充", "token"),
        ("first_shareable_tokens", "首轮可复用上限", "token"),
        ("first_reuse_rate", "首轮输入复用率", "%"),
        ("sibling_possible_tokens", "同题特有前缀可复用上限", "token"),
        ("sibling_hit_tokens", "同题特有前缀命中", "token"),
        ("sibling_yield", "同题特有前缀利用率", "%"),
        ("request_reuse_rate", "逐请求复用率", "%"),
        ("history_tokens", "跨轮历史总量", "token"),
        ("history_reuse_rate", "跨轮历史复用率", "%"),
        ("history_refill_tokens", "跨轮历史补算", "token"),
        ("preemptions", "抢占次数", "次"),
        ("rescheduled_tokens", "抢占重调", "token"),
        ("replay_prefill_tokens", "预填充重调", "token"),
        ("scheduled_tokens", "总调度量", "token"),
    ),
    "KV 与设备": (
        ("reserved_mean", "平均预留", "块"),
        ("actual_mean", "平均活跃", "块"),
        ("reserve_under_steps", "活跃块多于预留的步数", "步"),
        ("kv_active_blocks_peak", "活跃峰值", "块"),
        ("kv_active_ratio_peak", "活跃峰值占比", "%"),
        ("hits_live", "共享活跃块", "块次"),
        ("hits_idle", "取回空闲缓存块", "块次"),
        ("evicted_blocks", "本窗口缓存块淘汰", "块次"),
        ("evicted_all", "淘汰总量（含此前窗口）", "块次"),
        ("release_blocks", "请求结束时释放", "块次"),
        ("admission_reserved_peak", "准入预留峰值", "块"),
        ("admission_shared_peak", "准入共享峰值", "块"),
        ("affinity_moves", "因前缀改变选择", "次"),
        ("extra_live_matches", "额外活跃前缀匹配", "块次"),
        ("admission_deferrals", "容量推迟", "次"),
        ("admission_backfills", "准入回填", "次"),
        ("gpu_util_pct_mean", "GPU 平均利用率", "%"),
        ("gpu_memory_used_mib_peak", "整卡显存峰值", "MiB"),
        ("memory_stall_fraction", "主机内存完全阻塞时间 / 批耗时", "s/s"),
    ),
    "排队与尾部": (
        ("client_queue_ms_p95", "发送前排队 P95", "ms"),
        ("ready_latency_ms_p95", "就绪到完成 P95", "ms"),
        ("short_p95_ms", "短预算就绪时延 P95", "ms"),
        ("long_p95_ms", "长预算就绪时延 P95", "ms"),
        ("last_gap_ms", "最后两条完成间隔", "ms"),
        ("ttft_ms_p95", "发出到首 token P95", "ms"),
        ("tpot_ms_p95", "后续 token 耗时 P95", "ms"),
        ("latency_ms_p95", "发出到完成 P95", "ms"),
    ),
    "工作量与质量": (
        ("input_tokens", "输入总量", "token"),
        ("output_tokens", "实际输出", "token"),
        ("output_tokens_p50", "请求长度 P50", "token"),
        ("output_tokens_p95", "请求长度 P95", "token"),
        ("cap_mae", "预算与实长平均差", "token"),
        ("length_cv", "生成长度变异系数", "倍"),
        ("capped", "触及上限", "次"),
        ("capped_rate", "触及上限比例", "%"),
        ("stop_rate", "自然停止比例", "%"),
        ("first_reward_mean", "首轮平均得分", "%"),
        ("reward_mean", "末轮平均得分", "%"),
        ("first_format_errors", "首轮末行无法核验", "条"),
        ("corrected_count", "首轮未得分后改对", "条"),
        ("regressed_count", "首轮得分后失分", "条"),
        ("informative_groups", "组内得分有差异", "组"),
        ("distinct_rate", "组内末轮不同输出占比", "%"),
    ),
}
METRICS = {key: (label, unit) for section in SECTIONS.values() for key, label, unit in section}


def _require(ok, message):
    if not ok:
        raise ValueError(message)


def _check(r):
    _require(r["audit_pass"] is True, "window did not pass raw audit")
    _require(isinstance(r["plan_hash"], str) and r["plan_hash"].strip(), "missing plan hash")
    _require(type(r["fixed"]) is bool and r["apc"] in ("on", "off"), "invalid conditions")
    _require(all(type(r[k]) is int and r[k] > 0 for k in
                 ("groups", "samples_per_prompt", "turns", "concurrency", "pool", "repeat",
                  "budget_tokens", "output_tokens", "input_tokens", "scheduled_steps")),
             "invalid counts")
    trajectories = r["groups"] * r["samples_per_prompt"]
    requests = trajectories * r["turns"]
    _require(trajectories == r["planned_trajectories"] == r["completed_trajectories"] and
             requests == r["planned_requests"] == r["successful_requests"] == r["requests"] and
             r["failed_requests"] == r["skipped_requests"] == 0, "incomplete workload")
    _require(type(r["capped"]) is int and 0 <= r["capped"] <= requests and
             requests <= r["output_tokens"] <= r["budget_tokens"], "invalid token totals")
    if "stopped" in r:
        _require(r["stopped"] == requests - r["capped"], "inconsistent stop counts")
    if r["kind"] == "feedback":
        _require(r["turns"] == 2 and not r["fixed"], "feedback must allow natural stopping")
        corrected, regressed = r["corrected_count"], r["regressed_count"]
        first = r["first_reward_mean"] * trajectories
        _require(type(corrected) is int and type(regressed) is int and
                 math.isclose(first, round(first)) and regressed <= round(first) and
                 corrected <= trajectories - round(first) and math.isclose(
                     (r["reward_mean"] - r["first_reward_mean"]) * trajectories,
                     corrected - regressed, abs_tol=1e-8), "inconsistent feedback counts")
        if r.get("first_format_errors") is not None:
            _require(type(r["first_format_errors"]) is int and
                     r["first_format_errors"] <= trajectories - round(first),
                     "inconsistent format errors")
    if r["fixed"]:
        _require(r["output_tokens"] == r["budget_tokens"], "fixed output budget mismatch")
    _require(r["makespan_s"] > 0 and math.isclose(r["output_tokens_s"],
             r["output_tokens"] / r["makespan_s"], rel_tol=1e-8), "invalid throughput")
    _require(r.get("kv_blocks_usable", r["pool"]) in (None, r["pool"]), "KV pool mismatch")
    _require(r.get("prefix_caching_enabled") in (None, r["apc"] == "on"), "APC mismatch")
    _require(isinstance(r.get("warnings", []), list), "invalid warnings")
    for k, (_, unit) in METRICS.items():
        v = r.get(k)
        if v is not None:
            _require(math.isfinite(v) and v >= 0 and
                     (unit != "%" or v <= (100 if k == "gpu_util_pct_mean" else 1)),
                     f"invalid metric {k}")


def _pack(r):
    """Display every step, delta-coding microseconds and sparse state changes."""
    points = r["_timeline"]
    _require(len(points) == r["scheduled_steps"], "missing timeline steps")
    times, changes, work = [], [], []
    last, previous = 0, None
    for i, step in enumerate(points):
        ms, reserved, active, parallel, prefill, replay = step
        _require(math.isfinite(ms) and all(type(n) is int and n >= 0 for n in step[1:]) and
                 0 <= ms <= 1000 * r["makespan_s"] + 1 and active <= r["pool"] and
                 parallel <= r["concurrency"], "invalid timeline point")
        t = round(1000 * ms)
        _require(t >= last, "timeline moved backwards")
        times.append(t - last)
        last = t
        state = (reserved, active, parallel)
        if previous != state:
            changes.append((i, *state))
            previous = state
        if prefill or replay:
            work.append((i, prefill, replay))
    for k, j in (("prefill_tokens", 1), ("rescheduled_tokens", 2)):
        if r.get(k) is not None:
            _require(sum(v[j] for v in work) == r[k], "wrong timeline total " + k)
    for k, j in (("reserved_mean", 1), ("actual_mean", 2), ("active_mean", 3)):
        if r.get(k) is not None:
            _require(math.isclose(sum(p[j] for p in points) / len(points), r[k]),
                     "wrong timeline mean " + k)
    return [round(1_000_000 * r["makespan_s"]), times, changes, work]


def _pair(rows):
    arms = {r["strategy"]: r for r in rows}
    _require(len(rows) == len(arms) == 4 and arms.keys() == LABEL.keys(), "need one of each policy")
    row = {k: rows[0][k] for k in (*SPEC, "repeat", "plan_hash")}
    row.update({k: rows[0].get(k) for k in PLAN})
    _require(all(r.get(k) == v for r in rows for k, v in row.items()), "different plans or conditions")
    # Natural output lengths may coincide by chance. Keep every such quartet
    # descriptive, even when the summed token counts happen to match.
    reason = ""
    if not row["fixed"]:
        reason = "允许自然停止"
    elif len({r["input_tokens"] for r in rows}) != 1:
        reason = "输入总量不同"
    elif len({r["capped"] for r in rows}) != 1:
        reason = "触及上限次数不同"
    elif rows[0]["capped"] != row["requests"]:
        reason = "固定长度请求未全部触及上限"
    row.update(order="/".join(arms), comparable=not reason, reason=reason)
    for arm in LABEL:
        r = arms[arm]
        _check(r)
        scores = dict(r, output_per_step=r["output_tokens"] / r["scheduled_steps"],
                      steps_s=r["scheduled_steps"] / r["makespan_s"],
                      capped_rate=r["capped"] / r["requests"],
                      stop_rate=None if r["fixed"] else 1 - r["capped"] / r["requests"])
        row[arm + "_warnings"] = r.get("warnings", [])
        for k in METRICS:
            row[arm + "_" + k] = scores.get(k)
    if any("_timeline" in r for r in rows):
        row["_chart"] = [_pack(arms[arm]) for arm in LABEL]
    for a, b in COMPARISONS:
        for k, suffix in (("output_tokens_s", ""), ("output_per_step", "_output_per_step"),
                          ("steps_s", "_steps_s")):
            row[f"{a}_vs_{b}{suffix}_pct"] = (
                100 * (row[a + "_" + k] / row[b + "_" + k] - 1) if row["comparable"] else None)
    return row


def _aggregate(rows):
    g = {k: rows[0][k] for k in (*SPEC, *PLAN)}
    _require(all(r[k] == v for r in rows for k, v in g.items()), "changed case within repeats")
    _require(sorted(r["repeat"] for r in rows) == list(range(1, len(rows) + 1)),
             "non-contiguous repeats")
    # Do not remove inconvenient repetitions to construct a faster sub-sample.
    reasons = list(dict.fromkeys(r["reason"] for r in rows if r["reason"]))
    g.update(n=len(rows), comparable=not reasons, reason="、".join(reasons),
             warned_windows=sum(bool(r[a + "_warnings"]) for r in rows for a in LABEL))
    orders = [r["order"].split("/") for r in rows]
    g["balanced"] = all(sum(order[i] == a for order in orders) * 4 == len(rows)
                        for a in LABEL for i in range(4))
    for a in LABEL:
        for k in METRICS:
            col = a + "_" + k
            values = [r[col] for r in rows]
            g[col] = None if None in values else median(values)
            if k in SUMS:
                g[col + "_sum"] = None if None in values else sum(values)
    for a, b in COMPARISONS:
        key = f"{a}_vs_{b}"
        values = sorted(r[key + "_pct"] for r in rows) if g["comparable"] else []
        g[key + "_pct"] = median(values) if values else None
        g[key + "_pct_min"] = min(values, default=None)
        g[key + "_pct_max"] = max(values, default=None)
        g[key + "_wins"] = sum(x > 0 for x in values) if values else None
        g[key + "_ties"] = values.count(0) if values else None
        g[key + "_loo_min"] = median(values[:-1]) if len(values) > 1 else None
        g[key + "_loo_max"] = median(values[1:]) if len(values) > 1 else None
    return g


def _statistics(rows):
    trials, cases, salts = defaultdict(list), defaultdict(list), set()
    for r in rows:
        trial = tuple(r[k] for k in (*CASE, "repeat"))
        trials[trial].append(r)
        if r.get("cache_salt"):
            _require(r["cache_salt"] not in salts, "reused cache salt")
            salts.add(r["cache_salt"])
    _require(trials, "no measurements")
    for key, runs in trials.items():
        try:
            cases[key[:-1]].append(_pair(runs))
        except (ValueError, KeyError, TypeError) as exc:
            raise ValueError(f"{key}: {exc}") from exc
    return [(_aggregate(pairs), pairs) for pairs in cases.values()]


def _title(g):
    model = MODELS.get(g["model"], g["model"])
    apc = "开" if g["apc"] == "on" else "关"
    return f"{escape(model)} · {escape(g['description'])} · {g['pool']} 块 · APC {apc}"


def _method(g):
    order = escape(ORDER.get(g["ordering"], g["ordering"]))
    kind = escape(KINDS.get(g["kind"], g["kind"]))
    mode = "固定长度" if g["fixed"] else "自然停止"
    balance = "执行位置均衡" if g["balanced"] else "执行位置未完全均衡"
    pattern = ""
    if g["budget_pattern"]:
        initial = f"{g['prompt_target']} token" if g["prompt_target"] else "原始长度"
        cap = "、".join(str(v) for v in g["budget_pattern"])
        pattern = f" · 首轮输入 {initial} · 输出预算 {escape(cap)} token"
        if g["kind"] == "tool":
            pattern += f" · 工具等待 {g['tool_wait_ms']:g} ms"
        elif g["kind"] == "feedback":
            pattern += f" · 反馈等待 {g['tool_wait_ms']:g} ms"
    return (f"{kind} · {mode} · {order} · {g['groups']} 题 × {g['samples_per_prompt']} 样本 × {g['turns']} 轮"
            f" · 并发上限 {g['concurrency']}{pattern} · 每批预算 {g['budget_tokens']:,} token"
            f" · {g['n']} 组 · {balance} · {g['warned_windows']} 个窗口有告警")


def _number(key, value):
    # nvidia-smi already reports percentage points. Other rates use fractions.
    scale = 100 if METRICS[key][1] == "%" and key != "gpu_util_pct_mean" else 1
    digits = 4 if key == "memory_stall_fraction" else 3 if key in ("makespan_s", "decision_ms") else 2
    return fmt(value, scale, digits)


def _pct(v):
    return "—" if v is None else f"{v:+.2f}%"


def _markdown(cases):
    lines = ["# 第三轮四策略实测附表", "",
             "每组按相同模型、场景、KV 可用块数、前缀缓存设置和重复序号配对。"
             "固定长度且等量时先计算每组吞吐变化，再取中位数。允许自然停止时只列实测值。"
             "胜场按该组吞吐严格更高计。留一范围是依次去掉一组后重算中位数的极值，不能当作置信区间。",
             "", "下表各项按窗口取中位数。累计项对所有重复求和。横线表示不适用或采集不全。"
             "固定长度触及上限是实验设计，强制续写可能改变得分。自然生成中的上限次数须与实际产出、任务得分一起解读。"
             "基线未限制准入，其平均预留是按相同公式估计的假想需求。"
             "引擎共享或取回块的次数含抢占恢复，单次请求可多次计入。"
             "每步有效输出乘以整批平均步速等于该窗口的输出吞吐，分别取中位数后等式未必成立。",
             "", "[交互对照](index.html) · [逐组数据](pairs.csv) · [汇总数据](aggregate.csv)", ""]
    for g, _ in cases:
        lines.extend([f"## {_title(g)}", "", _method(g), "", f"场景编号 {escape(g['scenario'])}", ""])
        if g["comparable"]:
            lines += ["| 吞吐对照 | 变化中位数 | 最小值 | 最大值 | 留一范围 | 胜场 |",
                      "| --- | ---: | ---: | ---: | ---: | ---: |"]
            for a, b in COMPARISONS:
                key = f"{a}_vs_{b}"
                changes = " | ".join(_pct(g[key + "_pct" + s]) for s in ("", "_min", "_max"))
                loo = " 至 ".join(_pct(g[key + "_loo_" + s]) for s in ("min", "max"))
                lines.append(f"| {LABEL[a]} 相对 {LABEL[b]} | {changes} | "
                             f"{loo if g['n'] > 1 else '—'} | {g[key + '_wins']} / {g['n']} |")
        else:
            lines.append(g["reason"] + "，此场景只描述观测值。")
        lines += ["", "| 中位数 | " + " | ".join(LABEL.values()) + " |", "| --- | ---: | ---: | ---: | ---: |"]
        for k, (name, unit) in METRICS.items():
            if any(g[a + "_" + k] is not None for a in LABEL):
                values = " | ".join(_number(k, g[a + "_" + k]) for a in LABEL)
                lines.append(f"| {name}（{unit}） | {values} |")
        lines += ["", "| 累计量 | " + " | ".join(LABEL.values()) + " |", "| --- | ---: | ---: | ---: | ---: |"]
        for k in SUMS:
            if any(g[a + "_" + k + "_sum"] is not None for a in LABEL):
                values = " | ".join(fmt(g[a + "_" + k + "_sum"], 1, 0) for a in LABEL)
                lines.append(f"| {METRICS[k][0]}（{METRICS[k][1]}） | {values} |")
        lines.append("")
    return "\n".join(lines)


def _table(heads, rows):
    head = "".join(f'<th scope="col">{h}</th>' for h in heads)
    body = "".join("<tr>" + "".join(f"<td>{v}</td>" for v in row) + "</tr>" for row in rows)
    return (f'<div class="scroll" tabindex="0"><table><thead><tr>{head}</tr></thead>'
            f'<tbody>{body}</tbody></table></div>')


def _change(v):
    if v is None:
        return "—"
    cls = "up" if v > 0 else "down" if v < 0 else ""
    return f'<strong class="{cls}">{_pct(v)}</strong>'


def _effects(g):
    if not g["comparable"]:
        result = _table(["策略", "实际输出合计", "到顶次数合计", "末轮得分中位数"],
                        ([label, fmt(g[a + "_output_tokens_sum"], 1, 0), fmt(g[a + "_capped_sum"], 1, 0),
                          _number("reward_mean", g[a + "_reward_mean"]) + ("%" if g[a + "_reward_mean"] is not None else "")]
                         for a, label in LABEL.items()))
        if g["kind"] == "feedback":
            result += _table(["策略", "首轮得分中位数", "改对合计", "失分合计"],
                             ([label, _number("first_reward_mean", g[a + "_first_reward_mean"]) + "%",
                               fmt(g[a + "_corrected_count_sum"], 1, 0),
                               fmt(g[a + "_regressed_count_sum"], 1, 0)]
                              for a, label in LABEL.items()))
            result += "<p>改对和失分按末行格式与数值核验。末行无法识别也计为未得分。</p>"
        return (f'<h3>核对实际工作量</h3><p>{g["reason"]}，仅展示原值，'
                f'不计算加速比例。每种策略共 {g["requests"] * g["n"]:,} 个请求。</p>{result}')
    lines = ["<h3>前缀亲和的配对吞吐变化</h3><p>逐组计算相对变化，再取中位数。"
             "右侧为吞吐更高的组数。下方列出观测范围。</p>"]
    for a, b in COMPARISONS[:3]:
        key = f"{a}_vs_{b}"
        lines.append(f'<div class="delta">相对{LABEL[b]}{_change(g[key + "_pct"])}'
                     f'<small>{g[key + "_wins"]} / {g["n"]} 组</small>'
                     f'<small class="spread">{_pct(g[key + "_pct_min"])} 至 '
                     f'{_pct(g[key + "_pct_max"])}</small></div>')
    return "".join(lines)


def _bars(g):
    series = {}
    for key, (_, unit) in METRICS.items():
        values = [g[a + "_" + key] for a in LABEL]
        peak = max(v or 0 for v in values) or 1
        if unit == "%":
            peak = 100 if key == "gpu_util_pct_mean" else 1
        series[key] = [(_number(key, v), round(100 * (v or 0) / peak, 3)) for v in values]
    data = json.dumps(series, separators=(",", ":"), ensure_ascii=False, allow_nan=False)
    lines = [f"""<div class="bars" data-values='{data}'><h3><span>输出吞吐</span> <small>token/s</small></h3>""",
             "<p>各策略取窗口中位数。横条从零开始，横线表示不适用或采集不全。</p>"]
    for (a, label), (value, width) in zip(LABEL.items(), series["output_tokens_s"]):
        lines.append(f'<div class="bar">{label}<div class="track"><i class="{a}" '
                     f'style="width:{width}%"></i></div><strong>{value}</strong></div>')
    return "".join(lines) + "</div>"


def _detail(g):
    lines = []
    for i, (title, entries) in enumerate(SECTIONS.items()):
        rows = [[f"{name} ({unit})", *(_number(key, g[a + "_" + key]) for a in LABEL)]
                for key, name, unit in entries if any(g[a + "_" + key] is not None for a in LABEL)]
        lines.append(f'<details{" open" if i == 0 else ""}><summary>{title} · 各窗口中位数</summary>'
                     f'{_table(["指标", *LABEL.values()], rows)}</details>')
    return "".join(lines)


def _repeats(g, pairs):
    lines = ["<h3>每组的测量顺序与原始吞吐</h3>"]
    orders = (["#" + str(r["repeat"]), " → ".join(LABEL[a] for a in r["order"].split("/")),
               *(fmt(r[a + "_output_tokens_s"]) for a in LABEL)] for r in pairs)
    lines.append(_table(["组", "执行顺序 · 吞吐单位为 token/s", *LABEL.values()], orders))
    if g["comparable"]:
        lines.append('<div class="side"><h3>吞吐变化分解</h3><label>前缀亲和相对 '
                     '<select class="ref"><option value="baseline">原始基线</option>'
                     '<option value="span">长请求优先</option><option value="kv">KV 准入</option>'
                     '</select></label></div>')
        lines.append("<p>每步有效输出 = 实际输出 ÷ 调度步数。整批平均步速 = 调度步数 ÷ 整批用时，"
                     "包含等待。两者相乘得到吞吐，各自的相对变化需先加 1 再相乘。"
                     "这项分解用于定位变化来源，不能单独证明因果。</p>")
        for a, b in COMPARISONS[:3]:
            key = f"{a}_vs_{b}"
            body = (["#" + str(r["repeat"]), _pct(r[key + "_output_per_step_pct"]),
                     _pct(r[key + "_steps_s_pct"]), _change(r[key + "_pct"])] for r in pairs)
            lines.append(f'<div data-ref="{b}"{"" if b == "baseline" else " hidden"}>'
                         + _table(["组", "每步有效输出变化", "整批平均步速变化", "吞吐变化"], body) + "</div>")
    else:
        lines.append("<h3>每组实际输出 / 触及上限次数</h3>")
        body = (["#" + str(r["repeat"]), *(f'{r[a + "_output_tokens"]:,} / {r[a + "_capped"]}'
                                           for a in LABEL)] for r in pairs)
        lines.append(_table(["组", *LABEL.values()], body))
    warnings = [f'第 {r["repeat"]} 组 · {label} · {escape(msg)}'
                for r in pairs for a, label in LABEL.items() for msg in r[a + "_warnings"]]
    if warnings:
        lines.append('<p class="down">' + "<br>".join(warnings) + "</p>")
    return "".join(lines)


def _timeline(g, pairs):
    charts = [r for r in pairs if "_chart" in r]
    if not charts:
        return ""
    choices = "".join(f'<option value="{i}">第 {r["repeat"]} 组</option>' for i, r in enumerate(charts))
    data = json.dumps([r["_chart"] for r in charts], separators=(",", ":"), allow_nan=False)
    lanes = "".join(f"""<div class="lane">
<span>{name}<small></small></span>
<div class="plot"><svg viewBox="0 0 1000 74" preserveAspectRatio="none" aria-hidden="true">
<path class="limit"/><path class="second"/><path class="first"/></svg><i></i></div>
<output></output></div>""" for name in LABEL.values())
    return f"""<section class="trace" data-pool="{g["pool"]}" data-limit="{g["concurrency"]}">
<div class="side"><h3>引擎逐步轨迹</h3><div>
<select aria-label="重复组" class="repeat">{choices}</select>
<select aria-label="轨迹指标" class="mode"><option>KV 块</option><option>调度并行度</option>
<option>预填充与重调</option></select></div></div>
<p>左端为客户端整批就绪，四行共享时间与纵轴刻度。拖动游标读取各策略在该时刻或此前最近一步的观测。
连线仅引导阅读，步间等待期间没有采样。</p>
<div class="legend"><span></span><span></span><span></span><small></small></div>
{lanes}<div class="lane"><strong>游标</strong>
<input type="range" min="0" step="1" aria-label="观察时间"><time></time></div>
<small class="explain"></small><script type="application/json">{data}</script></section>"""


_CSS = """
*{box-sizing:border-box}
body{margin:auto;padding:26px 4% 40px;max-width:1200px;background:#f4f6f8;color:#19324b;
font:15px/1.6 system-ui,"Microsoft YaHei",sans-serif;font-variant-numeric:tabular-nums;overflow-wrap:anywhere}
header,nav,.side,.filters{display:flex;flex-wrap:wrap;gap:10px 22px;align-items:center}
header,.side,.filters{justify-content:space-between}
header{color:#076760;font-size:13px;letter-spacing:.04em;font-weight:690}
a,summary,button{color:#08695f;text-underline-offset:4px}
button{border:0;background:transparent;text-decoration:underline;padding:3px 0;font:inherit;cursor:pointer}
h1{font-size:clamp(26px,4vw,37px);margin:20px 0 4px;letter-spacing:-.03em}
h2{font-size:20px;margin:0 0 5px}h3{font-size:17px;margin:0}p{margin:4px 0 14px}
p,small{color:#506378}small{font-size:13px;font-weight:500}
label,summary{font-size:14px;font-weight:650}label{min-width:0}summary{cursor:pointer}
.filters{align-items:end;margin:24px 0 18px;scroll-margin:15px}
.filters label:first-child{flex:4 1 380px}.filters label:last-child{flex:1 1 220px}
select{background:#fff;border:1px solid #a6b5c2;border-radius:7px;font:inherit;color:#19324b;
padding:9px 8px;max-width:100%;cursor:pointer}.filters select{display:block;width:100%;margin-top:6px}
article,details,section{background:white;border:1px solid #d9e3e8;border-radius:11px;margin:12px 0;
padding:18px 22px;min-width:0}
.grid{display:grid;grid-template-columns:1fr 1fr;gap:16px}.grid article{margin:5px 0}
article p,section p{font-size:13px}article small{margin-left:8px}
.bar,.delta{display:grid;grid-template-columns:5.4em 1fr 6.2em;gap:10px;font-size:14px;align-items:center;
margin:11px 0}.bar strong,.delta strong,.delta small{text-align:right}
.track{height:12px;background:#ebf0f5;border-radius:2px;overflow:hidden}
i{display:block;height:100%}.baseline{background:#57708a}.kv{background:#ac741d}
.span{background:#7666b0}.affinity{background:#088174}
.delta{grid-template-columns:7em 1fr 4.5em;row-gap:0;margin:3px 0;border-top:1px solid #e5ecf1;padding-top:5px}
.spread{grid-column:1/-1;font-size:12px}.hint{display:none}
.delta strong{font-size:21px}.up{color:#006b55}.down{color:#a73314}
.scroll{overflow:auto;margin-top:10px}table{font-size:14px;border-collapse:collapse;width:100%;white-space:nowrap}
.scroll:focus-visible{outline:2px solid #087a70;outline-offset:2px}
td,th{padding:8px 10px;text-align:right;border-bottom:1px solid #e1e8ee}
th{font-size:13px;background:#edf3f6;color:#405469}
td:first-child,th:first-child{text-align:left}tr:hover{background:#f0f9f8}
.side{margin:20px 0 8px}.side select{font-size:13px;padding:5px}
.trace .side{margin-top:0}.legend{display:flex;align-items:center;flex-wrap:wrap;gap:5px 20px;
font-size:13px;margin-bottom:12px}.legend span:before{display:inline-block;content:"";width:18px;
border-top:3px solid #087a70;margin:0 6px 3px 0}.legend span:nth-child(2):before{border-color:#b86712}
.legend span:nth-child(3):before{border-top:2px dashed #7f8994}
.lane{display:grid;grid-template-columns:6em minmax(0,1fr) 11em;font-size:13px;gap:10px;
align-items:center;margin:10px 0}.lane small,.lane output{display:block}.lane output{text-align:right;white-space:pre-line}
.lane input{width:100%;margin:0;accent-color:#06786d}.lane time{text-align:right;font-weight:670}
.plot{position:relative;height:74px;background:repeating-linear-gradient(90deg,#dfe7ed 0px,#dfe7ed 1px,
transparent 1px,transparent 25%),#f6f8fb;border-bottom:1px solid #c8d4df;cursor:crosshair}
.plot svg{width:100%;height:100%}.plot path{vector-effect:non-scaling-stroke;fill:none;stroke-width:1.6}
.work .first{stroke-width:4}.work .second{stroke-width:1.7}
.first{stroke:#087a70}.second{stroke:#b86712}.plot .limit{stroke:#7f8994;stroke-dasharray:4 4;stroke-width:1}
.plot i{position:absolute;top:0;border-left:1px solid #16334d;pointer-events:none}
footer{margin-top:20px;font-size:13px}[hidden]{display:none!important}
@media screen and (max-width:840px){
.grid{grid-template-columns:minmax(0,1fr);gap:2px}article,details,section{padding:14px}
.hint{display:block;margin:4px 0}.filters{margin-top:14px}
td:first-child,th:first-child{position:sticky;left:0;max-width:10em;white-space:normal;
box-shadow:1px 0 0 #d9e3e8}td:first-child{background:white}tr:hover td:first-child{background:#f0f9f8}
details td:first-child,article td:first-child{min-width:7em}
td:first-child button{text-align:left;line-height:1.4;min-width:8em}
.side select,.trace select{padding:7px;min-height:36px}
.lane input{min-height:30px}.lane output{font-variant-numeric:tabular-nums}}
@media screen and (max-width:550px){body{padding:20px 12px}.delta strong{font-size:17px}.bar,.delta{column-gap:5px}
.lane{grid-template-columns:auto 1fr;gap:3px}.plot,.lane input{grid-column:1/3;grid-row:2}
.trace .side{gap:4px}.trace .side>div{display:flex;gap:6px;flex-wrap:wrap;min-width:0}
.legend{gap:4px 12px}.bar strong,.delta strong{white-space:nowrap}
.delta{grid-template-columns:7em 1fr 4em}.delta small{margin:0}
td,th{padding:7px}table{font-size:13px}header{gap:5px}nav{gap:14px}}
@media print{body{background:white;padding:0}article,details,section{break-inside:avoid}.scroll{overflow:visible}
table,th,td{font-size:10px;white-space:normal}select{border:none}.filters{margin:0}}
"""

_SCRIPT = r"""
// Only unpack the four windows in view. The archive retains the original times.
function expand([end, times, changes, work]) {
  let t=0, j=0, k=0, state;
  const points = times.map((dt,i) => {
    t += dt;
    if (j < changes.length && changes[j][0] === i) state = changes[j++].slice(1);
    const load = k < work.length && work[k][0] === i ? work[k++].slice(1) : [0,0];
    return [t,...state,...load];
  });
  return {end, points};
}
function trace(box) {
  if (!box || box.dataset.ready) return;
  box.dataset.ready = '1';
  const batches = JSON.parse(box.querySelector('script').textContent);
  const repeat = box.querySelector('.repeat'), mode = box.querySelector('.mode');
  const slider = box.querySelector('input'), lanes = [...box.querySelectorAll('.lane')].slice(0,4);
  const pool = Number(box.dataset.pool), limit = Number(box.dataset.limit);
  const modes = [
    [[2,1], ['活跃','预留','容量 '+pool], pool, '块', '基线没有准入限制，橙线是假设它也按完整预算预留的估算值，可超过实际容量。'],
    [[3], ['调度请求数','','并发上限 '+limit], limit, '条', '每个调度步中实际获得计算的请求数，包含预填充和解码。'],
    [[4,5], ['预填充','抢占重调',''], 0, 'token', '竖线表示各步发生的计算量。相同位置可同时计入预填充和重调。']
  ];
  let windows, columns;
  function read() {
    const us = Number(slider.value);
    box.querySelector('time').textContent = (us/1000).toFixed(2)+' ms';
    lanes.forEach((lane,i) => {
      const {points,end} = windows[i], label = lane.querySelector('output');
      lane.querySelector('i').style.left = (100*us/slider.max)+'%';
      let lo=0, hi=points.length;
      while (lo < hi) {
        const mid = (lo+hi)>>1;
        if (points[mid][0] <= us) lo=mid+1;
        else hi=mid;
      }
      if (!lo || us >= end) label.textContent = !lo ? '尚未调度' : '已完成';
      else label.textContent = columns.map(k => points[lo-1][k]).join(' / ') +
            '\n第 '+lo+' 步 · '+(points[lo-1][0]/1000).toFixed(1)+' ms';
    });
  }
  function draw() {
    const m=mode.selectedIndex;
    const [cols,names,cap,unit,explanation] = modes[m];
    columns=cols;
    box.querySelectorAll('.legend span').forEach((label,i) => {
      label.hidden = !names[i];
      label.textContent = names[i];
    });
    let peak=Math.max(cap,1);
    for (const {points} of windows) for (const p of points) for (const k of cols) peak=Math.max(peak,p[k]);
    box.querySelector('.legend small').textContent='纵轴 0–'+peak+' '+unit+' · 横轴 0–'+(slider.max/1e6).toFixed(3)+' s';
    box.querySelector('.explain').textContent=explanation;
    const y = v => (72-70*v/peak).toFixed(2);
    lanes.forEach((lane,i) => {
      const {end,points}=windows[i];
      lane.querySelector('small').textContent=(end/1e6).toFixed(3)+' s';
      lane.classList.toggle('work',m===2);
      lane.querySelector('.limit').setAttribute('d',cap ? 'M0 '+y(cap)+' H1000' : '');
      ['.first','.second'].forEach((cls,j) => {
        const k=cols[j];
        const d = k ? points.map((p,n) => {
          const x = (1000*p[0]/slider.max).toFixed(2);
          if (m===2) return p[k] ? 'M'+x+' 72V'+y(p[k]) : '';
          return (n ? 'L' : 'M')+x+' '+y(p[k]);
        }).join('') : '';
        // Draw replay over prefill, and live blocks over reservations.
        const path=lane.querySelector(cls);
        path.setAttribute('d',d);
        if (m===2 && j===1 || m!==2 && j===0) path.parentNode.appendChild(path);
      });
    });
    read();
  }
  function load() {
    windows=batches[repeat.selectedIndex].map(expand);
    slider.max=Math.max(...windows.map(w => w.end));
    slider.value=Math.round(Math.min(...windows.map(w => w.end))/2);
    draw();
  }
  for (const lane of lanes) {
    const plot=lane.querySelector('.plot');
    function move(event) {
      const {left,width}=plot.getBoundingClientRect();
      slider.value=Math.round((event.clientX-left)*slider.max/width);
      read();
    }
    plot.addEventListener('pointerdown',move);
    plot.addEventListener('pointermove',move);
  }
  repeat.addEventListener('change',load);
  mode.addEventListener('change',draw);
  slider.addEventListener('input',read);
  load();
}
const scenario = document.querySelector('#scenario');
const metric = document.querySelector('#metric');
function render() {
  document.querySelectorAll('[data-case]').forEach(panel => {
    panel.hidden = panel.dataset.case !== scenario.value;
    if (!panel.hidden) {
      trace(panel.querySelector('.trace'));
      const chart = panel.querySelector('.bars');
      const values = JSON.parse(chart.dataset.values)[metric.value];
      chart.querySelector('h3 span').textContent = metric.selectedOptions[0].textContent;
      chart.querySelector('h3 small').textContent = metric.selectedOptions[0].dataset.unit;
      chart.querySelectorAll('.bar').forEach((bar,i) => {
        bar.querySelector('strong').textContent = values[i][0];
        bar.querySelector('i').style.width = values[i][1]+'%';
      });
      const ref = panel.querySelector('.ref');
      panel.querySelectorAll('[data-ref]').forEach(block => block.hidden = block.dataset.ref !== ref.value);
    }
  });
}
for (const select of document.querySelectorAll('#scenario,#metric,.ref')) select.addEventListener('change', render);
document.querySelectorAll('button[data-open]').forEach(button => button.addEventListener('click', () => {
  scenario.value = button.dataset.open;
  metric.value = 'output_tokens_s';
  render();
  scenario.focus({preventScroll: true});
  document.querySelector('.filters').scrollIntoView();
}));
render();
"""


def _html(cases, pairs):
    options, panels, overview = [], [], []
    metrics = "".join(f'<optgroup label="{title}">' + "".join(
        f'<option value="{key}" data-unit="{unit}">{name}</option>' for key, name, unit in entries) + "</optgroup>"
        for title, entries in SECTIONS.items())
    for i, (g, rows) in enumerate(cases):
        title = _title(g)
        options.append(f'<option value="{i}">{title}</option>')
        overview.append([f'<button data-open="{i}">{title}</button>',
                         "等量" if g["comparable"] else "仅描述",
                         *(_change(g[a + "_vs_baseline_pct"]) for a in ("kv", "span", "affinity")),
                         _change(g["affinity_vs_span_pct"])])
        panels.append(f'<div data-case="{i}"{"" if i == 0 else " hidden"}>'
                      f'<h2>{title}</h2><p>{_method(g)}</p>'
                      f'<div class="grid"><article>{_bars(g)}</article>'
                      f'<article>{_effects(g)}</article></div>{_timeline(g, rows)}{_detail(g)}'
                      f'<section>{_repeats(g, rows)}</section></div>')
    matrix = _table(["跳转至场景", "依据", "KV / 基线", "长请求 / 基线", "亲和 / 基线", "亲和 / 长请求"], overview)
    return f"""<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>RolloutBench · 第三轮四策略实测</title><style>{_CSS}</style></head><body>
<header>ROLLOUTBENCH　/　研究 03<nav><a href="tables.md">统计附表</a>
<a href="pairs.csv">逐组 CSV</a><a href="aggregate.csv">汇总 CSV</a></nav></header>
<main><h1>Rollout 四策略实测</h1>
<p>{len(pairs)} 组同轮对照 · {4*len(pairs)} 个窗口 · 共 {4*sum(r["requests"] for r in pairs):,} 个成功请求。
每组在相同模型和缓存容量下，按同一输入计划与输出预算测量四种策略。</p>
<small class="hint">宽表可左右滑动，首列会固定在左侧。</small>
<noscript>如需浏览全部条件和逐步轨迹，请启用 JavaScript。也可直接打开页首统计附表。</noscript>
<details><summary>浏览全部 {len(cases)} 个实验条件的吞吐变化</summary>
<p>逐组计算前者相对后者的变化，再取中位数。点击场景查看并行度、重算与尾部开销。</p>{matrix}</details>
<div class="filters"><label>选择实验条件<select id="scenario">{"".join(options)}</select></label>
<label>切换横条指标<select id="metric">{metrics}</select></label></div>
{"".join(panels)}</main>
<footer><p>调度请求数是每步获得调度的请求数量。预填充和重调可能覆盖相同位置，不能直接相加。
跨轮补算包括块对齐影响。前缀策略额外匹配按当时可选请求估算，实际命中看引擎共享活跃块和取回空闲缓存块。
共享和取回均包含抢占恢复，允许重复计次。基线没有准入限制，其预留量是假设按完整预算预留时的需求。
同题特有前缀只计算该题与其他题不共享的完整块。
P95 先在各窗口内部计算，然后跨重复取中位数。</p>
<p>固定长度要求执行完整预算，强制续写可能影响末行得分。自然生成允许提前停止，应同时检查实际输出、触及上限次数和任务得分。
同轮变化仅适用于当前模型与实验条件。逐组数据保留执行顺序和采集告警。</p></footer>
<script>{_SCRIPT}</script></body></html>
"""


def build_view(out: Path, rows: list[dict]):
    """Rows are audited window summaries in actual execution order."""
    cases = _statistics(rows)
    pairs = [p for _, trials in cases for p in trials]
    groups = [g for g, _ in cases]
    html, md = _html(cases, pairs), _markdown(cases)
    for pair in pairs:
        pair.pop("_chart", None)
    out.mkdir(parents=True, exist_ok=True)
    csv_file(out / "pairs.csv", pairs)
    csv_file(out / "aggregate.csv", groups)
    (out / "tables.md").write_text(md, encoding="utf-8", newline="\n")
    (out / "index.html").write_text(html, encoding="utf-8", newline="\n")
    return pairs, groups


def _from_manifest(data, path):
    # Match all planned windows, even when an entire final quartet is absent.
    from .study3 import scenario, windows
    meta = json.loads(path.read_text(encoding="utf-8-sig"))
    expected = list(windows(meta))
    _require(len(data) == len(expected), f"{path}: incomplete run")
    for r, (case, repeat, arm, window) in zip(data, expected):
        _require((r["window"], r["scenario"], r["repeat"], r["strategy"]) ==
                 (window, case["name"], repeat, arm), f"{path}: unexpected window order")
        spec = scenario(case)
        _require(all(r[k] == meta[k] for k in ("apc", "pool", "model")) and
                 all(r[k] == case[k] for k in ("groups", "samples_per_prompt", "ordering",
                                               "kind", "fixed", "concurrency", "description",
                                               "tool_wait_ms")) and r["turns"] == spec.turns,
                 f"{path}: experimental conditions have changed")
        trajectories = spec.groups * spec.samples_per_prompt
        pattern = spec.output_tokens
        budget = (sum(pattern) * trajectories if spec.turns > 1 else
                  sum(pattern[i % len(pattern)] for i in range(trajectories)))
        _require(r["budget_tokens"] == budget, f"{path}: budget differs from manifest")
        if spec.turns == 1 and case["prompt_tokens"]:
            _require(r["input_tokens"] == trajectories * case["prompt_tokens"],
                     f"{path}: prompt size differs from manifest")
        r.update(prompt_target=case["prompt_tokens"], budget_pattern=case["output_tokens"],
                 tool_wait_ms=case["tool_wait_ms"])


def build(sources: list[Path], out: Path):
    rows = []
    for source in sources:
        data = json.loads((source / "summary.json").read_text(encoding="utf-8-sig"))
        _require(isinstance(data, list) and data, f"{source}: empty or invalid summary")
        manifest = source / "manifest.json"
        if manifest.is_file():
            _from_manifest(data, manifest)
        history = source / "timeline.json.gz"
        if history.is_file():
            with gzip.open(history, "rt", encoding="utf-8") as stream:
                timeline = json.load(stream)
            _require(len(timeline) == len(data) and set(timeline) == {str(r["window"]) for r in data},
                     f"{source}: timeline and summary windows differ")
            for r in data:
                r["_timeline"] = timeline[str(r["window"])]
        rows.extend(data)
    return build_view(out, rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path, nargs="+")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    try:
        pairs, groups = build(args.runs, args.out)
    except (ValueError, KeyError, TypeError, OSError) as exc:
        parser.error(str(exc))
    print(f"{len(pairs)} matched quartets, {len(groups)} conditions -> {args.out}")


if __name__ == "__main__":
    main()
