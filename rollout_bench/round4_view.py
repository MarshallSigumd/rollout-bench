"""Portable fourth-round experiment explorer, built only from audited summaries."""

from __future__ import annotations

import json
import math
from collections import defaultdict

from .study4 import ARMS

# Only these scalar metrics reach the offline page. Caches, prompts, answer text,
# arbitrary host traces and device identifiers remain outside the presentation.
_SECTIONS = {
    "吞吐与调度": [
        ("output_tokens_s", "输出吞吐", "token/s"),
        ("makespan_s", "整批耗时", "秒"),
        ("trajectories_s", "轨迹吞吐", "条/秒"),
        ("scheduled_steps", "调度步数", "步"),
        ("output_per_step", "每步有效输出", "token/步"),
        ("steps_s", "平均步速", "步/秒"),
        ("active_mean", "每步调度请求数", "条"),
        ("tail_active_mean", "末 20% 步并行度", "条"),
        ("decision_ms", "决策总耗时", "ms"),
        ("client_cpu_ms", "客户端进程 CPU 用时", "ms"),
        ("affinity_moves", "按前缀改序", "次"),
        ("extra_live_matches", "额外前缀匹配", "块次"),
        ("admission_deferrals", "推迟准入", "次"),
        ("admission_backfills", "回填", "次"),
        ("gpu_util_pct_mean", "GPU 平均利用率", "%"),
        ("gpu_memory_used_mib_peak", "整卡显存峰值", "MiB"),
        ("gpu_clock_mhz", "窗口开始前 GPU 频率", "MHz"),
        ("gpu_temperature_c", "窗口开始前 GPU 温度", "℃"),
        ("gpu_power_w", "窗口开始前 GPU 功率", "W"),
        ("memory_stall_fraction", "主机内存完全阻塞占比", "%"),
    ],
    "等待与公平": [
        ("short_p95_ms", "短预算就绪至完成 P95", "ms"),
        ("short_queue_p95_ms", "短预算排队 P95", "ms"),
        ("long_p95_ms", "长预算就绪至完成 P95", "ms"),
        ("client_queue_ms_p95", "客户端排队 P95", "ms"),
        ("max_queue_ms", "客户端最长排队", "ms"),
        ("group_span_p95_ms", "同题完成跨度 P95", "ms"),
        ("ready_latency_ms_p95", "就绪至完成 P95", "ms"),
        ("max_bypassed", "最多被越过", "次"),
        ("max_observed_wait_ms", "决策中最长等待", "ms"),
        ("ttft_ms_p95", "发出至首个 token P95", "ms"),
        ("tpot_ms_p95", "每个后续 token P95", "ms"),
        ("last_gap_ms", "最后两条完成间隔", "ms"),
    ],
    "前缀与容量": [
        ("prefill_tokens", "实际预填充", "token"),
        ("duplicate_prefill_tokens", "首轮重复预填充", "token"),
        ("first_reuse_rate", "首轮输入复用率", "%"),
        ("sibling_yield", "同题特有前缀利用率", "%"),
        ("actual_mean", "平均活跃", "块"),
        ("kv_active_blocks_peak", "引擎实际活跃峰值", "块"),
        ("admission_reserved_peak", "客户端预留峰值", "块"),
        ("native_demand_peak", "按序提交时理论需求峰值", "块"),
        ("evicted_blocks", "窗口内淘汰", "块次"),
        ("hits_live", "活跃块复用", "块次"),
        ("hits_idle", "空闲块取回", "块次"),
        ("preemptions", "抢占", "次"),
        ("rescheduled_tokens", "抢占重调", "token"),
        ("replay_prefill_tokens", "预填充重调", "token"),
    ],
    "跨轮历史": [
        ("history_tokens", "历史总量", "token"),
        ("history_reuse_rate", "历史复用率", "%"),
        ("history_refill_tokens", "历史补算", "token"),
        ("block_history_hit_tokens", "历史命中", "token"),
        ("block_replaced_miss_tokens", "原块已被覆盖", "token"),
        ("block_resident_miss_tokens", "原块仍在但未命中", "token"),
        ("block_tail_miss_tokens", "末段边界", "token"),
        ("block_apc_off_miss_tokens", "APC 关闭的未命中", "token"),
    ],
    "工作量与评分": [
        ("requests", "模型调用", "次"),
        ("completed_trajectories", "完成轨迹", "条"),
        ("input_tokens", "实际输入", "token"),
        ("budget_tokens", "生成预算", "token"),
        ("output_tokens", "实际输出", "token"),
        ("stopped", "自然结束", "次"),
        ("capped", "以 length 结束", "次"),
        ("first_format_errors", "首轮格式错误", "条"),
        ("first_reward_mean", "首轮得分率", "%"),
        ("reward_mean", "末轮得分率", "%"),
        ("informative_groups", "组内得分有差异", "组"),
        ("corrected_count", "改答得分", "条"),
        ("regressed_count", "改答失分", "条"),
    ],
}
_METRICS = {k: u for metrics in _SECTIONS.values() for k, _, u in metrics}
_META = ("job", "design", "scenario", "description", "model", "pool", "apc", "fixed",
         "groups", "samples_per_prompt", "turns", "concurrency", "tool_wait_ms")


def _arm(row):
    result = {}
    native = row.get("route") in ("room", "unique", "clustered")
    for key, unit in _METRICS.items():
        if ((key == "native_demand_peak" and not native)
                or (key == "admission_reserved_peak" and native)):
            continue
        value = row.get(key)
        if key == "output_per_step":
            value = row["output_tokens"] / row["scheduled_steps"]
        elif key == "steps_s":
            value = row["scheduled_steps"] / row["makespan_s"]
        if value is not None:
            if not math.isfinite(value):
                raise ValueError("Non-finite dashboard value in " + key)
            if unit == "%" and key != "gpu_util_pct_mean":
                value *= 100
            result[key] = value
    result.update(route=row.get("route"), reasons=dict(sorted((row.get("reasons") or {}).items())))
    return result


def _verified(row):
    calls = row["requests"]
    completed = row["completed_trajectories"]
    return (row["audit_pass"] is True
            and calls == row["planned_requests"] == row["successful_requests"]
            and completed == row["planned_trajectories"] == row["groups"] * row["samples_per_prompt"]
            and calls == completed * row["turns"] == row["stopped"] + row["capped"]
            and not row["failed_requests"] and not row["skipped_requests"]
            and 0 < row["output_tokens"] <= row["budget_tokens"]
            and math.isclose(row["output_tokens_s"], row["output_tokens"] / row["makespan_s"])
            and (not row["fixed"] or
                 (row["output_tokens"] == row["budget_tokens"] and row["capped"] == calls)))


def _cases(rows):
    """Pair by repeat, never by file or arrival order. No partial ranking."""
    grouped = defaultdict(lambda: defaultdict(dict))
    for row in rows:
        design = row["design"]
        if design == "calibration":
            continue
        key = row["job"], row["scenario"]
        bucket = grouped[key][row["repeat"]]
        arm = row["strategy"]
        if arm in bucket or arm not in ARMS[design]:
            raise ValueError(f"Duplicate or unexpected arm {key} {arm}")
        bucket[arm] = row
    if not grouped:
        raise ValueError("At least one strategy comparison is required")
    result = []
    # Different filesystems enumerate job folders in different orders.
    for key, repeats in sorted(grouped.items()):
        first = next(iter(next(iter(repeats.values())).values()))
        entry = {k: first[k] for k in _META}
        arms = ARMS[entry["design"]]
        entry.update(arms=arms, batches=[], warnings=0, verified=True)
        for rep, by_arm in sorted(repeats.items()):
            if set(by_arm) != set(arms):
                raise ValueError(f"Incomplete arm set {key} {rep}")
            # Natural multi-turn input can differ even with identical initial plans.
            same = ("plan_hash", "budget_tokens", "requests")
            if entry["fixed"]:
                same += ("input_tokens", "output_tokens", "capped")
            if len({tuple(r[f] for f in same) for r in by_arm.values()}) != 1:
                entry["verified"] = False
            data = {}
            for arm in arms:
                row = by_arm[arm]
                if any(row[f] != entry[f] for f in _META):
                    raise ValueError(f"Mixed experiment conditions {key} {rep}")
                entry["verified"] &= _verified(row)
                entry["warnings"] += bool(row.get("warnings"))
                data[arm] = _arm(row)
            entry["batches"].append(dict(rep=rep, data=data))
        entry["compare"] = bool(entry["verified"] and entry["fixed"] and entry["design"] != "pilot")
        result.append(entry)
    return sorted(result, key=lambda c: (c["job"] != "main-qwen", c["job"],
                                         c["scenario"] != "four", c["scenario"]))


def render(rows):
    """Return a self-contained, UTF-8 HTML document with no network dependency."""
    data = json.dumps(dict(cases=_cases(rows), sections=_SECTIONS), ensure_ascii=False,
                      separators=(",", ":"), allow_nan=False)
    # JSON is read as inert text. In particular no user-supplied label can close
    # the script element, introduce a resource URL or execute as HTML.
    data = data.replace("<", "\\u003c").replace(">", "\\u003e").replace("&", "\\u0026")
    return _PAGE.replace("@@PAYLOAD@@", data)


_PAGE = r"""<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'; script-src 'unsafe-inline'; base-uri 'none'; form-action 'none'">
<title>共享前缀调度 · RolloutBench 04</title>
<style>
:root{--bg:#f4f6f7;--paper:#fff;--ink:#132c34;--sub:#526974;--rule:#dce4e6;--soft:#f2f6f6;
 --teal:#006d64;--mint:#e1f4ed;--rust:#ad3f25;--peach:#fff1e8;--blue:#48688c;--other:#a0b5c1}
*{box-sizing:border-box}
body{margin:0;color:var(--ink);background:var(--bg);font:14px/1.56 "Segoe UI","Microsoft YaHei UI",sans-serif;font-variant-numeric:tabular-nums}
button,select{font:inherit;color:inherit;cursor:pointer;border:1px solid var(--rule);border-radius:8px;background:var(--paper);padding:6px 10px;min-height:36px}
select{max-width:100%;text-overflow:ellipsis}
button:hover,select:hover{border-color:#729b9b}
:focus-visible{outline:3px solid #df890a;outline-offset:2px}
button[aria-pressed=true]{background:var(--mint);color:var(--teal);border-color:#94cdbc;font-weight:650}
h1,h2,h3,p{margin:0}
h1{font-size:clamp(25px,3vw,36px);letter-spacing:-.5px;line-height:1.35}
h2{font-size:20px;line-height:1.4}h3{font-size:16px}
small,.note{font-size:12px;color:var(--sub);line-height:1.7}
.num{font-family:Consolas,"Liberation Mono",monospace;letter-spacing:-.2px}
.wrap{max-width:1460px;padding:0 clamp(14px,3.5vw,54px);margin:auto}
header{background:#11323b;color:white;border-bottom:4px solid #4eb9a9}
header .wrap{display:flex;gap:16px 38px;justify-content:space-between;align-items:center;padding-top:24px;padding-bottom:26px}
.brand{color:#9de9dd;text-transform:uppercase;letter-spacing:2px;display:flex;gap:10px;align-items:center;font-size:12px;font-weight:650;margin-bottom:8px}
.logo{display:grid;align-items:end;grid-template-columns:repeat(3,5px);gap:3px;height:18px}
.logo i{background:#76ddc3;border-radius:1px;height:8px}.logo i:nth-child(2){height:13px}.logo i:nth-child(3){height:18px}
#totals{display:flex;flex-wrap:wrap;gap:10px 28px;justify-content:flex-end}
#totals strong{font-size:23px;font-weight:600;display:block}
#totals small{color:#bfd3d7}
nav,.row,.tags{display:flex;flex-wrap:wrap;align-items:center;gap:8px}
nav{padding:18px 0;justify-content:space-between}
nav button{padding:8px 14px;font-weight:600}
nav button[aria-pressed=true]{background:#123f46;color:white;border-color:#123f46}
.layout{display:grid;grid-template-columns:clamp(224px,22vw,285px) minmax(0,1fr);gap:18px;align-items:start}
.panel{border:1px solid var(--rule);border-radius:13px;background:var(--paper);padding:19px 21px;min-width:0}
aside.panel{padding:14px 10px;position:sticky;top:10px;max-height:calc(100vh - 20px);display:flex;flex-direction:column}
.asidehead{padding:0 5px 10px}#filter{width:100%;margin-top:10px}
#rail{overflow:auto;scrollbar-width:thin;padding-right:2px;scroll-padding:8px}
.case{display:block;text-align:left;width:100%;line-height:1.4;padding:10px;border-color:transparent}
.case small{display:block;font-size:11.5px;font-weight:400;margin-top:3px}
.case+.case{margin-top:4px}
.case .num{display:block;font-size:13px;font-weight:bold;margin-top:4px}
main{display:grid;grid-template-columns:minmax(0,1fr);gap:14px}
.top{display:flex;justify-content:space-between;align-items:center;gap:12px;flex-wrap:wrap}
.title{display:flex;gap:4px;flex-direction:column}
.badge{font-size:12px;display:inline-block;border-radius:5px;padding:3px 7px;background:var(--soft);color:var(--sub)}
.tag{background:var(--mint);color:var(--teal)}
.good{color:var(--teal)}.bad{color:var(--rust)}
.tags{margin-top:12px;gap:6px}
#condition{font-size:13px;color:var(--sub);padding:10px 0 0;line-height:1.6}
#condition.warn{color:#8b4720}
#kpis{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));margin:18px 0 0;border-top:1px solid var(--rule);padding-top:16px}
.kpi{padding:0 15px;border-left:1px solid var(--rule)}
.kpi:first-child{padding-left:0;border:0}.kpi:last-child{padding-right:0}
.kpi strong{display:block;font-size:clamp(21px,2.3vw,31px);line-height:1.5}
.kpi span{font-size:13px;font-weight:550}
#metrics{max-width:min(100%,300px)}
#plot{display:grid;gap:12px;margin:22px 0}
.bar{display:grid;grid-template-columns:122px minmax(12px,1fr) minmax(80px,auto);align-items:center;gap:14px}
.rail{height:14px;background:#eff3f5;border-radius:3px;overflow:hidden}
.fill{height:100%;background:var(--other);border-radius:3px}
.ref .fill{background:var(--blue)}.focus .fill{background:#098477}
.focus{font-weight:bold;color:var(--teal)}
.ref{color:#355985;font-weight:600}
.number{text-align:right}
#pair{border-top:1px solid var(--rule);padding-top:15px}
.runs{display:grid;grid-template-columns:repeat(auto-fit,minmax(68px,1fr));gap:5px;margin:10px 0}
.runs button{font:600 13px/1.3 Consolas,monospace;background:var(--mint);border-color:transparent}
.runs .bad{background:var(--peach)}.runs small{display:block;font-size:11px;margin-bottom:3px;font-weight:400}
.runs button[aria-pressed=true]{border-color:#427667;box-shadow:inset 0 0 0 1px #427667}
.numbers{margin-top:13px;overflow:auto}
table{border-collapse:separate;border-spacing:0;width:100%;white-space:nowrap;font-size:13px}
td,th{padding:9px 11px;text-align:right;border-bottom:1px solid var(--rule)}
td:first-child,th:first-child{padding-left:6px;background:white;text-align:left;position:sticky;left:0;z-index:1}
thead th,thead th:first-child{background:var(--soft);font-weight:600}
tbody td{font-family:Consolas,"Liberation Mono",monospace}
tbody th{font-weight:500}tbody tr:last-child>*{border:0}
tbody tr:hover>*{background:#f1f6f7}
td.focus,th.focus{background:#edf8f4}
td small{font:12px "Segoe UI","Microsoft YaHei",sans-serif}
#routes{display:flex;flex-wrap:wrap;gap:7px;margin:10px 0}
#routes span{background:var(--soft);border-radius:6px;padding:5px 10px;font-size:13px}
#routes b{margin-left:7px}
#mix{display:grid;gap:12px;margin:16px 0}
.stack{display:flex;height:19px;border-radius:3px;overflow:hidden;background:var(--soft)}
#legend{margin:10px 0;display:flex;flex-wrap:wrap;gap:4px 15px}
.swatch{width:10px;height:10px;display:inline-block;border-radius:2px;margin-right:5px}
details>summary{cursor:pointer;margin-bottom:4px;font-weight:600;font-size:15px}
details p+p{margin-top:7px}
footer{margin:18px 0 30px;text-align:center;font-size:12px;color:var(--sub)}
[hidden]{display:none!important}
@media(max-width:990px){
 header .wrap{flex-wrap:wrap;padding-top:16px;padding-bottom:16px}
 #totals{justify-content:flex-start}#totals strong{font-size:18px}
 .layout{grid-template-columns:minmax(0,1fr);gap:12px}
 aside.panel{position:static;display:block;max-height:none}
 .asidehead{display:flex;align-items:center;justify-content:space-between}
 #filter{width:auto;margin-top:0}
 #rail{display:flex;gap:4px}
 .case{flex:0 0 205px}
 .case+.case{margin:0}
}
@media(max-width:620px){
 body{font-size:13px}.panel{padding:14px}.bar{grid-template-columns:94px minmax(8px,1fr) 75px;gap:5px}
 .wrap{padding-left:10px;padding-right:10px}h2{font-size:18px}
 nav{padding:12px 0}nav button{padding:5px 8px}
 #totals{gap:12px}#totals strong{font-size:16px}
 #kpis{grid-template-columns:1fr 1fr;gap:11px}
 .kpi,.kpi:first-child{padding:0;border:0}.kpi:first-child{grid-column:1/-1}
 .kpi strong{font-size:22px}.kpi:first-child strong{font-size:25px}
 .note,small{font-size:11.5px}
}
@media print{
 .layout{display:block}.panel{break-inside:avoid;border:0;padding:10px 0}
 aside.panel,nav,#mainnav,footer{display:none}
 *{print-color-adjust:exact}
 .numbers{overflow:visible}table{font-size:10px}td,th{padding:5px}
}
</style>
</head>
<body>
<header><div class="wrap">
 <div><div class="brand"><span class="logo" aria-hidden="true"><i></i><i></i><i></i></span>RolloutBench &nbsp; / &nbsp; 04</div>
 <h1>共享前缀调度实验</h1></div>
 <div id="totals" aria-label="当前实验类型的合计"></div>
</div></header>
<div class="wrap">
 <nav id="mainnav" aria-label="实验类型">
 <div class="row" id="tabs"></div>
 <label>自适应策略对照 &nbsp;<select id="base"></select></label>
 </nav>
 <div class="layout">
 <aside class="panel"><div class="asidehead">
 <h3>实验场景 <small id="count"></small></h3>
 <select aria-label="筛选场景" id="filter"></select></div>
 <div id="rail" aria-label="场景列表"></div></aside>
 <main>
 <noscript>此离线看板需要浏览器启用 JavaScript。</noscript>
 <section class="panel" aria-live="polite">
 <div class="top"><div class="title"><small id="series"></small><h2 id="name"></h2></div>
 <label>重复 &nbsp;<select id="rep"></select></label></div>
 <div id="facts" class="tags"></div><div id="condition"></div><div id="kpis"></div>
 </section>
 <section class="panel">
 <div class="top"><div><h3 id="plotTitle"></h3><small id="plotUnit"></small></div>
 <select id="metrics" aria-label="图表指标"></select></div>
 <div id="plot"></div><div id="pair"></div>
 </section>
 <section class="panel" id="components">
 <h3>逐项消融</h3>
 <p class="note">每行只比较相邻版本。按题静态排列作为独立参照，使用相同的容量上限。</p>
 <div class="numbers" id="componentTable"></div>
 </section>
 <section class="panel" id="history">
 <div class="top"><h3>跨轮历史去向</h3><small>各项按实际历史长度加权</small></div>
 <div id="legend" class="note"></div><div id="mix"></div>
 <div class="numbers" id="historyTable"></div>
 <p class="note">历史补算包含四类未命中。原块仍在时，更早的前缀断开也可能导致未命中。边界部分含末次采样或未形成完整块的位置。</p>
 </section>
 <section class="panel">
 <div class="top"><h3>自适应策略的选择</h3><small id="route"></small></div>
 <div id="routes"></div><p id="why" class="note"></p>
 </section>
 <section class="panel">
 <div class="top"><h3>各策略实测详情</h3><select id="section" aria-label="指标分组"></select></div>
 <p class="note" id="tableNote"></p><div class="numbers" id="table"></div>
 </section>
 <section class="panel"><h3>工作量与结束原因</h3>
 <div class="numbers" id="work"></div><p id="workNote" class="note"></p>
 </section>
 <details class="panel"><summary>如何读这组实验</summary>
 <p>每个窗口执行一种策略。按相同任务、同一重复序号配对，保留每组的独立时钟。图中速度为输出量除以整批耗时，覆盖发送前等待、推理及工具等待。</p>
 <p>全部重复模式下，条形图和实测详情均为逐窗口中位数。吞吐变化先算每组自适应吞吐除以对照吞吐再减一，最后取中位数。不同条件的运行次数可能不同，少量重复只支持探索性比较。</p>
 <p>短预算指当前窗口内最小的声明生成上限。P95 覆盖请求就绪、排队和执行。重调只计引擎再次调度的位置，无法直接折算为总耗时。调度决策耗时包括候选比较和记录准备。</p>
 <p>固定组要求逐请求达到相同预算。自然停止会改变生成长度、下一轮历史与得分，保留实际数值，不计算加速比例。奖励依赖末行格式与数值验证，只能用于采样诊断。采集器开销校准另列于研究报告。</p>
 </details>
 </main>
 </div>
 <footer>RolloutBench &nbsp; / &nbsp; 第四轮研究 &nbsp; · &nbsp; 本页含全部展示数据，可离线查看</footer>
</div>
<script id="archive" type="application/json">@@PAYLOAD@@</script>
<script>
'use strict';
const $ = id => document.getElementById(id);
const {cases, sections} = JSON.parse($('archive').textContent);
const metrics = Object.values(sections).flat();
const names = {baseline:'原始基线', kv:'KV 准入', span:'长请求优先', affinity:'前缀亲和',
               adaptive:'自适应', gate:'条件启用', fair:'加入等待保护', static:'按题静态排列'};
const designs = {main:'五策略对比', ablation:'组件消融', pilot:'开发试验'};
const models = {qwen:'Qwen2.5 · 0.5B', smol:'SmolLM2 · 135M'};
const routes = {unique:'独立前缀，按序提交', room:'容量充足，按序提交',
                clustered:'已按题排列，按序提交', reserve:'容量准入，逐次选取'};
const reasons = {span:'按预算', full:'等待容量', parallel:'增加并行', prefill:'节省预填充',
                 critical:'关键长任务', lane:'短请求优先', age:'等待保护', drain:'等待释放',
                 history:'暂缓新题以保护历史', resume:'恢复后续轮次', room:'容量充足',
                 unique:'独立前缀', clustered:'已成组'};
const hist = [
 ['block_history_hit_tokens','命中','#098477'],
 ['block_replaced_miss_tokens','已被覆盖','#d55c37'],
 ['block_resident_miss_tokens','仍在但未命中','#e7ad4e'],
 ['block_tail_miss_tokens','末段边界','#688cb1'],
 ['block_apc_off_miss_tokens','APC 关闭','#9f9da7']
];
const labels = parts => Object.prototype.hasOwnProperty.call(parts[0],parts[1]) ? parts[0][parts[1]] : parts[1];
const txt = s => String(s).replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const number = new Intl.NumberFormat('zh-CN',{maximumFractionDigits:2});
const fmt = x => Number.isFinite(x) ? number.format(x) : '—';
const signed = x => Number.isFinite(x) ? (x>0?'+':'') + x.toFixed(2) + '%' : '—';
const tone = x => x>0 ? 'good' : x<0 ? 'bad' : '';
const option = (k,s) => `<option value="${txt(k)}">${txt(s)}</option>`;
const model = c => labels([models,c.model]);
const suffix = c => `${model(c)} · ${c.pool} 块 · APC ${c.apc==='on'?'开':'关'}`;
const cls = arm => arm==='adaptive'?'focus':arm===base?'ref':'';
const available = (batches,key) => batches.some(b=>Object.values(b.data).some(r=>Number.isFinite(r[key])));
function median(a) {
 if (!a.length || !a.every(Number.isFinite)) return null;
 const v = a.slice().sort((x,y)=>x-y), i = v.length>>1;
 return v.length%2 ? v[i] : (v[i-1]+v[i])/2;
}
function value(batches, arm, key) {return median(batches.map(b=>b.data[arm][key]));}
function sum(batches, arm, key) {
 const v = batches.map(b=>b.data[arm][key]);
 return v.every(Number.isFinite) ? v.reduce((a,b)=>a+b,0) : null;
}
function delta(batches, target, other, key) {
 // No ratios when a denominator is zero, a field is absent or a repeat is missing.
 return median(batches.map(b=>{
  const x=b.data[target][key], y=b.data[other][key];
  return Number.isFinite(x) && y>0 ? 100*(x/y-1) : null;
 }));
}
function contrast(c, other) {
 return c.compare ? delta(c.batches, 'adaptive', other, 'output_tokens_s') : null;
}
function grid(head, body) {
 return '<table><thead><tr>'+head.map(([v,k])=>`<th scope="col" class="${cls(k)}">${v}</th>`).join('')+
 '</tr></thead><tbody>'+body.map(([label,cells])=>`<tr><th scope="row">${label}</th>${cells.map(
  ([v,k])=>`<td class="${cls(k)}">${v}</td>`).join('')}</tr>`).join('')+'</tbody></table>';
}
function byArm(c, heading, metrics, read) {
 return grid([[heading], ...c.arms.map(a=>[names[a],a])],metrics.map(([key,name,unit])=>
  [name+` <small>${unit}</small>`, c.arms.map(a=>[fmt(read(a,key)),a])]));
}
const types = Object.keys(designs).filter(d=>cases.some(c=>c.design===d));
const filters = {all:'全部场景', down:'自适应吞吐下降', natural:'自然停止', multi:'多轮交互'};
let design,base,group,selected,metric='output_tokens_s',section=Object.keys(sections)[0],rep=0;
function openDesign(d) {
 design=d;
 group=cases.filter(c=>c.design===d);
 base=d==='main'?'baseline':'affinity';
 const all=group.flatMap(c=>c.batches.flatMap(b=>Object.values(b.data)));
 $('totals').innerHTML=[[group.length,'个实验条件'],[all.length,'个窗口'],
   [all.reduce((s,r)=>s+r.requests,0),'次调用'],[all.reduce((s,r)=>s+r.output_tokens,0),'个输出 token']].map(
    ([n,t])=>`<div><strong class="num">${fmt(n)}</strong><small>${t}</small></div>`).join('');
 $('tabs').innerHTML=types.map(k=>`<button data-tab="${k}" aria-pressed="${d===k}">${designs[k]}</button>`).join('');
 $('base').innerHTML=group[0].arms.filter(a=>a!=='adaptive').map(k=>option(k,names[k])).join('');
 $('base').value=base;
 const first=group.find(c=>c.scenario==='four'&&c.model==='qwen'&&c.apc==='on'&&c.pool===148)||group[0];
 selected=first;
 updateFilters('all');
 pick(selected);
}
function shown(key) {
 return group.filter(c=>key==='all'||key==='down'&&contrast(c,base)<0||
  key==='natural'&&!c.fixed||key==='multi'&&c.turns>1);
}
function updateFilters(key) {
 const present=Object.keys(filters).filter(k=>shown(k).length>0);
 $('filter').innerHTML=present.map(k=>option(k,filters[k]+` (${shown(k).length})`)).join('');
 $('filter').value=present.includes(key)?key:'all';
}
function list() {
 const show=shown($('filter').value);
 $('count').textContent=show.length+' / '+group.length;
 $('rail').innerHTML=show.map(c=>{
  const rate=contrast(c,base);
  const label=!c.verified?'需复核':!c.fixed?'自然停止':!c.compare?'开发试验':signed(rate)+' 吞吐';
  return `<button data-index="${group.indexOf(c)}" class="case" aria-pressed="${c===selected}">
   ${txt(c.description)}<small>${txt(suffix(c))} · ${c.batches.length} 组</small>
   <span class="num ${tone(rate)}">${label}</span></button>`;
 }).join('');
 const active=$('rail').querySelector('[aria-pressed="true"]');
 if(active){
  const rail=$('rail'), a=active.getBoundingClientRect(), r=rail.getBoundingClientRect();
  if(a.bottom>r.bottom||a.top<r.top)rail.scrollTop+=a.top-r.top;
  if(a.right>r.right||a.left<r.left)rail.scrollLeft+=a.left-r.left;
 }
}
function pick(c) {
 selected=c;rep=0;list();
 $('rep').innerHTML=option(0,'全部 '+c.batches.length+' 组')+c.batches.map(b=>option(b.rep,'第 '+b.rep+' 组')).join('');
 const enabled=Object.entries(sections).map(([title,rows])=>
  [title,rows.filter(([k])=>available(c.batches,k))]).filter(([title,m])=>m.length&&(c.turns>1||title!=='跨轮历史'));
 if(!enabled.some(([k,m])=>m.some(([v])=>v===metric)))metric='output_tokens_s';
 if(!enabled.some(([k])=>k===section))section=enabled[0][0];
 $('metrics').innerHTML=enabled.map(([name,m])=>`<optgroup label="${name}">${m.map(
  ([key,text])=>option(key,text)).join('')}</optgroup>`).join('');
 $('metrics').value=metric;
 $('section').innerHTML=enabled.map(([t])=>option(t,t)).join('');
 $('section').value=section;
 refresh();
}
function kpi(label,v,caption,color='') {
 return `<div class="kpi"><span>${label}</span><strong class="num ${color}">${v}</strong><small>${caption}</small></div>`;
}
function summary(c,bs) {
 const x='adaptive', y=base, label=names[y];
 const val=(a,k)=>value(bs,a,k);
 const rate=k=>delta(bs,x,y,k);
 const med=k=>fmt(val(y,k))+' → '+fmt(val(x,k));
 const cost=val(x,'short_p95_ms')!=null?'short_p95_ms':'ready_latency_ms_p95';
 $('name').textContent=c.description;
 $('series').textContent=designs[design]+'  /  '+c.job+'  /  '+c.scenario;
 const facts=[suffix(c),`${c.groups} 题 × ${c.samples_per_prompt} 次采样`,
    `${c.turns} 轮`,'并发 '+c.concurrency,c.fixed?'固定输出':'自然停止'];
 if(c.turns>1)facts.push('环境等待 '+fmt(c.tool_wait_ms)+' ms');
 $('facts').innerHTML=facts.map(v=>`<span class="badge">${txt(v)}</span>`).join('');
 let notice=!c.verified?'完整性或工作量检查未通过，已关闭提速比较。':
   !c.fixed?'自然停止会改变实际生成长度。以下仅展示实测值，所有重复均不计入加速结论。':
   !c.compare?'开发试验仅用于校准，未纳入正式速度比较。':
   `每策略每组均完成 ${fmt(bs[0].data[x].requests)} 次调用，逐请求足量生成，合计 ${fmt(bs[0].data[x].output_tokens)} 个输出 token。`;
 if(c.warnings) notice+=' 本场景共有 '+c.warnings+' 个窗口带采集提示。';
 $('condition').textContent=notice;
 $('condition').className=c.compare&&!c.warnings?'':'warn';
 if(!c.compare){
  $('kpis').innerHTML=[['output_tokens','实际输出','token'],['capped','length 结束','次'],
   [c.turns>1?'history_refill_tokens':'stopped',c.turns>1?'历史补算':'自然结束',c.turns>1?'token':'次']].map(
    ([key,title,unit])=>kpi('自适应 · '+title,fmt(sum(bs,x,key)),unit+' 合计，'+label+' '+fmt(sum(bs,y,key)))).join('');
  return;
 }
 const last=c.turns>1?'history_refill_tokens':'scheduled_steps';
 $('kpis').innerHTML=kpi('自适应相对'+label+'的吞吐',signed(rate('output_tokens_s')),med('output_tokens_s')+' token/s',tone(rate('output_tokens_s')))+
  kpi((cost==='short_p95_ms'?'短请求':'全部请求')+'就绪 P95',signed(rate(cost)),med(cost)+' ms',tone(-rate(cost)))+
  kpi(c.turns>1?'历史补算':'调度步数',fmt(val(x,last)),(c.turns>1?'token':'步')+'，'+label+' '+fmt(val(y,last)));
}
function plot(c,bs) {
 const [,title,unit]=metrics.find(m=>m[0]===metric);
 const vals=c.arms.map(a=>value(bs,a,metric));
 const scale=Math.max(...vals.filter(Number.isFinite),0)||1;
 $('plotTitle').textContent=title;
 $('plotUnit').textContent=(rep?'第 '+rep+' 组实测':'各策略窗口中位数')+' · '+unit+'  /  对照为'+names[base];
 $('plot').innerHTML=c.arms.map((a,i)=>`<div class="bar ${cls(a)}"><span>${names[a]}</span>
  <div class="rail"><div class="fill" style="width:${100*(vals[i]??0)/scale}%"></div></div>
  <span class="number num">${fmt(vals[i])}</span></div>`).join('');
 const area=$('pair');
 if(!c.compare){
   area.innerHTML='<p class="note">条形图展示各策略实测值。工作量、结束原因和得分详见下方表格。</p>';
   return;
 }
 const valsByRep=c.batches.map(b=>delta([b],'adaptive',base,'output_tokens_s'));
 const w=valsByRep.filter(x=>x>0).length, n=valsByRep.length;
 area.innerHTML=`<div class="top"><b>逐组吞吐变化 · 自适应相对${names[base]}</b>
   <small>更快 ${w} / ${n} 组　最差 ${signed(Math.min(...valsByRep))}　中位 ${signed(median(valsByRep))}</small></div>
   <div class="runs">${valsByRep.map((x,i)=>`<button class="${tone(x)}" data-rep="${c.batches[i].rep}"
    aria-pressed="${rep===c.batches[i].rep}"><small>第 ${c.batches[i].rep} 组</small>${signed(x)}</button>`).join('')}</div>
   <div class="note">点击组号查看该组实测，再点一次恢复全部。配对变化先逐组计算，再取中位数。负数表示自适应在该组更慢。</div>`;
}
function components(c,bs) {
 $('components').hidden=design!=='ablation';
 if(design!=='ablation')return;
 const steps=[['affinity','span','引入前缀亲和'],['gate','affinity','按条件启用'],
              ['fair','gate','保护等待任务'],['adaptive','fair','保护历史'],
              ['adaptive','static','完整策略与静态分组']];
 const fields=[['decision_ms','决策 ms']];
 if(c.compare)fields.unshift(['output_tokens_s','吞吐变化']);
 if(available(bs,'short_p95_ms'))fields.push(['short_p95_ms','短预算 P95 ms']);
 if(c.turns>1)fields.push(['history_refill_tokens','补算 token']);
 fields.push(['preemptions','抢占次数']);
 $('componentTable').innerHTML=grid([['对照 → 新版本'],...fields.map(m=>[m[1]])],steps.map(([a,b,name])=>
  [name+`<br><small>${names[b]} → ${names[a]}</small>`,fields.map(([k])=>{
   if(k==='output_tokens_s'){
    const change=delta(bs,a,b,k);
    return [`<b class="${tone(change)}">${signed(change)}</b>`];
   }
   return [fmt(value(bs,b,k))+' → '+fmt(value(bs,a,k))];
  })]));
}
function histories(c,bs) {
 $('history').hidden=c.turns===1;
 if(c.turns===1)return;
 $('legend').innerHTML=hist.map(([,label,color])=>`<span><i class="swatch" style="background:${color}"></i>${label}</span>`).join('');
 $('mix').innerHTML=c.arms.map(a=>{
  const total=sum(bs,a,'history_tokens');
  const fractions=hist.map(([k])=>sum(bs,a,k));
  if(!total||!fractions.every(Number.isFinite)||fractions.reduce((s,v)=>s+v,0)!==total)
   return `<div>${names[a]} · 未能对齐全部历史位置</div>`;
  const parts=hist.map(([,label,color],i)=>`<span style="width:${100*fractions[i]/total}%;background:${color}"
   title="${label} ${fmt(fractions[i])} token"></span>`);
  return `<div class="bar ${cls(a)}"><span>${names[a]}</span><div class="stack">${parts.join('')}</div>
   <span class="number num">${fmt(100*fractions[0]/total)}%</span></div>`;
 }).join('');
 const fields=[['history_tokens','历史长度'],...hist,['history_refill_tokens','补算合计']];
 $('historyTable').innerHTML=byArm(c,'合计 token',fields.map(([k,label])=>[k,label,'']),(a,k)=>sum(bs,a,k));
}
function explain(bs) {
 const arms=bs.map(b=>b.data.adaptive), counts=new Map();
 for(const r of arms) for(const [k,v] of Object.entries(r.reasons))counts.set(k,(counts.get(k)||0)+v);
 $('route').textContent=Array.from(new Set(arms.map(r=>labels([routes,r.route])||'未记录'))).join(' / ');
 $('routes').innerHTML=[...counts].sort((a,b)=>b[1]-a[1]).map(([k,v])=>
   `<span>${txt(labels([reasons,k]))}<b class="num">${fmt(v)}</b></span>`).join('');
 const native=value(bs,'adaptive','native_demand_peak'), held=value(bs,'adaptive','admission_reserved_peak');
 const actual=value(bs,'adaptive','kv_active_blocks_peak');
 const peak=native!=null?'按序提交的理论需求峰值 '+fmt(native)+' 块。该值按全部在途请求的声明上限估计，可以超过物理容量。按序提交仍可能发生抢占。':
   '客户端预留峰值 '+fmt(held)+' 块。';
 $('why').textContent='以上为所选窗口决策次数之和，含推迟准入。'+peak+
   '引擎实际活跃峰值 '+fmt(actual)+' 块，可用上限 '+fmt(selected.pool)+' 块。'+
   (rep?'':'各峰值取逐窗口中位数。')+' 自适应累计抢占 '+fmt(sum(bs,'adaptive','preemptions'))+' 次，重调 '+
   fmt(sum(bs,'adaptive','rescheduled_tokens'))+' 个位置。';
}
function details(c,bs) {
 const m=sections[section].filter(([k])=>available(bs,k));
 $('tableNote').textContent=(rep?'当前窗口实测。':'所选窗口中位数。')+' 破折号表示无对应观测。';
 $('table').innerHTML=byArm(c,'观测指标',m,(a,k)=>value(bs,a,k));
 const work=sections['工作量与评分'].filter(([k])=>available(bs,k)&&
  !['first_reward_mean','reward_mean'].includes(k)&&(!c.fixed||k!=='informative_groups'));
 $('work').innerHTML=byArm(c,'所选窗口之和',work,(a,k)=>sum(bs,a,k));
 $('workNote').textContent=!c.verified?'工作量核验失败。请回看请求记录。':
   c.fixed?'固定生成采用相同上限，所有请求按预设长度结束。固定生成的得分不用于评价能力。':
   'stop 与 length 次数之和等于调用次数。少数 stop 也恰好用满预算，详见 termination.csv。切换到「工作量与评分」查看得分率。';
}
function refresh() {
 const bs=selected.batches.filter(b=>!rep||b.rep===rep);
 summary(selected,bs);plot(selected,bs);components(selected,bs);histories(selected,bs);explain(bs);details(selected,bs);
}
$('tabs').onclick=e=>{
 const btn=e.target.closest('[data-tab]');
 if(btn)openDesign(btn.dataset.tab);
};
$('base').onchange=e=>{
 base=e.target.value;
 updateFilters($('filter').value);
 const visible=shown($('filter').value);
 if(!visible.includes(selected))pick(visible[0]);else{list();refresh();}
};
$('filter').onchange=e=>pick(shown(e.target.value)[0]);
$('rail').onclick=e=>{
 const btn=e.target.closest('[data-index]');
 if(btn)pick(group[+btn.dataset.index]);
};
$('pair').onclick=e=>{
 const btn=e.target.closest('[data-rep]');
 if(!btn)return;
 const n=+btn.dataset.rep;
 rep=rep===n?0:n;
 $('rep').value=rep;refresh();
};
$('rep').onchange=e=>{rep=+e.target.value;refresh();};
$('metrics').onchange=e=>{metric=e.target.value;refresh();};
$('section').onchange=e=>{section=e.target.value;refresh();};
openDesign(types[0]);
</script>
</body>
</html>
"""
