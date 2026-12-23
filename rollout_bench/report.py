"""Portable offline HTML view of a benchmark run. No remote scripts or assets."""

from __future__ import annotations

import csv
import json
from collections import defaultdict
from html import escape
from pathlib import Path
from statistics import median

STYLE = """
*{box-sizing:border-box}body{margin:auto;max-width:1400px;padding:30px 4%;background:#f3f6f8;
color:#142d43;font:15px/1.55 system-ui,'Microsoft YaHei',sans-serif;font-variant-numeric:tabular-nums}
h1{font-size:clamp(25px,3vw,36px);margin:10px 0}h2{font-size:19px;margin:30px 0 8px}
small,p{color:#52667c}p{margin:6px 0 16px}a{color:#086662;text-underline-offset:3px}
section,details{background:white;border:1px solid #d5e1e5;border-radius:12px;margin:10px 0;padding:16px;overflow:auto}
summary{cursor:pointer;font-weight:650}table{border-collapse:collapse;width:100%;white-space:nowrap}
td,th{text-align:right;border-bottom:1px solid #e2e9ec;padding:10px 9px}td:first-child,th:first-child{text-align:left}
th{font-size:13px;color:#40586b;background:#f6f9fc}tr:hover{background:#f1faf8}
i{display:block;min-width:74px;background:#e0edec;margin:4px 0 0;height:4px;border-radius:4px}
b{display:block;height:100%;background:#138478;border-radius:4px}
.lane{display:flex;align-items:center;border-bottom:1px solid #eef1f4;min-width:460px}
.lane code{width:104px;padding:4px 0}.track{position:relative;flex:1;height:16px;
background:repeating-linear-gradient(90deg,#dbe5eb 0px,#dbe5eb 1px,transparent 1px,transparent 10%)}
.track span{position:absolute;top:0;height:100%;min-width:1px;background:#137e78;border-radius:2px}
.track span.first{background:#dc882e}.track span.bad{background:#be3844}.warn{color:#9e3817}
.tag{display:inline-block;letter-spacing:1px;color:#086662;font-size:12px;font-weight:700;margin-right:10px}
.links{display:flex;flex-wrap:wrap;gap:15px;margin:10px 0;font-size:14px}
.gain{color:#086662;font-weight:650}.loss{color:#9e3817;font-weight:650}
details:target{outline:2px solid #138478;scroll-margin-top:12px}
@media print{body{background:white;padding:0;font-size:10px}section,details{break-inside:avoid}th,td{padding:5px}}
"""


def fmt(x, scale=1, decimals=2):
    return "—" if x is None else f"{x * scale:,.{decimals}f}"


def _table(headings, body):
    header = "".join(f"<th>{name}</th>" for name in headings)
    lines = "".join("<tr>" + "".join(f"<td>{x}</td>" for x in row) + "</tr>" for row in body)
    return f"<section><table><thead><tr>{header}</tr></thead><tbody>{lines}</tbody></table></section>"


def _timeline(out: Path, row, index):
    duration = row["makespan_s"]
    lanes = defaultdict(list)
    with (out / row["folder"] / "requests.csv").open(encoding="utf-8-sig", newline="") as f:
        for call in csv.DictReader(f):
            lanes[call["trajectory"]].append(call)
    tracks = []
    for name, calls in list(lanes.items())[:48]:
        bars = []
        for call in calls:
            start = float(call["start_s"]) / duration * 100
            width = (float(call["end_s"]) - float(call["start_s"])) / duration * 100
            ttft = float(call["ttft_ms"] or 0)
            title = (f'第 {call["turn"]} 轮 · {call["output_tokens"]} tokens · '
                     f'{float(call["latency_ms"]):.1f} ms · TTFT {ttft:.1f} ms')
            if call["error"]:
                title = call["error"]
            cls = "bad" if call["error"] else ""
            bars.append(f'<span class="{cls}" style="left:{start}%;width:{width}%" title="{escape(title)}"></span>')
            if ttft:
                bars.append(f'<span class="first" style="left:{start}%;width:{ttft/duration/10}%" '
                            f'title="{escape(title)}"></span>')
        tracks.append(f'<div class="lane"><code>{escape(name)}</code><div class="track">{"".join(bars)}</div></div>')
    alerts = "".join(f'<p class="warn">{escape(msg)}</p>' for msg in row["warnings"])
    if row["failed_requests"]:
        alerts += '<p class="warn">存在失败请求，请在请求明细中查看 error 字段。</p>'
    links = {"requests.csv": "请求", "trajectories.csv": "轨迹", "samples.csv": "采样",
             "summary.json": "指标", "plan.jsonl": "输入计划", "tokens.jsonl": "实际输出 ID"}
    nav = "".join(f'<a href="{escape(row["folder"])}/{k}">{v}</a>' for k, v in links.items())
    opened = " open" if index == 0 or alerts else ""
    return (
        f'<details id="s{index}"{opened}><summary>{escape(row["scenario"])} · {escape(row["variant"])}'
        f' · 第 {row["repeat"]} 轮　{duration:.3f} 秒</summary>{alerts}'
        f'<div class="links">{nav}</div><small>0 至 {duration:.3f} 秒 · 前 {len(tracks)} 条轨迹'
        f' · 网格间隔 {duration/10:.3f} 秒</small>{"".join(tracks)}</details>'
    )


def _pair_table(rows):
    pairs = defaultdict(dict)
    for r in rows:
        if not r["failed_requests"]:
            pairs[(r["scenario"], r["repeat"])][r["variant"]] = r
    groups = defaultdict(list)
    for (name, _), variants in pairs.items():
        a, b = variants.get("apc-off"), variants.get("apc-on")
        if a and b and a["plan_sha256"] == b["plan_sha256"]:
            groups[name].append((a, b))
    if not groups:
        return ""
    table = []
    for name, values in groups.items():
        off = median(a["makespan_s"] for a, _ in values)
        on = median(b["makespan_s"] for _, b in values)
        ratios = [b["output_tokens_s"] / a["output_tokens_s"] for a, b in values]
        table.append([escape(name), len(values), fmt(off, decimals=3), fmt(on, decimals=3),
                      fmt(median(ratios), decimals=3) + "×"])
    return ("<h2>相同输入计划的前缀缓存对照</h2><p>按场景与重复序号配对，仅纳入全部成功且输入计划哈希相同的测量。"
            "末列取各对吞吐比的中位数。单次测试只适合检查实验流程。</p>" +
            _table(["场景", "配对数", "关闭 · 总时长中位数 / s", "开启 · 总时长中位数 / s", "开启 / 关闭 · 输出吞吐"], table))


def _policy_table(rows):
    if any(r.get("strategy") == "span" for r in rows):
        return _three_policy_table(rows)
    pairs = defaultdict(dict)
    for row in rows:
        if not row["failed_requests"] and row.get("strategy"):
            key = (row["scenario"], row.get("prefix_caching_enabled"), row["repeat"])
            pairs[key][row["strategy"]] = row
    groups = defaultdict(list)
    for (scenario, apc, _), pair in pairs.items():
        a, b = pair.get("baseline"), pair.get("kv")
        if (a and b and a["plan_sha256"] == b["plan_sha256"]
                and a["output_tokens"] == b["output_tokens"]):
            groups[scenario, apc].append((a, b))
    if not groups:
        return ""
    table = []
    for (name, apc), group in groups.items():
        def before_after(key, precision):
            cols = [[r.get(key) for r in column] for column in zip(*group)]
            return " → ".join("—" if None in col else fmt(median(col), decimals=precision)
                              for col in cols)
        ratios = [b["output_tokens_s"] / a["output_tokens_s"] for a, b in group]
        delta = (median(ratios) - 1) * 100
        css = "gain" if delta >= 0 else "loss"
        tag = "开" if apc else ("关" if apc is False else "未知")
        table.append([escape(name), tag, f"{sum(x > 1 for x in ratios)} / {len(group)}",
                      f'<span class="{css}">{delta:+.1f}%</span>', before_after("makespan_s", 2),
                      before_after("ready_latency_ms_p95", 0), before_after("preemptions", 1),
                      before_after("rescheduled_tokens", 0)])
    return ("<h2>基线 → KV 准入调度</h2><p>相同输入计划、输出量和缓存开关逐次配对。"
            "吞吐变化取配对比值的中位数。就绪时延包含客户端等待，箭头左右分别为两组中位数。</p>"
            + _table(["场景", "APC", "吞吐胜场", "吞吐变化", "整批用时 / s", "就绪 P95 / ms",
                      "抢占次数", "重调 token"], table))


def _three_policy_table(rows):
    indexed = defaultdict(dict)
    for row in rows:
        if not row["failed_requests"]:
            key = (row["scenario"], row.get("prefix_caching_enabled"), row["repeat"])
            indexed[key][row["strategy"]] = row
    valid = defaultdict(list)
    arms = ("baseline", "kv", "span")
    for (name, apc, _), part in indexed.items():
        if set(part) == set(arms) and len({(r["plan_sha256"], r["output_tokens"])
                                         for r in part.values()}) == 1:
            valid[name, apc].append(part)
    if not valid:
        return ""
    table = []
    for (name, apc), group in valid.items():
        rates = [fmt(median(g[a]["output_tokens_s"] for g in group)) for a in arms]
        gains = [median(100 * (g["span"]["output_tokens_s"] / g[a]["output_tokens_s"] - 1)
                        for g in group) for a in arms[:2]]
        label = "开" if apc else ("关" if apc is False else "未知")
        table.append([escape(name), label, len(group), *rates, *(f"{v:+.1f}%" for v in gains)])
    return ("<h2>三策略吞吐对照</h2><p>各策略以 token/s 展示中位数。变化先在同一轮内比较，再取中位数。"
            "只计三组均成功且输入计划和输出量一致的轮次。</p>"
            + _table(["场景", "APC", "轮数", "原始基线", "当前准入", "改进调度",
                      "改进对基线", "改进对当前"], table))


def build_report(out: Path, meta: dict, rows: list[dict]):
    fastest = max(r["output_tokens_s"] for r in rows) or 1
    performance, cache = [], []
    for i, r in enumerate(rows):
        name = f'<a href="#s{i}">{escape(r["scenario"])} · {escape(r["variant"])} #{r["repeat"]}</a>'
        rate = r["output_tokens_s"]
        bar = f'{fmt(rate)}<i><b style="width:{rate/fastest*100:.2f}%"></b></i>'
        performance.append([
            name, r["concurrency"], f'{r["successful_requests"]} / {r["planned_requests"]}',
            f'{r["completed_trajectories"]} / {r["planned_trajectories"]}', r["output_tokens"],
            bar, fmt(r["makespan_s"], decimals=3), fmt(r["ttft_ms_p50"]), fmt(r["latency_ms_p95"]),
            fmt(r.get("ready_latency_ms_p95")), fmt(r["trajectory_ms_p95"]),
        ])
        cached = r.get("client_cached_tokens")
        reuse = cached / r["input_tokens"] if cached is not None and r["input_tokens"] else None
        cache.append([
            name, fmt(r.get("prefix_hit_rate"), 100, 1), fmt(reuse, 100, 1), fmt(r.get("kv_active_mib_peak")),
            fmt(r.get("kv_active_ratio_peak"), 100, 1), fmt(r.get("kv_usage_peak"), 100, 1),
            fmt(r.get("gpu_memory_used_mib_peak"), decimals=0), fmt(r.get("preemptions"), decimals=0),
            fmt(r.get("rescheduled_tokens"), decimals=0), fmt(r.get("history_refill_tokens"), decimals=0),
        ])
    info = next(iter(meta["servers"].values()))
    hardware = meta.get("hardware", {}).get("gpu_name", "外部服务")
    header = (
        '<!DOCTYPE html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">'
        f'<title>RolloutBench · 实验报告</title><style>{STYLE}</style><body>'
        '<span class="tag">ROLLOUTBENCH　/　KV CACHE</span>'
        f'<small>{escape(meta["created_utc"][:19])} UTC</small><h1>Rollout 性能报告</h1>'
        f'<p>{escape(info["model"])}　·　vLLM {escape(str(info["version"]))}　·　{escape(hardware)}'
        f'　·　种子 {meta["seed"]}　·　{"固定输出长度" if meta["fixed_length"] else "允许提前结束"}</p>'
        '<div class="links"><a href="summary.csv">汇总表 CSV</a><a href="summary.json">完整指标 JSON</a>'
        '<a href="manifest.json">环境与负载配置</a></div>'
    )
    html = (header + _policy_table(rows) + _pair_table(rows) + "<h2>生成性能</h2><p>吞吐按成功请求的输出 token 除以整批用时计算。"
            "首 token、请求和轨迹时延的单位均为毫秒。点击场景名可查看每轮时序和原始记录。</p>" +
            _table(["场景 · 缓存 · 重复", "并发", "请求成功", "轨迹完成", "输出量", "token/s", "用时 / s",
                    "首 token P50", "请求 P95", "就绪 P95", "轨迹 P95"], performance) +
            "<h2>缓存与重算</h2><p>查询命中包含分配前重复查找，请求复用按实际返回的缓存 token 计算。"
            "活跃峰值按调度步计量，采样峰值来自服务指标。整卡显存包含模型和其他进程。"
            "重调为抢占恢复时重新调度的 token，历史补算为跨轮历史中未命中的 token。横线表示缺失或不适用。</p>" +
            _table(["场景 · 缓存 · 重复", "查询命中 %", "请求复用 %", "活跃峰值 MiB", "活跃峰值 %", "采样峰值 %", "整卡峰值 MiB",
                    "抢占次数", "重调 token", "历史补算 token"], cache) +
            "<h2>轨迹时序</h2><p>橙色为发起请求到收到首 token 的时间，绿色为其余响应时间，红色为失败。"
            "轮间空白包含工具等待和客户端排队。悬停可查看单轮数据。</p>" +
            "".join(_timeline(out, r, i) for i, r in enumerate(rows)) +
            """<script>
function showTarget(){
  const el=document.getElementById(location.hash.slice(1));
  if(el && el.tagName==="DETAILS"){el.open=true;el.scrollIntoView()}
}
window.addEventListener("hashchange",showTarget);showTarget();
</script></body></html>""")
    (out / "report.html").write_text(html, encoding="utf-8", newline="\n")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Rebuild the offline report from saved results")
    parser.add_argument("runs", type=Path, nargs="+")
    for run in parser.parse_args().runs:
        build_report(run, json.loads((run / "manifest.json").read_text(encoding="utf-8")),
                     json.loads((run / "summary.json").read_text(encoding="utf-8")))
