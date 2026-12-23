"""Offline three-policy charts. Ratios are taken from matched repetitions."""

from collections import defaultdict
from html import escape
from os.path import relpath
from pathlib import Path
from urllib.parse import quote

from .overview import DIMENSIONS, NAMES
from .report import STYLE, fmt


POLICIES = {"baseline": "原始基线", "kv": "当前准入", "span": "改进调度"}
COMPARISONS = ("span_vs_baseline", "span_vs_kv")
SCENARIOS = {
    **NAMES,
    "mixed_c8": "长短混合 · 最长排第六（原顺序）",
    "mixed_front_c8": "长短混合 · 最长排第一",
    "mixed_tail_c8": "长短混合 · 最长排末尾",
}
METRICS = [
    DIMENSIONS[0],
    ("longest_queue_ms", "最长轨迹等待", "毫秒", 1,
     "总生成预算最长的轨迹首次发出前的等待。并列时取这些轨迹的中位数。"),
    ("short_ready_ms", "最短请求就绪时延", "毫秒", 1,
     "预算最短的请求从就绪到响应完成的时延中位数，包含客户端等待。"),
    ("tail_ms", "末两条轨迹完成间隔", "毫秒", 1,
     "最后一条轨迹与倒数第二条轨迹完成时刻之差。只有一条轨迹时无数据。"),
    ("inflight_peak", "客户端在途峰值", "个请求", 1, "按请求发出和响应结束的时刻，统计同时在途的请求峰值。"),
    ("kv_active_blocks_peak", "活跃 KV 块峰值", "块", 1, "按调度步记录的活跃物理块峰值，共享块只计一次。"),
    *DIMENSIONS[1:],
]

CSS = """
body{max-width:1230px}h2{margin:0;font-size:18px;overflow-wrap:anywhere}
h3{font-size:14px;margin:20px 0 6px}section{margin:0;padding:20px}
.controls,.links{display:flex;align-items:center;flex-wrap:wrap;gap:12px 24px}
.controls{margin-top:22px}select{font:inherit;color:inherit;padding:6px 10px;background:white;
border:1px solid #9faebb;border-radius:6px;max-width:100%;cursor:pointer}
.grid{display:grid;gap:16px;grid-template-columns:repeat(auto-fit,minmax(min(100%,430px),1fr))}
.changes{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:8px;margin:8px 0 20px}
.changes div{background:#f4f7f9;border-radius:8px;padding:10px 12px}
.changes strong{display:block;font-size:clamp(21px,3vw,28px);letter-spacing:-.5px}
.metric{border-top:1px solid #e0e7ec;padding-top:10px}
.bar{display:grid;grid-template-columns:4.8em 1fr 6.2em;align-items:center;margin-top:6px;font-size:14px}
.bar strong{text-align:right}.rail{background:#edf1f5;display:block;height:10px;border-radius:3px}
.baseline{background:#607b98}.kv{background:#b67e20}.span{background:#0d8476}
.round{display:grid;grid-template-columns:2.4em 1fr 1fr;gap:14px;font-size:13px;padding:4px 0}
.round small{font-size:12px}.round:hover{background:#f3f7fa}
.round>span{display:grid;grid-template-columns:1fr 4.7em;align-items:center;text-align:right}
.axis{position:relative;display:block;height:12px;background:#f3f6f8}
.axis:after{content:"";position:absolute;left:50%;height:100%;border-left:1px solid #7891a6}
.axis b{position:absolute;border-radius:0;background:#138478}.loss b{background:#bd633f}
.foot,.hint,details{font-size:13px}.foot{margin:12px 0}.hint{margin:9px 0 14px}
.race{margin:16px 0 0;border-top:1px solid #d5e1e5;padding-top:12px}
.race label{display:flex;justify-content:space-between;align-items:center;font-size:14px;font-weight:650}
.race select{font-size:13px;padding:4px}.race p{font-size:12px;margin-bottom:6px}
.timegrid{display:grid;grid-template-columns:3.2em repeat(3,1fr);gap:4px 9px;font-size:12px;
text-align:center;align-items:center;padding:3px 0}
.timegrid .strip{display:block;background:repeating-linear-gradient(90deg,#dbe5eb 0px,#dbe5eb 1px,transparent 1px,transparent 25%),#f2f6f8;height:10px}
.timegrid .focus{font-weight:bold;color:#183854;background:#f9ebc4}
.timegrid b{border-radius:2px;min-width:1px}.timegrid .long{outline:1px solid #132e44}
details{padding:9px 0;margin-bottom:0;border:0;border-radius:0;border-top:1px solid #d5e1e5}
summary{color:#086662}table{margin-top:10px}th,td{font-size:12px;padding:7px}
@media(max-width:550px){section{padding:12px}.round{gap:6px;font-size:12px}.changes div{padding:8px}}
@media print{.grid{display:block}section{margin-bottom:12px}}
"""


def _key(row):
    return tuple(row[k] for k in ("model", "scenario", "apc", "kv_mib"))


def _color(delta):
    return "gain" if delta > 0 else "loss" if delta < 0 else ""


def _change(group, key, ref):
    pct = group[key + "_pct"]
    return (f'<div>相对{ref}<strong class="{_color(pct)}">{pct:+.1f}%</strong>'
            f'<small>吞吐更高 {group[key + "_wins"]} / {group["n"]} 组</small></div>')


def _bar_chart(group, metric, peak):
    key, name, unit, scale, _ = metric
    hidden = "" if key == "output_tokens_s" else " hidden"
    lines = [f'<div class="metric" data-metric="{key}"{hidden}>'
             f'<strong>{name}</strong> <small>中位数 · {unit}</small>']
    for arm, label in POLICIES.items():
        value = group.get(arm + "_" + key)
        width = 100 * (value or 0) / peak
        lines.append(f'<div class="bar">{label}<span class="rail"><b class="{arm}" '
                     f'style="width:{width:.4f}%"></b></span><strong>{fmt(value, scale)}</strong></div>')
    return "".join(lines) + "</div>"


def _diverging(pct, limit):
    width = 50 * abs(pct) / limit
    side = "left" if pct >= 0 else "right"
    return (f'<span class="{_color(pct)}"><span class="axis">'
            f'<b style="{side}:50%;width:{width:.4f}%"></b></span>{pct:+.1f}%</span>')


def _rounds(rows, limit):
    chart = ['<h3>改进调度的逐组吞吐变化</h3><div class="round"><small>组</small>'
             '<small>相对原始基线</small><small>相对当前准入</small></div>']
    table = []
    multiple = len({r["run"] for r in rows}) > 1
    for i, row in enumerate(rows, 1):
        order = " → ".join(POLICIES[a] for a in row["order"].split("/"))
        bars = "".join(_diverging(row[key + "_pct"], limit) for key in COMPARISONS)
        chart.append(f'<div class="round" title="{order}">#{i}{bars}</div>')
        run = escape(row["run"]) + " · " if multiple else ""
        rates = "".join(f'<td>{fmt(row[a + "_output_tokens_s"])}</td>' for a in POLICIES)
        table.append(f'<tr><td>#{i}</td><td>{run}{row["repeat"]}</td><td>{order}</td>{rates}</tr>')
    return ("".join(chart) + '<p class="foot">中线为 0%，向右表示吞吐提高，向左表示下降。</p>'
            '<details><summary>查看执行顺序和各组吞吐（token/s）</summary>'
            '<table><thead><tr><th>组</th><th>轮次</th><th>执行顺序</th>'
            '<th>原始基线</th><th>当前准入</th><th>改进调度</th></tr></thead>'
            f'<tbody>{"".join(table)}</tbody></table></details>')


def _total(rows, suffix):
    totals = []
    for arm in POLICIES:
        values = [row.get(arm + "_" + suffix) for row in rows]
        totals.append("—" if None in values else f"{sum(values):,.0f}")
    return " → ".join(totals)


def _race(rows):
    """Show each matched batch on a shared time axis, preserving trajectory IDs."""
    if not all(r.get("_spans") for r in rows):
        return ""
    options = "".join(f'<option value="{i}">第 {i+1} 组</option>' for i in range(len(rows)))
    output = ['<div class="race"><label>请求时序对照<select>' + options + '</select></label>']
    for i, row in enumerate(rows):
        spans = row["_spans"]
        duration = max(row[a + "_makespan_s"] for a in POLICIES)
        longest = max(x[1] for x in spans["baseline"])
        output.append(f'<div data-batch="{i}"{"" if not i else " hidden"}>'
                      f'<p>每列从 0 到 {duration:.2f} 秒。横条为发出到完成，深框标出最长请求。</p>'
                      '<div class="timegrid"><small>预算</small>')
        for arm, label in POLICIES.items():
            output.append(f'<span>{label}<br>{row[arm + "_makespan_s"]:.3f} s</span>')
        for index, (tid, budget, _, _) in enumerate(spans["baseline"]):
            focus = budget == longest
            output.append(f'<span class="{"focus" if focus else ""}" title="{escape(tid)}">{budget}</span>')
            for arm in POLICIES:
                _, _, start, end = spans[arm][index]
                tip = f"{escape(tid)} · {POLICIES[arm]} · {start*1000:.2f} 至 {end*1000:.2f} ms"
                output.append(f'<span class="strip" title="{tip}"><b class="{arm}{" long" if focus else ""}" '
                              f'style="margin-left:{100*start/duration:.5f}%;width:{100*(end-start)/duration:.5f}%"></b></span>')
        output.append("</div></div>")
    return "".join(output) + "</div>"


def _scenario(groups, matched):
    # Each metric uses one scale across every model shown for this scenario.
    peaks = {key: 1 if scale == 100 else
             max(g.get(a + "_" + key) or 0 for g in groups for a in POLICIES) or 1
             for key, _, _, scale, _ in METRICS}
    limit = max(abs(r[k + "_pct"]) for g in groups for r in matched[_key(g)] for k in COMPARISONS) or 1
    parts = []
    for group in groups:
        rows = matched[_key(group)]
        balance = "位置均衡" if group["balanced"] else "位置未完全均衡"
        cache = "开" if group["apc"] == "on" else "关"
        warnings = group["warned_triples"]
        alert = f'<p class="warn">{warnings} 组有采集警告，请参阅逐组数据。</p>' if warnings else ""
        charts = "".join(_bar_chart(group, metric, peaks[metric[0]]) for metric in METRICS)
        parts.append(
            f'<section><h2>{escape(group["model"])}</h2>'
            f'<small>KV {group["kv_mib"]:g} MiB · 前缀缓存{cache} · {group["n"]} 组 · {balance}</small>'
            '<h3>改进调度的吞吐变化中位数</h3>'
            f'<div class="changes">{_change(group, COMPARISONS[0], "原始基线")}'
            f'{_change(group, COMPARISONS[1], "当前准入")}</div>{charts}'
            '<h3>累计开销 <small>原始基线 → 当前准入 → 改进调度</small></h3>'
            f'抢占 {_total(rows, "preemptions")} 次<br>重调 {_total(rows, "rescheduled_tokens")} token'
            f'{_rounds(rows, limit)}{_race(rows)}{alert}</section>')
    return "".join(parts)


def _links(out, paths, triples):
    links = ['<a href="triples.csv">逐组数据</a>', '<a href="aggregate.csv">分组中位数</a>',
             '<a href="tables.md">统计附表</a>']
    for path in paths:
        report = (path / "report.html").resolve()
        if report.is_file() and report.anchor == out.resolve().anchor:
            rel = Path(relpath(report, out.resolve()))
            model = next((t["model"] for t in triples if t["run"] == path.name), path.name)
            links.append(f'<a href="{quote(rel.as_posix())}">{escape(model)} 轨迹</a>')
    return "".join(links)


def build_view(out: Path, paths: list[Path], triples, groups):
    matched, scenarios = defaultdict(list), defaultdict(list)
    for row in triples:
        matched[_key(row)].append(row)
    for group in groups:
        scenarios[group["scenario"]].append(group)
    names = sorted(scenarios, key=lambda name: name != "mixed_c8")
    options = "".join(f'<option value="{i}">{escape(SCENARIOS.get(name, name))}</option>'
                      for i, name in enumerate(names))
    metrics = "".join(f'<option value="{key}">{name}</option>' for key, name, *_ in METRICS)
    hints = "".join(f'<span data-metric="{key}"{"" if not i else " hidden"}>{hint}</span>'
                    for i, (key, _, _, _, hint) in enumerate(METRICS))
    panels = "".join(f'<div data-scenario="{i}"{"" if not i else " hidden"}>'
                     f'<div class="grid">{_scenario(scenarios[name], matched)}</div></div>'
                     for i, name in enumerate(names))
    html = f"""<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>RolloutBench · 三策略对照</title><style>{STYLE}{CSS}</style><body>
<span class="tag">ROLLOUTBENCH　/　KV CACHE</span><h1>Rollout 三策略对照</h1>
<p>共 {len(triples)} 组实测，{3 * sum(t["requests"] for t in triples):,} 个请求。
每组使用相同输入计划和输出预算，分别运行原始基线、当前准入和改进调度。</p>
<div class="controls"><label>测试场景　<select id="scenario">{options}</select></label>
<label>对比指标　<select id="metric">{metrics}</select></label></div>
<p class="hint">{hints} 同一场景的指标横条采用相同刻度。</p>
{panels}
<p class="foot">顶部百分比为逐组吞吐变化的中位数。切换指标只更新中间的三条横条。
各策略的指标分别取中位数，横线表示未采集或不适用。不同模型的绝对速度不作横向排名。</p>
<nav class="links">{_links(out, paths, triples)}</nav>
<script>
for (const race of document.querySelectorAll(".race")) {{
  const input = race.querySelector("select");
  const update = () => race.querySelectorAll("[data-batch]").forEach(el => el.hidden = el.dataset.batch !== input.value);
  input.addEventListener("change", update);
  update();
}}
for (const key of ["scenario", "metric"]) {{
  const control = document.getElementById(key);
  const items = document.querySelectorAll("[data-" + key + "]");
  const update = () => items.forEach(el => el.hidden = el.dataset[key] !== control.value);
  control.addEventListener("change", update);
  update();
}}
</script></body></html>"""
    (out / "index.html").write_text(html, encoding="utf-8", newline="\n")
