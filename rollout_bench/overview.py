"""An offline, paired comparison view. The underlying values remain in CSV."""
from collections import defaultdict
from html import escape
from pathlib import Path
from urllib.parse import quote

from .report import STYLE, fmt

DIMENSIONS = [
    ("output_tokens_s", "输出吞吐", "token/s", 1, "成功输出 token 数除以整批完成时间。"),
    ("makespan_s", "整批完成时间", "秒", 1, "含发起请求和工具等待，不含服务启动与预热。"),
    ("ready_latency_ms_p95", "就绪时延 P95", "毫秒", 1, "从客户端就绪到响应完成，包含准入等待。"),
    ("latency_ms_p95", "请求时延 P95", "毫秒", 1, "从发出请求到响应完成，不包含客户端排队。"),
    ("ttft_ms_p95", "首 token P95", "毫秒", 1, "从开始发送请求到客户端收到首个生成 token。"),
    ("kv_active_ratio_peak", "活跃 KV 峰值", "%", 100, "活跃物理块数峰值除以可分配块数。"),
    ("kv_active_mib_peak", "活跃 KV 容量", "MiB", 1, "实际占用的活跃物理块折合的字节量。"),
    ("request_reuse_rate", "请求复用率", "%", 100, "实际复用的输入 token 占比。每个成功请求只计一次。"),
    ("prefix_hit_rate", "查询命中率", "%", 100, "服务端查询命中比例。包括首次成功分配前的重复查找。"),
    ("preemptions", "抢占次数", "次", 1, "服务端在每个窗口中记录的抢占次数。"),
    ("rescheduled_tokens", "抢占重调量", "token", 1, "恢复时为重建旧 KV 而重新调度的位置数。"),
    ("history_refill_tokens", "多轮历史补算", "token", 1, "跨轮历史中未命中的位置，包含块对齐开销。"),
]
NAMES = {"quiet_c2": "低压 · 2 路", "uniform_c8": "等长 · 8 路", "mixed_c8": "长短混合 · 8 路",
         "shared_c8": "共享前缀 · 8 路", "tool_c8": "两轮工具 · 8 路"}

CSS = """
body{max-width:1240px}h1{letter-spacing:-.8px}h2{margin:2px 0 5px}h3{margin:10px 0 3px;font-size:16px}
.summary,.charts{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,340px),1fr));gap:14px}
.summary section,.charts section{margin:0;padding:20px}
.summary strong{display:block;font-size:29px;letter-spacing:-.5px;margin:5px 0 0}
.controls{display:flex;flex-wrap:wrap;gap:18px;align-items:center;margin:28px 0 8px}
select{background:white;color:#142d43;padding:8px 25px 8px 9px;border-radius:6px;border:1px solid #aab9c3;font-size:15px}
.key{font-size:14px;color:#4a657e}.key::before{content:"";display:inline-block;width:14px;height:9px;margin-right:7px;background:#607b98}
.key.new::before{background:#0d8476}.pair{display:grid;grid-template-columns:1fr 87px;align-items:center;gap:10px}
.pair strong{text-align:right;font-size:14px}.line{height:10px;background:#edf1f5;border-radius:3px;overflow:hidden}
.line b{background:#607b98}.new b{background:#0d8476}.line b{border-radius:0 3px 3px 0}
.metric{display:flex;justify-content:space-between;align-items:center;gap:10px;margin:14px 0 4px;border-top:1px solid #ebeff2;padding-top:10px}
.metric span{font-size:13px;font-weight:650}.note{font-size:14px;margin-top:12px}
@media print{[hidden]{display:none!important}.charts{display:block}.charts section{margin:8px 0}}
"""


def _total(pairs, key):
    values = [r.get(key) for r in pairs]
    return "—" if None in values else f"{sum(values):,.0f}"


def _chart(records, dim):
    key, _, unit, scale, explanation = dim
    grouped = defaultdict(list)
    for row in records:
        grouped[row["model"], row["kv_mib"], row["apc"]].append(row)
    peak = (1 if scale == 100 else
            max((row[p + key] or 0 for row in records for p in ("baseline_", "kv_")), default=0) or 1)
    parts = [f"<p>{explanation} 单位为 {unit}，同一视图内横条使用相同刻度。</p>",
             '<div class="charts">']
    for (model, budget, apc), group in grouped.items():
        parts.append(f'<section><h2>{escape(model)}</h2><small>KV {budget:g} MiB · '
                     f'前缀缓存{"开启" if apc == "on" else "关闭"}</small>')
        for row in group:
            name = row["scenario"]
            if key == "output_tokens_s":
                change = f'配对 {row["throughput_change_pct"]:+.1f}%'
            else:
                diff = row["delta_" + key]
                suffix = "百分点" if scale == 100 else unit
                change = f"Δ {diff*scale:+,.2f} {suffix}" if diff is not None else "—"
            parts.append(f'<div class="metric"><strong title="{escape(name)}">'
                         f'{escape(NAMES.get(name, name))}</strong><span>{change}</span></div>')
            for prefix, cls, label in (("baseline_", "", "基线"), ("kv_", "new", "KV 准入")):
                value = row[prefix + key]
                width = 100 * (value or 0) / peak
                text = fmt(value, scale)
                parts.append(f'<div class="pair {cls}" title="{label} · {text} {unit}"><div class="line">'
                             f'<b style="width:{width:.4f}%"></b></div><strong>{text}</strong></div>')
        parts.append("</section>")
    return "".join(parts) + "</div>"


def build_overview(out: Path, paths: list[Path], pairs, records):
    links = ['<a href="aggregate.csv">分组中位数</a>', '<a href="pairs.csv">逐对数据</a>',
             '<a href="tables.md">完整附表</a>']
    for path in paths:
        if (path / "report.html").is_file() and path.resolve().is_relative_to(out.resolve()):
            rel = (path / "report.html").resolve().relative_to(out.resolve())
            label = next((pair["model"] for pair in pairs if pair["run"] == path.name), path.name)
            links.append(f'<a href="{quote(rel.as_posix())}">{escape(label)} 轨迹</a>')
    cards = [
        ("完成请求 · 两组总计", f"{2 * sum(p['requests'] for p in pairs):,}", f"{len(pairs)} 对实测"),
        ("抢占次数 · 基线 → 准入", _total(pairs, "baseline_preemptions") + " → " +
         _total(pairs, "kv_preemptions"), "所有窗口累计"),
        ("抢占重调 token · 基线 → 准入", _total(pairs, "baseline_rescheduled_tokens") + " → " +
         _total(pairs, "kv_rescheduled_tokens"), "不含跨轮历史补算"),
    ]
    panels = "".join(f'<section>{title}<strong>{value}</strong><small>{caption}</small></section>'
                     for title, value, caption in cards)
    options = "".join(f'<option value="{k}">{label}</option>' for k, label, *_ in DIMENSIONS)
    charts = "".join(f'<div id="{dim[0]}" class="view"{" hidden" if i else ""}>'
                     f'{_chart(records, dim)}</div>' for i, dim in enumerate(DIMENSIONS))
    wins = sum(row["kv_wins"] for row in records)
    warned = sum(row["warned_pairs"] for row in records)
    html = f"""<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>RolloutBench · 调度对照</title><style>{STYLE}{CSS}</style><body>
<span class="tag">ROLLOUTBENCH　/　KV CACHE</span><h1>Rollout 调度对照</h1>
<p>同一输入计划和输出预算下，KV 准入组在 {len(pairs)} 对测量中有 {wins} 对输出吞吐更高。切换指标可对照资源占用和等待时间。</p>
<div class="summary">{panels}</div>
<div class="controls"><label>观察指标　<select id="metric">{options}</select></label>
<span class="key">基线</span><span class="key new">KV 准入</span></div>
{charts}
<p class="note">横条取各自的中位数。右侧变化先在每对内计算，再取中位数，吞吐使用相对变化，其余为差值。横线表示无数据或不适用。
{warned} 对测量保留采集警告，可在逐对数据中查看。不同模型的绝对速度不作横向排名。</p>
<div class="links">{"".join(links)}</div>
<script>
const metric = document.getElementById("metric");
function update() {{
  document.querySelectorAll(".view").forEach(view => view.hidden = view.id !== metric.value);
}}
metric.addEventListener("change",update);update();
</script></body></html>"""
    (out / "index.html").write_text(html, encoding="utf-8", newline="\n")
