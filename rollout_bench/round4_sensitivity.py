"""Rebuild the round-four post-hoc fairness and history checks from raw captures."""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
from collections import Counter
from statistics import fmean, median

from .round3_audit import require, verify_plan
from .runner import percentile
from .study3 import ROOT, digest
from .study4 import MAIN

ARCHIVE = ROOT / "experiments" / "round4"
REPORT = ROOT / "docs" / "round4-sensitivity.md"
NAMES = dict(baseline="Baseline", kv="KV", span="Span", affinity="Affinity", adaptive="Adaptive")


def checked_calls(raw, plan, fixed):
    """Index by sampling identity, never completion order."""
    def indexed(rows):
        out = {(r["trajectory"], r["turn"]): r for r in rows}
        require(len(rows) == len(out), "duplicate identity")
        return out

    calls, tokens = (indexed(raw[k]) for k in ("requests", "tokens"))
    expected = {(p["id"], i + 1) for p in plan for i in range(len(p["budgets"]))}
    require(calls.keys() == tokens.keys() == expected, "incomplete sample")
    for p in plan:
        history = 0
        prompt = len(p["prompt_ids"])
        for turn, cap in enumerate(p["budgets"], 1):
            key = p["id"], turn
            row = calls[key]
            ids = tokens[key]["output_ids"]
            seed = (p["seed"] + (raw["repeat"] - 1)*10007 + (turn - 1)*1000003) % 2**31
            require(not row["error"] and row["seed"] == seed and row["budget"] == cap
                    and row["input_tokens"] == prompt and row["history_tokens"] == history
                    and row["output_tokens"] == len(ids) and 0 < len(ids) <= cap, "workload")
            require((row["finish_reason"] == "length" and len(ids) == cap) or
                    (not fixed and row["finish_reason"] == "stop"), "termination")
            require(row["history_refill_tokens"] == max(0, history-row["cached_tokens"]),
                    "history refill")
            calls[key] = dict(row, ids=ids)
            if turn < len(p["budgets"]):
                obs = (p["feedback_options"][row["feedback"]] if "feedback_options" in p
                       else p["observations"][turn-1])
                history = prompt + len(ids)
                prompt = history + len(obs) - int(ids[-1] == obs[0])
    return calls


def read_archive(root):
    hashes = {}
    for line in (root / "checksums.sha256").read_text(encoding="utf-8").splitlines():
        value, path = line.split("  ", 1)
        require(path not in hashes, "duplicate archive path")
        hashes[path] = value

    def read(path):
        data = (root / path).read_bytes()
        require(hashlib.sha256(data).hexdigest() == hashes[path], "changed " + path)
        return json.loads(gzip.decompress(data) if path.endswith(".gz") else data)

    protocol = read("protocol.json")
    primary, natural, events = {}, {}, []
    for job in protocol["campaign"]["jobs"]:
        if job["design"] != "main":
            continue
        name = job["job"]
        cases = [c for c in job["cases"] if not protocol["cases"][c]["fixed"] or
                 (name == "main-qwen" and c in ("mixed_c8", "tool_wait", "four"))]
        if not cases:
            continue
        plans = read(name + "/plans.json.gz")
        for case in cases:
            spec = protocol["cases"][case]
            plan = plans[case]
            verify_plan(spec, plan, 42)
            batches = []
            for rep in range(1, job["repeats"] + 1):
                batch = {}
                for arm in MAIN:
                    key = f"{rep:02d}-{case}-{arm}"
                    raw = read(f"{name}/raw/{key}.json.gz")
                    require((raw["window"], raw["strategy"], raw["repeat"]) == (key, arm, rep)
                            and raw["plan_hash"] == digest(plan), "window or plan")
                    batch[arm] = checked_calls(raw, plan, spec["fixed"])
                    if (name, case, arm) == ("main-qwen", "mixed_c8", "adaptive"):
                        events.extend(raw["trace"]["decisions"])
                if spec["fixed"]:
                    for k in batch["adaptive"]:
                        require(len({b[k]["input_tokens"] for b in batch.values()}) == 1,
                                "fixed input differs")
                batches.append(batch)
            if name == "main-qwen":
                primary[case] = batches
            if not spec["fixed"]:
                natural[name, case] = batches
    require(all(len(primary[k]) == 10 for k in ("mixed_c8", "four", "tool_wait", "multi_eos"))
            and sum(map(len, natural.values())) == 16, "missing groups")
    return primary, natural, events


def changes(new, ref):
    require(len(new) == len(ref) and all(v > 0 for v in ref), "invalid comparison")
    return [100*(x/y-1) for x, y in zip(new, ref)]


def latency(batches, arm, budget=None, *, queue=False, mean=False, turn=None):
    """One value per repetition. Never pool requests across batches."""
    result = []
    for batch in batches:
        values = [r["client_queue_ms" if queue else "ready_latency_ms"]
                  for (_, t), r in batch[arm].items()
                  if (budget is None or r["budget"] == budget) and (turn is None or turn == t)]
        require(values, "empty latency stratum")
        result.append(fmean(values) if mean else percentile(values, .95))
    return result


def history(batches, reference):
    """Paired misses for all, identical trajectories, and entire identical batches."""
    all_delta, matched_delta, whole_delta = [], [], []
    total = matched = last_same = ref_sum = new_sum = 0
    for batch in batches:
        x, y = batch["adaptive"], batch[reference]
        ids = [i for i, t in x if t == 1]
        same = [i for i in ids if x[i, 1]["ids"] == y[i, 1]["ids"]]
        total += len(ids)
        matched += len(same)
        last_same += sum(x[i, 2]["ids"] == y[i, 2]["ids"] for i in ids)
        for i in ids:
            require(x[i, 2]["history_tokens"] == y[i, 2]["history_tokens"] > 0,
                    "unequal histories in Qwen tool pair")

        def refill(rows, selected):
            return sum(rows[i, 2]["history_refill_tokens"] for i in selected)

        all_delta.extend(changes([refill(x, ids)], [refill(y, ids)]))
        if same:
            new, ref = refill(x, same), refill(y, same)
            matched_delta.extend(changes([new], [ref]))
            ref_sum += ref
            new_sum += new
        if len(same) == len(ids):
            whole_delta.append(all_delta[-1])
    return dict(total=total, matched=matched, last_same=last_same, ref_sum=ref_sum, new_sum=new_sum,
                all_delta=all_delta, matched_delta=matched_delta, whole_delta=whole_delta)


def endings(batches, arm):
    rows = [r for b in batches for r in b[arm].values()]
    length = sum(r["finish_reason"] == "length" for r in rows)
    at_limit = sum(r["output_tokens"] == r["budget"] for r in rows)
    return len(rows), length, len(rows)-length, at_limit-length, at_limit


def render(root=ARCHIVE):
    primary, natural, events = read_archive(root)
    mixed = primary["mixed_c8"]
    first = mixed[0]["adaptive"].values()
    sizes = Counter(r["budget"] for r in first)
    reasons = Counter(d["detail"]["reason"] for d in events)
    lane = sum(d["detail"]["reason"] == "lane" and d["index"] != d["detail"]["span"]
               for d in events)
    age = sum(d["detail"]["reason"] == "age" and d["waiting"] == 1
              and d["index"] == d["detail"]["span"] for d in events)
    lines = [
        "# 第四轮补充核对 · 谁在等待，哪些历史得到复用", "",
        "[主报告](round4.md) · [实验方法](round4-methods.md) · "
        "[原始记录](../experiments/round4/main-qwen/raw) · "
        "[复算程序](../rollout_bench/round4_sensitivity.py)", "",
        "这是事后诊断。原始五臂结果、全部请求和冻结验收口径保持不变。"
        "分档与历史复核使用主实验 Qwen 的 10 组配对窗口，终止核对覆盖全部五臂自然停止组。", "",
        "## 短请求的收益由谁承担", "",
        "混合负载每组每臂有 8 条请求。下表单位为毫秒。就绪耗时包含客户端排队和生成服务。"
        "每组按预算分档，在档内对就绪耗时做线性插值求 P95，再取 10 组中位数。"
        "单条的档位直接使用该条耗时。变化先逐组计算 Adaptive 相对对照的百分比，再取中位数。"
        "负值表示耗时缩短。", "",
        "| 预算 | 每组条数 | Baseline | KV | Span | Affinity | Adaptive | 相对 Span | 更快组数 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for budget in [*sorted(sizes), None, "mean"]:
        mean = budget == "mean"
        label = "全部均值" if mean else budget or "全部 P95"
        values = {a: latency(mixed, a, None if mean else budget, mean=mean) for a in MAIN}
        delta = changes(values["adaptive"], values["span"])
        cells = " | ".join(f"{median(v):.1f}" for v in values.values())
        lines.append(f"| {label} | {sizes[budget] if budget in sizes else sum(sizes.values())} "
                     f"| {cells} | {median(delta):+.2f}% | {sum(d < 0 for d in delta)}/{len(delta)} |")

    def diff(batches, ref, **kwargs):
        return median(changes(latency(batches, "adaptive", **kwargs), latency(batches, ref, **kwargs)))

    lines.extend(["",
        f"64 档相对 Baseline 为 {diff(mixed, 'baseline', budget=64):+.2f}%，"
        f"相对 KV 为 {diff(mixed, 'kv', budget=64):+.2f}%。"
        "最短档相对 Span 的改善伴随中等预算请求等待加长。整批平均耗时和尾延迟也呈相反方向。", "",
        "| 预算 | Baseline 排队 P95 | KV | Span | Affinity | Adaptive |",
        "| --- | ---: | ---: | ---: | ---: | ---: |"])
    for budget in sorted(sizes):
        cells = " | ".join(f"{median(latency(mixed, a, budget, queue=True)):.2f}" for a in MAIN)
        lines.append(f"| {budget} | {cells} |")
    lines.extend(["",
        f"Adaptive 有 {reasons['lane']} 次短请求通道选择，其中 {lane} 次改变了当时的 Span 候选。"
        f"等待保护触发 {reasons['age']} 次，其中 {age} 次只余一条候选且与 Span 同选。"
        "这些记录支持通道改变了顺序，无法单独证明超时保护改善了 P95。", "",
        "## 首轮内容一致时，补算仍会减少吗", "",
        "相同采样种子和生成预算下，实际输出仍可能不同。以四题交错为例，"
        f"Adaptive 和 Affinity 的输出 ID 序列有 {sum(v['ids'] == b['affinity'][k]['ids'] for b in primary['four'] for k, v in b['adaptive'].items())}"
        f"/{sum(len(b['adaptive']) for b in primary['four'])} 条完全一致。"
        "以下按重复、轨迹、轮次对齐。两个工具场景中，每对请求首轮输入相同，"
        "历史长度也相同。回访补算为历史长度减去命中长度，最低为零。", "",
        "全量列保留 10 组。首轮一致子集只看第一轮输出 ID 逐个相同的轨迹，"
        "整组一致子集进一步要求组内 8 条首轮输出均一致。"
        "末轮一致仅作描述，不参与筛选。每列变化均先在组内对补算量求和，再计算相对对照的变化，"
        "最后取组间中位数。括号内是有效组数。", "",
        "| 场景 | 对照 | 全量变化 | 首轮一致 | 末轮一致 | 首轮一致子集补算 token，对照 → Adaptive | 子集变化 | 整组一致变化 |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |"])
    for key in ("tool_wait", "multi_eos"):
        for ref in MAIN:
            if ref == "adaptive":
                continue
            result = history(primary[key], ref)
            def cell(field):
                vals = result[field]
                return f"{median(vals):+.2f}%（{len(vals)}）" if vals else "—"
            lines.append(f"| {key} | {NAMES[ref]} | {cell('all_delta')} "
                         f"| {result['matched']}/{result['total']} | {result['last_same']}/{result['total']} "
                         f"| {result['ref_sum']:,} → {result['new_sum']:,} "
                         f"| {cell('matched_delta')} | {cell('whole_delta')} |")
    lines.extend(["",
        "两类子集结果与全量方向一致。子集由执行后的输出决定，组内请求仍会相互影响，"
        "因此仅说明结论对内容匹配条件的敏感性。自然停止组不据此计算加速。", "",
        "历史保护也会推迟首轮。下表给出 Adaptive 相对 Affinity 的就绪 P95 配对变化。", "",
        "| 场景 | 第一轮 | 第二轮 |", "| --- | ---: | ---: |"])
    for key in ("tool_wait", "multi_eos"):
        cells = " | ".join(f"{diff(primary[key], 'affinity', turn=t):+.2f}%" for t in (1, 2))
        lines.append(f"| {key} | {cells} |")
    lines.extend(["", "## 自然结束恰逢上限", "",
        "五臂自然组含主实验 10 组、两种反馈协议各 2 组和迁移 2 组。引擎以 length 或 stop 结束。"
        "恰好在最后一个预算位置遇到停止标记时，结束原因仍是 stop。"
        "实际等于预算的条数包括全部 length 和这部分 stop。", "",
        "| 策略 | 调用 | length | stop | 其中 stop 且等于预算 | 实际等于预算 |",
        "| --- | ---: | ---: | ---: | ---: | ---: |"])
    for arm in MAIN:
        counts = endings([b for batches in natural.values() for b in batches], arm)
        lines.append(f"| {NAMES[arm]} | " + " | ".join(map(str, counts)) + " |")
    lines.extend(["", "分场景的 length 计数如下。总计下降不能保证每个场景都下降。", "",
        "| 批次 | 场景 | 每臂调用 | Baseline | KV | Span | Affinity | Adaptive |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |"])
    for (job, case), batches in natural.items():
        counts = [endings(batches, arm) for arm in MAIN]
        cells = " | ".join(str(r[1]) for r in counts)
        lines.append(f"| {job} | {case} | {counts[0][0]} | {cells} |")
    lines.extend(["", "## 复核", "",
        "在项目根目录运行 `python -B -m rollout_bench.round4_sensitivity --check`。"
        "程序读取归档校验清单、实验计划和原始压缩窗口，核对采样身份、调用集合、预算、"
        "终止原因和历史补算，并逐字节比较本页。去掉 `--check` 可重新生成本页。", ""])
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    data = render().encode("utf-8")
    if args.check:
        require(REPORT.read_bytes() == data, "changed " + REPORT.name)
    else:
        REPORT.write_bytes(data)
    print("Verified" if args.check else "Generated", REPORT.name)


if __name__ == "__main__":
    main()
