"""Reproducible drill-downs. Quantiles are computed within each window first."""
from collections import Counter
from statistics import median

from .analysis5 import split, SPEED
from .runner import percentile


def stages(calls):
    """Separate ready-queue time from time in the client call, by turn and budget."""
    fields = ["job", "scenario", "strategy", "window", "repeat", "turn", "budget"]
    rows = []
    for keys, g in split(calls, fields).items():
        row = dict(zip(fields, keys))
        row.update(n=len(g), tokens=sum(x["output_tokens"] for x in g),
                   at_cap=sum(x["full"] for x in g),
                   history_refill=sum(x["history_refill_tokens"] or 0 for x in g))
        for k in ["client_queue_ms", "latency_ms", "ready_latency_ms", "ttft_ms"]:
            values = [x[k] for x in g if x[k] is not None]
            row[k+"_p95"] = percentile(values, .95)
        rows.append(row)
    return rows


def tables(data):
    lines = ["# 第五轮原始对照与工作量核查", "",
             "[研究报告](../../docs/round5.md) · [看板](index.html) · [逐窗](windows.csv) · "
             "[逐请求](requests.csv) · [各档排队与响应](stages.csv) · [配对统计](effects.csv)", "",
             "仅固定预算组比较速度。表中的吞吐、步数、首轮与二轮 P95 均为逐窗中位数。"
             "抢占、重复调度的位置、回访补算、实际生成和结束次数均为总和。"
             "自然组的两次回答分别计数。用满包含恰好在最后一个位置 stop 的调用。", ""]
    def table(title, header, records):
        lines.extend(["## "+title, "", "| "+" | ".join(header)+" |",
                      "| --- |"+" ---: |"*(len(header)-1)])
        for record in records:
            lines.append("| "+" | ".join(str(v) for v in record)+" |")
        lines.append("")

    def num(x):
        return "—" if x is None else f"{x:,.0f}"

    def pct(x):
        return "—" if x is None else f"{100*(x-1):+.2f}%"

    def counts(rows):
        for (job, fixed), g in split(rows, ["job", "fixed"]).items():
            total = lambda k: sum(r[k] for r in g)
            yield [job+(" 固定" if fixed else " 自然"), len(g), num(total("completed_trajectories")),
                   num(total("requests")), num(total("budget_tokens")), num(total("output_tokens")),
                   num(total("length")), total("stop_at_cap"), num(total("decisions")),
                   sum(bool(r["warnings"]) for r in g), total("live_missing")]

    table("正式窗口", ["条件","窗口","轨迹","调用","生成上限","实际生成","length","满额 stop",
                     "决策","监测告警窗口","快照缺读"], counts(data["windows"]))
    lines.extend(["以下配对变化均为 Cohort 除以对照后减一。"
                  "95% 区间按整个批次重新抽样，胜场只计严格改善。"
                  "去标记列仅供检查敏感性，含零分母的配对不计算比值。", ""])
    selected = {(t["scenario"],t["reference"],t["metric"]) for t in data["targets"]
                if t["estimand"] != "totals"}
    table("核心门槛涉及的配对比值",
          ["场景 / 参照 / 指标","变化","95% 下界","95% 上界","胜场","最差","留一下界","留一上界",
           "标记","去标记变化"],
          ([" / ".join(key),pct(x["paired_median"]),pct(x.get("low")),pct(x.get("high")),
            f'{x["wins"]}/{x["n"]}',pct(x["worst"]),pct(x.get("loo_min")),pct(x.get("loo_max")),
            x["flagged"],pct(x["clean_median"])] for x in data["effects"]
           if x["job"]=="qwen-main" and (key:=(x["scenario"],x["reference"],x["metric"])) in selected))
    controls = {(x["job"],x["scenario"],x["reference"]):x for x in data["effects"]
                if x["metric"]==SPEED}
    for (job,), g in split(data["summary"], ["job"]).items():
        def body():
            for x in sorted(g,key=lambda r:r["scenario"]):
                ref=controls.get((job,x["scenario"],x["strategy"]))
                yield [x["scenario"]+" / "+x["strategy"],x["n"],
                       f'{x[SPEED]:.2f}' if x["fixed"] else "—",
                       pct(ref["paired_median"]) if ref else "—", num(x["steps"]),
                       num(x["sum_scheduler_preemptions"]),num(x["sum_rescheduled_tokens"]),
                       num(x["first_p95"]),num(x.get("second_p95")),num(x.get("sum_history_refill_tokens")),
                       num(x["sum_output_tokens"]), num(x["sum_length"]+x["sum_stop_at_cap"])]
        table(job,["负载 / 策略","组数","token/s","Cohort 相对本行","步数","抢占","重调",
                   "首轮 ms","二轮 ms","历史补算","输出","用满"],body())

    def feedback():
        for (name,arm), g in split(data["answers"], ["scenario","strategy"]).items():
            count = lambda k:sum(r[k] for r in g)
            scores = Counter(x["last_strict"] for x in g)
            diff = sum(len({row["last_strict"]=="correct" for row in v})>1
                       for v in split(g,["repeat","group"]).values())
            yield [name+" / "+arm,len(g),sum(r["first_strict"]=="correct" for r in g),
                   len(g)-scores["format"],scores["correct"],count("last_loose_correct"),
                   count("last_copied17"),sum(x["gain"]>0 for x in g),sum(x["gain"]<0 for x in g),diff]
    table("奖励复核",["任务 / 策略","轨迹","首次正确","末答可解析","末答正确","宽松命中",
                     "末行 17","改对","失分","有分差组"],feedback())

    def waits():
        arms={"span","affinity","cohort","adaptive","wave"}
        q = [x for x in data["stages"] if x["job"]=="qwen-main" and
             x["strategy"] in arms and x["scenario"] in ("mixed_c8","multi_eos","long_tool","tool_wait")]
        for (name,turn,size,arm),g in sorted(split(q,["scenario","turn","budget","strategy"]).items()):
            yield [name+" / "+arm,turn,size,sum(x["n"] for x in g),
                   *(num(median(x[k+"_ms_p95"] for x in g)) for k in
                     ("client_queue","latency","ready_latency"))]
    lines.extend(["排队从任务就绪算至发出，调用从发出算至收到完整回答。"
                  "三列 P95 分别计算，同一行的前两列时间不能直接相加。", ""])
    table("排队与调用耗时",["任务 / 策略","轮次","上限","调用数","排队 ms","调用 ms","就绪至完成 ms"],waits())
    return "\n".join(lines).encode("utf-8")
