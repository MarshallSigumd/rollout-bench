"""Cross-check the entire protocol, publish complete tables and an offline dashboard."""
from __future__ import annotations

import argparse
import csv
import hashlib
import shutil
import tempfile
from pathlib import Path
from statistics import median

from .bench import csv_file
from .execute4 import matrix
from .round3_audit import require
from .round4_audit import audit, validate_protocol
from .round4_stats import aggregate, assessment, calibration, index_by, pair
from .study4 import ARMS
from .runner import percentile


def termination(source, rows):
    """A stop at the declared budget can have a different finish label."""
    for (job,), batch in index_by(rows, "job").items():
        with (source/job/"requests.csv").open(encoding="utf-8-sig", newline="") as f:
            calls = index_by(csv.DictReader(f), "window")
        require(set(calls) == {(r["window"],) for r in batch}, "termination window set")
        for row in batch:
            records = calls[row["window"],]
            require(all(0 < int(r["output_tokens"]) <= int(r["budget"])
                        and (r["finish_reason"] == "stop" or
                             (r["finish_reason"] == "length" and
                              int(r["output_tokens"]) == int(r["budget"]))) for r in records),
                    "finish reason or length")
            stopped = [r for r in records if r["finish_reason"] == "stop"]
            at_cap = sum(int(r["output_tokens"]) == int(r["budget"]) for r in records)
            stop_at_cap = sum(int(r["output_tokens"]) == int(r["budget"]) for r in stopped)
            require(len(records) == row["requests"] and len(stopped) == row["stopped"] and
                    at_cap == row["capped"]+stop_at_cap and
                    sum(int(r["output_tokens"]) for r in records) == row["output_tokens"] and
                    sum(int(r["budget"]) for r in records) == row["budget_tokens"],
                    "termination totals")
            yield dict(job=job, scenario=row["scenario"], strategy=row["strategy"],
                       repeat=row["repeat"], window=row["window"], fixed=row["fixed"],
                       requests=len(records), budget_tokens=row["budget_tokens"],
                       output_tokens=row["output_tokens"], length=row["capped"],
                       stop=len(stopped), stop_at_budget=stop_at_cap, equal_budget=at_cap,
                       stop_before_budget=len(stopped)-stop_at_cap)


def history_cost(source, rows):
    """Attribute revisit misses to the request overwriting the old slot.

    Multiple siblings may miss the same slot. These count token positions in
    the requesting sequences. Distinct overwritten versions are separate.
    """
    for (job,), batch in index_by(rows,"job").items():
        multi = {r["window"]:r for r in batch if r.get("turns")==2}
        if not multi:
            continue
        with (source/job/"requests.csv").open(encoding="utf-8-sig",newline="") as f:
            calls = index_by(csv.DictReader(f),"window","turn")
        with (source/job/"history.csv").open(encoding="utf-8-sig",newline="") as f:
            history = index_by(csv.DictReader(f),"window")
        require(set(multi)=={w for w, in history}, "missing per-block lineage")
        for name,r in multi.items():
            row = dict(job=job,scenario=r["scenario"],strategy=r["strategy"],repeat=r["repeat"],
                       window=name,history_tokens=r["history_tokens"],
                       history_refill_tokens=r["history_refill_tokens"],
                       lost_versions=r["block_unique_loss_events"])
            for turn in ("1","2"):
                records = calls[name,turn]
                require(len(records)==r["completed_trajectories"],"turn calls")
                for metric in ("client_queue_ms","ready_latency_ms"):
                    times = [float(rec[metric]) for rec in records]
                    row["turn"+turn+"_"+metric+"_mean"] = sum(times)/len(times)
                    row["turn"+turn+"_"+metric+"_p95"] = percentile(times,.95)
            segments = history[name,]
            for outcome in ("hit_same","hit_other","tail_miss","resident_miss",
                            "apc_off_miss","replaced_miss"):
                row[outcome] = sum(int(s["tokens"]) for s in segments if s["outcome"]==outcome)
            for turn in ("1","2"):
                for phase in ("prefill","decode"):
                    row["overwritten_by_"+turn+"_"+phase] = sum(
                        int(s["tokens"]) for s in segments if s["outcome"]=="replaced_miss"
                        and s["overwrite_turn"]==turn and s["overwrite_purpose"]==phase)
            require(sum(v for k,v in row.items() if k.startswith("overwritten_by_")) ==
                    row["replaced_miss"]==r["block_replaced_miss_tokens"],"overwriter identity")
            require(sum(v for k,v in row.items() if k.endswith("_miss"))==
                    r["history_refill_tokens"]==r["history_tokens"]-row["hit_same"]-row["hit_other"],
                    "revisit total")
            yield row


def capacities(rows, goal):
    controls = [r for r in rows if r["design"]=="main" and r["scenario"]=="four"
                and r["apc"]=="on" and r["model"]=="qwen"]
    require(len(index_by(controls,"plan_hash","budget_tokens","input_tokens","output_tokens"))==1,
            "capacity comparison changed workload")
    for (arm,), grouped in index_by(controls,"strategy").items():
        pools = index_by(grouped,"pool")
        reaching = []
        for (pool,), items in sorted(pools.items()):
            rate = median(r["output_tokens_s"] for r in items)
            if rate>=goal:
                reaching.append(pool)
            yield dict(strategy=arm,pool=pool,groups=len(items),target=goal,rate=rate,
                       meets=rate>=goal,minimum_observed_so_far=min(reaching, default=None),
                       preemptions=sum(r["preemptions"] for r in items),
                       replay=sum(r["rescheduled_tokens"] for r in items),
                       active_peak=median(r["kv_active_blocks_peak"] for r in items))


def conditions(rows):
    metrics = ("output_tokens_s","makespan_s","short_p95_ms","short_queue_p95_ms",
               "long_p95_ms","ready_latency_ms_p95","client_queue_ms_p95","max_queue_ms",
               "group_span_p95_ms","steps_s","scheduled_steps","active_mean","actual_mean",
               "prefill_tokens","duplicate_prefill_tokens","first_reuse_rate","history_reuse_rate",
               "history_refill_tokens","decision_ms","affinity_moves","max_bypassed",
               "client_cpu_ms","gpu_clock_mhz","gpu_temperature_c","memory_stall_fraction")
    counts = ("completed_trajectories","requests","input_tokens","budget_tokens","output_tokens",
              "stopped","capped","preemptions","rescheduled_tokens","history_tokens",
              "history_refill_tokens","block_history_hit_tokens","block_replaced_miss_tokens",
              "block_resident_miss_tokens","block_tail_miss_tokens","block_apc_off_miss_tokens",
              "first_format_errors","last_format_errors","first_copy17","last_copy17",
              "informative_groups","corrected_count","regressed_count")
    for (job,case,arm), items in index_by(rows,"job","scenario","strategy").items():
        result = dict(job=job,scenario=case,strategy=arm,n=len(items),fixed=items[0]["fixed"],
                      route=items[0]["route"],warned=sum(bool(r["warnings"]) for r in items))
        for k in metrics+counts:
            vals = [r[k] for r in items if r.get(k) is not None]
            if k in metrics:
                result[k] = median(vals) if vals else None
            if k in counts:
                result[k+"_sum"] = sum(vals) if vals else None
        for k in ("first_reward_mean","reward_mean"):
            vals = [r[k]*r["completed_trajectories"] for r in items if r.get(k) is not None]
            result[k+"_correct"] = round(sum(vals)) if vals else None
        yield result


def tables(data, pairs, *, extra=False, second="affinity"):
    ref = "adaptive" if extra else "baseline"
    title = "独立追加实验，未并入主矩阵" if extra else "全部实测条件"
    dashboard = "../round4/index.html" if extra else "index.html"
    lines = [f"# 第四轮 · {title}", "",
             f"[分析报告](../../docs/round4.md) · [主试验看板]({dashboard}) · [配对明细](pairs.csv) · "
             "[置信区间与敏感性](aggregate.csv) · [历史与奖励](conditions.csv) · [验收](targets.csv)", "",
             "每行是一种策略在该条件的全部窗口。吞吐、耗时和步数取中位数，调用、输出、length、抢占、重调、历史补算取合计。"
             "length 为引擎结束原因，另见[实际用满预算与 stop 交叉表](termination.csv)。"
             "对照列给出同组吞吐比减一的中位数。固定组必须满足等量核验。自然停止、开发与校准组不列提速。"
             "“—”表示不适用或未观测。", ""]
    changes = {(r["job"],r["scenario"],r["strategy"],r["control"]):
               r.get("output_tokens_s_pct_median") for r in aggregate(pairs)}
    def val(x,d=0):
        return "—" if x is None else f"{x:,.{d}f}"
    for (job,case), group in index_by(data,"job","scenario").items():
        lines.extend([f"## {job} · {case}", "",
                      f"[窗口明细]({job}/summary.json) · [请求]({job}/requests.csv) · "
                      f"[选择记录]({job}/decisions.csv) · [同题完成跨度]({job}/groups.csv)", "",
                      f"| 策略 | 重复 | 调用 | 输出 | length | token/s | 批耗时 s | 步数 | 抢占 | 重调 | 历史补算 | 相对{ref} | 相对{'亲和' if second=='affinity' else second} |",
                      "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"])
        for r in group:
            def change(which):
                x = changes.get((job,case,r["strategy"],which))
                return "—" if x is None else f"{x:+.2f}%"
            values = [r["strategy"],r["n"],val(r["requests_sum"]),val(r["output_tokens_sum"]),
                      r["capped_sum"],val(r["output_tokens_s"],2),val(r["makespan_s"],2),
                      val(r["scheduled_steps"],1),val(r["preemptions_sum"]),
                      val(r["rescheduled_tokens_sum"]),val(r["history_refill_tokens_sum"]),
                      change(ref),change(second)]
            lines.append("| "+" | ".join(map(str,values))+" |")
        lines.append("")
    return "\n".join(lines)


def build(rows, out, source):
    from .round4_view import render
    from .round4_cost import opportunity
    targets = matrix()["targets"]
    require(len({r["cache_salt"] for r in rows})==len(rows), "cache salt reused across windows")
    for job in matrix()["jobs"]:
        selected = [r for r in rows if r["job"]==job["job"]]
        n = len(ARMS[job["design"]])
        require(len(selected)==n*len(job["cases"])*job["repeats"], "incomplete experiment")
        if job["job"]=="main-qwen":
            require(job["repeats"]==targets["main_repeats"],"repeat count")
            for case in job["cases"]:
                ordered = [[r["strategy"] for r in batch] for batch in index_by(
                    [r for r in selected if r["scenario"] == case],"repeat").values()]
                require(all(ordered[i][::-1] == ordered[i+n] for i in range(n))
                        and all(len(set(column))==n for column in zip(*ordered[:n])),
                        "unbalanced order")
    pairs = pair(rows)
    by_condition = list(conditions(rows))
    csv_file(out/"windows.csv", rows)
    csv_file(out/"conditions.csv", by_condition)
    csv_file(out/"pairs.csv",pairs)
    csv_file(out/"aggregate.csv",list(aggregate(pairs)))
    csv_file(out/"calibration.csv",calibration(rows))
    csv_file(out/"history-cost.csv",list(history_cost(source,rows)))
    csv_file(out/"termination.csv",list(termination(source,rows)))
    csv_file(out/"opportunity.csv",list(opportunity(source,rows)))
    csv_file(out/"targets.csv",assessment(pairs,targets))
    csv_file(out/"capacity.csv",list(capacities(rows,targets["capacity_tok_s"])))
    (out/"tables.md").write_text(tables(by_condition,pairs),encoding="utf-8",newline="\n")
    (out/"index.html").write_text(render(rows),encoding="utf-8",newline="\n")


def files(root):
    for path in sorted(root.rglob("*")):
        if path.is_file() and path.name != "checksums.sha256" and path.suffix != ".log":
            yield path


def checksums(root):
    return "".join(hashlib.sha256(p.read_bytes()).hexdigest()+"  "+p.relative_to(root).as_posix()+"\n"
                   for p in files(root))


def campaign(source, publish=None, *, write=False, decode=False):
    validate_protocol(source)
    rows = []
    for job in matrix()["jobs"]:
        job_name = job["job"]
        batch = audit(source/job_name, write=write, tokenizer_check=decode)
        rows.extend(batch)
        print("Verified",job_name,len(batch),sum(r["requests"] for r in batch),
              sum(r["output_tokens"] for r in batch),flush=True)
    if publish:
        publish.mkdir(parents=True,exist_ok=False)
        for name in matrix()["jobs"]:
            parent = source/name["job"]
            for path in files(parent):
                target = publish/path.relative_to(source)
                target.parent.mkdir(parents=True,exist_ok=True)
                shutil.copyfile(path,target)
        shutil.copyfile(source/"protocol.json",publish/"protocol.json")
        build(rows,publish,publish)
        (publish/"checksums.sha256").write_text(checksums(publish),encoding="utf-8",newline="\n")
    else:
        require((source/"checksums.sha256").read_bytes()==checksums(source).encode(),"archive checksum")
        with tempfile.TemporaryDirectory() as td:
            dest = Path(td)
            build(rows,dest,source)
            for path in dest.iterdir():
                require(path.read_bytes()==(source/path.name).read_bytes(),"changed "+path.name)
    print("Windows, trajectories, calls, generated tokens:",len(rows),
          *(sum(r[k] for r in rows) for k in ("completed_trajectories","requests","output_tokens")))
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path,help="Archive or completed raw campaign")
    p.add_argument("--publish", type=Path,help="New directory for an audited copy")
    p.add_argument("--decode",action="store_true",help="Check plans and answers with native tokenizers")
    p.add_argument("--write",action="store_true",help="Build missing derived files in raw captures")
    args = p.parse_args()
    if args.write and not args.publish:
        p.error("Use --write only for a new publication")
    campaign(**vars(args))


if __name__ == "__main__":
    main()
