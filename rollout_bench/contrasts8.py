"""Descriptive launch-paired estimates, keeping every measured launch."""
from collections import defaultdict
from statistics import median
import csv
import json
from .audit8 import OUT, GATES, ROOT8
from .archive5 import table
from .study7 import write, read, require, load
from .offline7 import ci


def read_csv(path):
    with path.open(encoding="utf-8-sig",newline="") as f:
        return list(csv.DictReader(f))


def family(name):
    if name.startswith("hold"):
        return "hold"
    for c in ("fixed","rotate","b464","b496","c4","pool152"):
        if name.startswith(c):
            return c
    return name


def number(row,k):
    return None if row.get(k,"") in ("","None") else float(row[k])


def middle(items):
    seq = list(items)
    return median(seq) if seq else None


def estimate(records):
    v = [x["value"] for x in records if x["value"] is not None]
    def sub(fn):
        return middle(x["value"] for x in records if x["value"] is not None and fn(x))
    loo = [median(v[:i]+v[i+1:]) for i in range(len(v))] if len(v)>1 else []
    m,lo,hi = ci(v)
    return dict(n=len(records),valid=len(v),double_zero=sum(x["both_zero"] for x in records),
                median=m,low=lo,high=hi,minimum=min(v,default=None),maximum=max(v,default=None),
                clean=sub(lambda x:not x["flags"]),board_unmarked=sub(lambda x:not x["board_flags"]),
                left_first=sub(lambda x:x["first"]),right_first=sub(lambda x:not x["first"]),
                days={day:sub(lambda x:x["day"]==day) for day in sorted({x["day"] for x in records})},
                loo_min=min(loo,default=None),loo_max=max(loo,default=None))


def compare(rows):
    pairs = []
    grouped = defaultdict(dict)
    for r in rows:
        grouped[r["job"],r["case"]][r["strategy"]] = r
    for (job,c),by in grouped.items():
        if "blind_A" in by:
            comparisons = [("blind_A","blind_B")]
        else:
            comparisons = [(a,b) for a in by for b in ("V","V18","affinity","hard")
                           if a!=b and b in by and a not in ("D16","D18")]
            comparisons += [(a,b) for a,b in [("D16","S16"),("D18","S18"),("S18","S16"),("D18","D16")]
                            if a in by and b in by]
        for a,b in comparisons:
            x,y = by[a],by[b]
            def push(name,k,operation):
                l,r = number(x,k),number(y,k)
                v = None
                if l is not None and r is not None:
                    if operation=="difference":
                        v = l-r
                    elif r!=0:
                        v = l/r
                pairs.append(dict(job=job,case=c,condition=family(c),left=a,right=b,metric=name,
                                 method=operation,value=v,l=l,r=r,both_zero=l==r==0,
                                 first=int(x["pos"])<int(y["pos"]),flags=x["flags"],
                                 board_flags=x["board_flags"],day=x["day"]))
            if a.startswith("D"):
                for k in ("G","steps","actual_overlap","decode_overlap","output_overlap","span",
                          "history_refill_tokens","ready_queue_p95","ready_end_p95","makespan_s"):
                    push(k,k,"difference")
                continue
            for k in ("steps","history_refill_tokens","prefill","makespan_s","first_p95",
                      "return_queue_p95","second_p95","rank8_end_ms","rescheduled_tokens",
                      "scheduler_preemptions","decisions_ms","elapsed_per_step_ms","physical_peak",
                      "four_output_steps","four_decode_steps","block_replaced_miss_tokens","history_reuse_rate"):
                push(k,k,"difference")
            for k in ("output_tokens_s","corrected","makespan_s","return_queue_p95","second_p95",
                      "history_refill_tokens","rescheduled_tokens","scheduler_preemptions"):
                push(k+"_ratio",k,"ratio")
    grouped = defaultdict(list)
    for row in pairs:
        grouped[row["condition"],row["left"],row["right"],row["metric"]].append(row)
    stats = [dict(condition=c,left=a,right=b,metric=m,**estimate(v)) for (c,a,b,m),v in sorted(grouped.items())]
    return pairs,stats


def loads(stage):
    d = OUT/stage
    rows = [w for w in read_csv(d/"windows.csv") if w["role"]=="test"]
    info = {w["job"]:w["board_flags"] for w in read_csv(d/"launches.csv")}
    detail = {x["window"]:x for x in read_csv(d/"branch.csv")} if (d/"branch.csv").exists() else {}
    for row in rows:
        if detail:
            row.update(detail[row["window"]])
        row["board_flags"] = info[row["job"]]
    return rows


def stage_tables(stage,dest):
    data = loads(stage)
    pairs,stats = compare(data)
    table(dest/(stage+"-paired.csv"),pairs)
    table(dest/(stage+"-estimates.csv"),stats)
    items = []
    for c,a in sorted({(family(x["case"]),x["strategy"]) for x in data}):
        v = [r for r in data if family(r["case"])==c and r["strategy"]==a]
        out = dict(condition=c,arm=a,n=len(v))
        for k in ("hit","assigned","deviation","same","executed","offer","deny","valid","safe","clean"):
            if k in v[0]:
                out[k] = sum(x[k]=="True" for x in v)
        for k in ("G","steps","output_tokens_s","corrected","makespan_s","elapsed_per_step_ms","span",
                  "actual_overlap","decode_overlap","output_overlap","history_refill_tokens","decisions_ms",
                  "history_reuse_rate","block_replaced_miss_tokens","block_tail_miss_tokens",
                  "block_resident_miss_tokens","block_window_evictions","first_p95","return_queue_p95",
                  "second_p95","last_topic_end_ms","physical_peak","four_output_steps","four_decode_steps",
                  "rank8_end_ms","prefill","hard_excess","first_queue_p95","ready_queue_p95","ready_end_p95"):
            out[k] = middle(number(x,k) for x in v if number(x,k) is not None)
        out.update(worst=max(float(r["makespan_s"]) for r in v),
                   worst_window=max(v,key=lambda r:float(r["makespan_s"]))["window"])
        items.append(out)
    table(dest/(stage+"-arms.csv"),items)
    return items


def inventory(stages):
    entries = []
    all_salts = set()
    for stage in stages:
        a = read_csv(OUT/stage/"windows.csv")
        j = read_csv(OUT/stage/"launches.csv")
        tests = [w for w in a if w["role"]=="test"]
        for w in a:
            require(w["salt"] not in all_salts,"window isolation")
            all_salts.add(w["salt"])
        def total(k,rows=tests):
            return sum(int(w[k]) for w in rows)
        def med(k):
            return middle(number(w,k) for w in a if number(w,k) is not None)
        item = dict(stage=stage,starts=len(j),windows=len(tests),references=len(a)-len(tests),
                    calls=total("requests"),output=total("output_tokens"),budget=total("budget_tokens"),
                    failed=total("failed_requests"),skipped=total("skipped_requests"),
                    preempt=total("scheduler_preemptions",a),replay=total("rescheduled_tokens",a),
                    full_excess=total("hard_excess"),peak=max(int(w["physical_peak"]) for w in a),
                    device_seconds=sum(float(x["duration"]) for x in j),test_seconds=sum(float(w["makespan_s"]) for w in tests),
                    clean=sum(not q["flags"] for q in j),board=sum(not q["board_flags"] for q in j),
                    temp=med("temperature_c"),power=med("power_w"),clock=med("sm_mhz"),
                    peak_mib=max(float(w["gpu_peak"]) for w in a if w["gpu_peak"]),
                    reference_calls=total("requests",a)-total("requests"),
                    reference_tokens=total("output_tokens",a)-total("output_tokens"),
                    **{k:sum(int(q[k]) for q in j) for k in ("checks","external","unknown","missing_proc")})
        entries.append(item)
    return entries


def main(dest=OUT/"summary"):
    stages = [k for k in ("cal","aa","dev","confirm","bound","p4","follow")
              if (OUT/k/"windows.csv").exists()]
    for stage in stages:
        if stage in ("aa","dev","confirm","bound"):
            stage_tables(stage,dest)
    totals = inventory(stages)
    table(dest/"coverage.csv",totals)
    write(dest/"coverage.json",totals)
    return totals


if __name__=="__main__":
    print([x["stage"] for x in main()])
