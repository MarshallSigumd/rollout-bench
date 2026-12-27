"""Paired block-level statistics. Natural completions never count towards speed gains."""
from __future__ import annotations

import hashlib
import itertools
import random
from collections import Counter, defaultdict
from statistics import median
from .round3_audit import require
from .runner import percentile

SPEED="output_tokens_s"
METRICS=(SPEED,"scheduled_tokens","prefill","steps","group_span_ms","ready_latency_ms_p95",
         "p95_64","p95_128","p95_192","p95_256","first_p95","first_queue_p95",
         "second_p95","history_miss","history_refill_tokens","block_replaced_miss_tokens",
         "block_tail_miss_tokens","ttft_ms_p95","max_bypass","client_ms",
         "scheduler_preemptions","rescheduled_tokens","kv_active_blocks_peak")
NATURAL={"first_p95","second_p95","first_queue_p95","history_miss","history_refill_tokens",
         "block_replaced_miss_tokens","block_tail_miss_tokens"}


def split(rows, fields):
    groups=defaultdict(list)
    for r in rows:
        groups[tuple(r[k] for k in fields)].append(r)
    return groups


def summary(rows):
    result=[]
    for (job,case,arm),group in split(rows,["job","scenario","strategy"]).items():
        first=group[0]
        entry=dict(job=job,scenario=case,strategy=arm,model=first["model"],pool=first["pool"],
                   apc=first["apc"],fixed=first["fixed"],n=len(group))
        fields=METRICS+("power_w","sm_mhz","temperature_c","rescheduled_ratio",
                         "client_queue_ms_p95","read_ms","decisions_ms","gate_ms","makespan_s",
                         "gpu_peak","live_samples","live_missing","memory_stall")
        for field in fields:
            values=[r[field] for r in group if r.get(field) is not None]
            if values:
                entry[field]=median(values)
        for field in ("requests","completed_trajectories","output_tokens","budget_tokens","input_tokens",
                      "scheduler_preemptions","rescheduled_tokens","length","stop_at_cap",
                      "history_refill_tokens","history_tokens","block_replaced_miss_tokens",
                      "block_tail_miss_tokens","block_resident_miss_tokens","first_reward",
                      "final_reward","informative_groups","gpu_missing","live_missing","decisions"):
            if any(r.get(field) is not None for r in group):
                entry["sum_"+field]=sum(r.get(field) or 0 for r in group)
        entry["warnings"]=sum(bool(r["warnings"]) for r in group)
        result.append(entry)
    return result


def uncertainty(values):
    """Resample whole pairs, never sibling completions. Deterministic percentile interval."""
    n=len(values)
    if n==1:
        return dict(low=None,high=None,loo_min=None,loo_max=None)
    omitted=[median(values[:k]+values[k+1:]) for k in range(n)]
    if n<=4:
        dist=[median(b) for b in itertools.product(values,repeat=n)]
    else:
        rng=random.Random(51071)
        dist=[median(rng.choices(values,k=n)) for _ in range(5000)]
    return dict(low=percentile(dist,.025),high=percentile(dist,.975),
                loo_min=min(omitted),loo_max=max(omitted))


def paired(rows):
    pairs=[]
    for (job,case,repeat),g in split(rows,["job","scenario","repeat"]).items():
        arms={r["strategy"]:r for r in g}
        require(len(g)==len(arms) and "cohort" in arms,"missing or duplicate arm")
        new=arms.pop("cohort")
        for ref,r in arms.items():
            require(all(r[k]==new[k] for k in ("model","plan_hash","fixed","requests","budget_tokens",
                                                  "pool","apc")),"plans not paired")
            if new["fixed"]:
                require(r["output_tokens"]==new["output_tokens"]==r["budget_tokens"] and
                        r["input_tokens"]==new["input_tokens"],"work changed")
            for metric in METRICS:
                if not new["fixed"] and metric not in NATURAL:
                    continue
                v,b=new.get(metric),r.get(metric)
                if v is None or b is None:
                    continue
                pairs.append(dict(job=job,scenario=case,repeat=repeat,reference=ref,metric=metric,
                                  fixed=new["fixed"],cohort=v,control=b,delta=v-b,
                                  ratio=v/b if b else None,
                                  flagged=bool(r["warnings"] or new["warnings"] or
                                              max(r["memory_stall"],new["memory_stall"])>.01)))
    aggregate=[]
    for (job,case,ref,m),g in split(pairs,["job","scenario","reference","metric"]).items():
        ratios=[r["ratio"] for r in g if r["ratio"] is not None]
        clean=[r["ratio"] for r in g if r["ratio"] is not None and not r["flagged"]]
        benefit=1 if m==SPEED else -1
        comparable=len(ratios)==len(g)
        aggregate.append(dict(job=job,scenario=case,reference=ref,metric=m,n=len(g),
                     wins=sum(r["delta"]*benefit>0 for r in g),
                     ties=sum(r["delta"]==0 for r in g),
                     added_with_zero_control=sum(r["cohort"] for r in g if r["control"]==0),
                     paired_median=median(ratios) if comparable else None,
                     worst=(min(ratios) if benefit==1 else max(ratios)) if comparable else None,
                     cohort_sum=sum(r["cohort"] for r in g),reference_sum=sum(r["control"] for r in g),
                     flagged=sum(r["flagged"] for r in g),clean_n=len(clean),
                     clean_median=median(clean) if clean else None,
                     **(uncertainty(ratios) if comparable else {})))
    return pairs,aggregate


def gates(aggregate,t):
    table={(r["job"],r["scenario"],r["reference"],r["metric"]):r for r in aggregate}
    checks=[]
    def check(c,b,k,threshold,larger=False,total=False):
        r=table["qwen-main",c,b,k]
        v=r["paired_median"]
        a,r0=r["cohort_sum"],r["reference_sum"]
        if total:
            v=a/r0 if r0 else None
        zero=total and not r0
        passed=(a==0 if zero else False if v is None else v>=threshold if larger else v<=threshold)
        checks.append(dict(scenario=c,reference=b,metric=k,n=r["n"],
                           estimand="totals" if total else "median of paired ratios",
                           ratio=v,cohort_sum=a,reference_sum=r0,
                           threshold=threshold,relation=">=" if larger else "<=",passed=passed))
    g=t["grouped_vs_adaptive"]
    check("grouped","adaptive",SPEED,g["throughput_min"],True)
    check("grouped","adaptive","scheduler_preemptions",g["preemptions_max"],total=True)
    check("grouped","adaptive","rescheduled_tokens",g["replay_max"],total=True)
    check("grouped","adaptive","group_span_ms",g["group_span_p95_max"])
    m=t["mixed_vs_span"]
    check("mixed_c8","span",SPEED,m["throughput_min"],True)
    for n in [64,128,192,256]:
        check("mixed_c8","span","p95_"+str(n),m[f"p95_{n}_max"])
    check("mixed_c8","span","ready_latency_ms_p95",m["all_p95_max"])
    for k,limit in (("scheduler_preemptions","new_preemptions_max"),
                    ("rescheduled_tokens","new_replay_max")):
        check("mixed_c8","span",k,1,total=True)
        extra=table["qwen-main","mixed_c8","span",k]["added_with_zero_control"]
        checks[-1].update(added_with_zero_control=extra,allowed_with_zero_control=m[limit],
                          passed=checks[-1]["passed"] and extra<=m[limit])
    h=t["tool_vs_affinity"]
    check("tool_wait","affinity",SPEED,h["short_throughput_min"],True)
    for k,f in [("history_miss","natural_miss_ratio_max"),
                ("first_p95","first_p95_max"),("second_p95","second_p95_max")]:
        check("multi_eos","affinity",k,h[f])
    check("four","baseline",SPEED,t["sharing"]["four_vs_baseline_min"],True)
    for c in ["four","random","fanout"]:
        check(c,"affinity",SPEED,t["sharing"]["vs_affinity_min"],True)
    return checks
