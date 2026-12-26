"""Matched-batch inference. Never estimate speedup for natural termination."""
from __future__ import annotations

import random
from collections import defaultdict
from statistics import median

from .round3_audit import require
from .runner import percentile
from .study4 import ARMS


def index_by(items, *fields):
    groups = defaultdict(list)
    for r in items:
        groups[tuple(r[k] for k in fields)].append(r)
    return groups


def edges(design):
    if design == "main":
        return [("adaptive", arm) for arm in ("baseline","kv","span","affinity")] + [
            ("affinity","baseline"),("span","baseline"),("kv","baseline")]
    if design == "ablation":
        return [("affinity","span"),("gate","affinity"),("fair","gate"),("adaptive","fair"),
                ("adaptive","affinity"),("adaptive","static"),("adaptive","span")]
    if design == "refinement":
        return [("balanced","adaptive"),("balanced","affinity"),("adaptive","affinity")]
    if design == "release":
        return [("wave","adaptive"),("wave","span"),("adaptive","span")]
    return []


def ratios(a, b, speed_ok):
    def delta(x,y):
        return 100*(x/y-1) if x is not None and y else None
    speed = ("output_tokens_s","makespan_s","steps_s","output_per_step",
             "scheduled_steps","prefill_tokens","short_p95_ms","short_queue_p95_ms",
             "long_p95_ms","ready_latency_ms_p95","client_queue_ms_p95")
    out = {k+"_pct":delta(a.get(k),b.get(k)) if speed_ok else None for k in speed}
    for k in ("actual_mean","history_refill_tokens","decision_ms"):
        out[k+"_pct"] = delta(a.get(k),b.get(k))
    def miss(r):
        return (r["history_refill_tokens"]/r["history_tokens"]) if r.get("history_tokens") else None
    out["history_miss_pct"] = delta(miss(a),miss(b))
    return out


def pair(rows):
    out = []
    groups = index_by(rows, "job","scenario","repeat")
    for (job,scenario,repeat), items in groups.items():
        a = items[0]
        design = a["design"]
        lookup = {r["strategy"]:r for r in items}
        require(set(lookup) == set(ARMS[design]) and len(lookup) == len(items),
                "unmatched policy set")
        require(len(index_by(items,"design","model","pool","apc","fixed","plan_hash",
                             "requests","completed_trajectories","budget_tokens")) == 1,
                "unmatched workload")
        for r in items:
            require(r["audit_pass"] and r["successful_requests"] == r["requests"] ==
                    r["planned_requests"] == r["capped"]+r["stopped"] and
                    r["completed_trajectories"] == r["planned_trajectories"], "incomplete calls")
            if r["fixed"]:
                require(r["budget_tokens"] == r["output_tokens"] and r["capped"] == r["requests"],
                        "shortened generation")
        same = len(index_by(items,"input_tokens","output_tokens","capped","stopped")) == 1
        comparable = a["fixed"] and same
        for left, right in edges(design):
            x,y = lookup[left],lookup[right]
            d = dict(job=job,scenario=scenario,design=design,repeat=repeat,
                     strategy=left,control=right,model=a["model"],pool=a["pool"],apc=a["apc"],
                     comparable=comparable, reason="" if comparable else
                     ("natural" if not a["fixed"] else "work differs"),
                     plan_hash=a["plan_hash"],requests=a["requests"],budget=a["budget_tokens"],
                     order="/".join(lookup), warnings=len(x["warnings"])+len(y["warnings"]),
                     max_memory_stall=max(x["memory_stall_fraction"],y["memory_stall_fraction"]))
            for prefix, row in (("new",x),("ref",y)):
                for name in ("input_tokens","output_tokens","output_tokens_s","capped","stopped",
                             "preemptions","rescheduled_tokens","short_p95_ms","history_tokens",
                             "history_refill_tokens","reward_mean"):
                    d[prefix+"_"+name] = row.get(name)
            d.update(ratios(x,y,comparable))
            out.append(d)
    return out


def interval(values):
    """Paired batch resampling. Very small exploratory groups get no interval."""
    n = len(values)
    if n < 5:
        return None, None
    rng = random.Random(4224)
    sample = [median(rng.choices(values,k=n)) for _ in range(3000)]
    return tuple(percentile(sample,q) for q in (.025,.975))


def describe(values, *, lower=False):
    if not values:
        return {}
    lo,hi = interval(values)
    n = len(values)
    loo = [median(values[:i]+values[i+1:]) for i in range(n)] if n>1 else []
    return dict(n=n, median=median(values),wins=sum(x<0 if lower else x>0 for x in values),
                worst=(max if lower else min)(values),best=(min if lower else max)(values),p025=lo,p975=hi,
                loo_min=min(loo,default=None),loo_max=max(loo,default=None))


def aggregate(pairs):
    for (job,scenario,arm,control), items in index_by(
            pairs,"job","scenario","strategy","control").items():
        row = dict(job=job,scenario=scenario,strategy=arm,control=control,groups=len(items))
        for k in items[0]:
            if k.endswith("_pct"):
                values = [p[k] for p in items if p[k] is not None]
                if k in ("output_tokens_s_pct","history_miss_pct","short_p95_ms_pct"):
                    for name,val in describe(values,lower=k!="output_tokens_s_pct").items():
                        row[k+"_"+name] = val
                else:
                    row[k] = median(values) if values else None
        clean = [p["output_tokens_s_pct"] for p in items if p["comparable"] and
                 not p["warnings"] and p["max_memory_stall"] <= .01]
        row["sensitivity_n"] = len(clean)
        row["sensitivity_median"] = median(clean) if clean else None
        yield row


def calibration(rows):
    result = []
    for (scenario,repeat),items in index_by(
            [r for r in rows if r["design"]=="calibration"],"scenario","repeat").items():
        lookup = {r["probe"]:r for r in items}
        require(len(items) == 3 and set(lookup) == {"stock","end","block"} and
                len(index_by(items,"plan_hash","requests","input_tokens","output_tokens",
                             "capped","budget_tokens","model","pool","apc")) == 1,
                "incomplete calibration")
        d = dict(scenario=scenario,repeat=repeat)
        for name,item in lookup.items():
            for key in ("output_tokens_s","makespan_s","client_cpu_ms","gpu_clock_mhz",
                        "gpu_temperature_c","memory_stall_fraction"):
                d[name+"_"+key] = item[key]
            if name != "stock":
                d[name+"_vs_stock_pct"] = 100*(item["output_tokens_s"]/lookup["stock"]["output_tokens_s"]-1)
        result.append(d)
    return result


def assessment(pairs, targets):
    """Apply the frozen goals by condition. No ratios of natural throughputs."""
    results = []
    def goal(job,case,ref,metric,target,direction):
        subset = [p for p in pairs if (p["job"],p["scenario"],p["strategy"],p["control"]) ==
                  (job,case,"adaptive",ref)]
        vals = [p[metric] for p in subset if p[metric] is not None]
        ratio = 1+median(vals)/100 if vals else None
        ok = (ratio>=target if direction=="min" else ratio<=target) if ratio is not None else None
        results.append(dict(job=job,scenario=case,control=ref,measure=metric,valid=len(vals),
                            planned=len(subset),ratio=ratio,direction=direction,threshold=target,
                            passed=ok if len(vals)==len(subset) else None))
    main = "main-qwen"
    speed = "output_tokens_s_pct"
    for key in ("four","random","fanout"):
        goal(main,key,"affinity",speed,targets["high_affinity_ratio"],"min")
    goal(main,"four","baseline",speed,targets["interleaved_baseline_ratio"],"min")
    for job,key in ((main,"grouped"),(main,"compact"),(main,"independent"),("capacity511","four")):
        goal(job,key,"baseline",speed,targets["negative_baseline_ratio"],"min")
    goal(main,"mixed_c8","span","short_p95_ms_pct",targets["mixed_short_p95_span_ratio"],"max")
    goal(main,"mixed_c8","span",speed,targets["mixed_speed_span_ratio"],"min")
    goal(main,"multi_eos","affinity","history_miss_pct",targets["natural_miss_affinity_ratio"],"max")
    return results
