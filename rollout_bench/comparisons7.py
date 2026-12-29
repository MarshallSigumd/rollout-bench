"""Launch-paired effect sizes and pre-registered direction checks."""
import argparse
import csv
from collections import defaultdict
from statistics import median
from .archive5 import table
from .audit7 import OUT
from .offline7 import ci
from .study7 import require,read,DEST

SPEED = "output_tokens_s"
GATES = DEST/"gates"
COMMON = (SPEED,"makespan_s","steps","elapsed_per_step_ms","mean_step_ms","prefill",
          "scheduler_preemptions","rescheduled_tokens","ready_latency_ms_p95",
          "first_group_ms","half_group_ms","all_group_ms","tail_low_steps","group_span_ms")
P1 = ("first_p95","second_p95","history_miss","return_queue_p95","four_decode_steps",
      "four_output_steps","four_decode_longest","four_output_longest","rank7_end_ms",
      "rank8_end_ms","last_topic_issue_ms","last_topic_end_ms","block_replaced_miss_tokens",
      "client_four_steps","changed_head","moved","first_queue_p95","output_tokens","length")
DIFF = {"four_decode_steps","four_output_steps","four_decode_longest","four_output_longest",
        "block_replaced_miss_tokens","client_four_steps","changed_head","moved",
        "steps","tail_low_steps","output_tokens","length"}


def read_csv(path):
    with path.open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def lookup(stage):
    groups = defaultdict(dict)
    for r in read_csv(OUT/stage/"windows.csv"):
        if r["role"]=="test":
            group = groups[r["case"],r["job"]]
            require(r["strategy"] not in group,"duplicate strategy")
            group[r["strategy"]] = r
    return groups


def pairs(stage,arms):
    if stage=="base":
        return [(a,"affinity") for a in arms if a!="affinity"]+[("L","keep_root6")]
    if stage=="early":
        selected = read(GATES/"development.json")
        return ([(a,"affinity") for a in arms if a!="affinity"]+
             [(selected["candidate"],selected["strongest"])]+
             [(a,"keep_root6") for a in ("E","EH","EC","ER","L")]+
             [("E",a) for a in ("EH","ER","EC")])
    if stage=="group":
        return [("width7",a) for a in arms if a!="width7"]+[("sorted7","baseline")]
    if stage=="group_off":
        return [("width7",a) for a in arms if a!="width7"]
    if stage=="arrival":
        return [(a,"span") for a in arms if a!="span"]+[(a,"neutral7") for a in ("short7","age7","fill7")]
    if stage=="feedback":
        return [(a,"affinity") for a in arms if a!="affinity"]
    if stage=="observation":
        return [("E",a) for a in ("V","EH","strictE","third","keep_queue6")]+[("V","keep_root6")]
    if stage=="scope":
        return [("E",a) for a in ("tool16","all20","E_plain")]+[("L","L_plain"),("Z","Z_plain")]
    if stage=="first":
        return [("V",a) for a in arms if a!="V"]+[("history","growth")]
    if stage=="width":
        return [("V",a) for a in arms if a!="V"]
    if stage=="cross":
        return [("V","V_plain"),("Z","Z_plain"),("V","Z"),("V_plain","Z_plain"),("G","L"),("V","strict")]
    if stage in ("unequal","wait"):
        return [("E",a) for a in arms if a!="E"]+[("EH","V")]
    if stage=="predict":
        return [("M",a) for a in arms if a!="M"]+[("G","L")]
    if stage in ("morder","mreverse"):
        return [("M","L"),("M","M_plain"),("L","L_plain")]
    if "baseline" in arms:
        return [("tide",a) for a in arms if a!="tide"]+[("sorted7","baseline")]
    raise ValueError(stage)


def stats(v):
    return median(v) if v else None


def effect(launches,a,b,metric,diff):
    xa,xb = [r[a] for r in launches],[r[b] for r in launches]
    if not all(s.get(metric) for s in xa+xb):
        return None
    x = [float(s[metric]) for s in xa]
    y = [float(s[metric]) for s in xb]
    both_zero = not any(x+y)
    if diff:
        kind = "delta"
    elif any(t==0 for t in y):
        kind = "both_zero" if both_zero else "positive_over_zero" if any(
            p>0 and q==0 for p,q in zip(x,y)) else "undefined"
    else:
        kind = "ratio"
    values = [p/q if kind=="ratio" else p-q for p,q in zip(x,y)]
    point,lo,hi = ci(values)
    low_good = metric not in (SPEED,"four_output_steps","four_decode_steps","four_decode_longest",
                             "four_output_longest")
    rows = [dict(job=r["job"],x=p,y=q,estimate=m,flags=r["flags"],reverse=r["reverse"],
                 prior=r["pos"],control_order=t["pos"],day=r["day"])
            for r,t,p,q,m in zip(xa,xb,x,y,values)]
    clean = [v for v in rows if not v["flags"]]
    leave = [median(values[:i]+values[i+1:]) for i in range(len(values))] if len(values)>1 else []
    forward,reverse = [[r["estimate"] for r in rows if r["reverse"]==t] for t in ("False","True")]
    byday = {day:stats([r["estimate"] for r in rows if r["day"]==day]) for day in sorted({r["day"] for r in rows})}
    cor = ci([float(x["corrected"])/float(y["corrected"]) for x,y in zip(xa,xb)]) if metric==SPEED else None
    worst = (max if low_good else min)(rows,key=lambda t:t["estimate"])
    summary = dict(metric=metric,quantity=kind,n=len(rows),x=median(x),y=median(y),total_x=sum(x),
                   total_y=sum(y),estimate=point,lo=lo,hi=hi,worst=worst["estimate"],worst_job=worst["job"],
                   clean_n=len(clean),clean=stats([r["estimate"] for r in clean]),
                   marked=stats([r["estimate"] for r in rows if r["flags"]]),
                   forward=stats(forward),reverse=stats(reverse),leave_min=min(leave,default=None),
                   leave_max=max(leave,default=None),by_day=byday,corrected=cor)
    return summary,rows


def bound(stage,c,a,b,k):
    if stage=="group" and c=="grouped" and a=="width7":
        if k==SPEED and b in ("cohort","adaptive","sorted7"):
            return ">=",{"adaptive":.95,"cohort":.98,"sorted7":1}[b]
        if k in ("scheduler_preemptions","rescheduled_tokens","group_span_ms") and b=="adaptive":
            return "<=",1 if k=="group_span_ms" else .5
    if stage=="arrival" and b=="span":
        if c=="mixed_c8" and k.startswith("p95_") and k[4:].isdecimal():
            return "<=",.85 if k=="p95_64" else 1.10
        if c=="mixed_c8" and k=="ready_latency_ms_p95":
            return "<=",1.05
        if c in ("stream_front","stream_tail"):
            if k=="p95_64":
                return "<=",1
            if k==SPEED:
                return ">=",.95
    return None


def make(stage):
    groups = lookup(stage)
    estimates,points,targets = [],[],[]
    for case in sorted({c for c,j in groups}):
        starts = [g for (c,j),g in sorted(groups.items()) if c==case]
        arms = sorted(starts[0])
        require(all(sorted(s)==arms for s in starts),"incomplete match")
        metrics = list(COMMON)
        if starts[0][arms[0]]["turns"]=="2":
            metrics.extend(P1)
        if stage=="arrival":
            metrics.extend(k for k in starts[0][arms[0]] if k.startswith("p95_"))
        for a,b in dict.fromkeys(pairs(stage,arms)):
            for k in metrics:
                data = effect(starts,a,b,k,k in DIFF)
                if data is None:
                    continue
                values,rows = data
                tag = dict(stage=stage,case=case,arm=a,control=b)
                estimates.append(dict(tag,**values))
                points.extend(dict(tag,metric=k,**r) for r in rows)
                guard = bound(stage,case,a,b,k)
                if guard:
                    op,cut = guard
                    def meets(x):
                        if values["quantity"]!="ratio":
                            return values["quantity"]=="both_zero"
                        return x<=cut if op=="<=" else x>=cut
                    targets.append(dict(estimates[-1],op=op,cut=cut,point=meets(values["estimate"]),
                                        interval=meets(values["hi" if op=="<=" else "lo"])))
        if stage=="cross":
            for k in metrics:
                if not all(g["V"].get(k) for g in starts):
                    continue
                vec = [(float(g["V"][k])-float(g["V_plain"][k]))-
                       (float(g["Z"][k])-float(g["Z_plain"][k])) for g in starts]
                point,lo,hi = ci(vec)
                estimates.append(dict(stage=stage,case=case,arm="V guard",control="Z guard",metric=k,
                            quantity="interaction delta",n=len(vec),estimate=point,lo=lo,hi=hi))
    table(OUT/stage/"effects.csv",estimates)
    table(OUT/stage/"pairs.csv",points)
    if targets:
        table(OUT/stage/"targets.csv",targets)
    print(stage,len(estimates),len(points),len(targets))


if __name__=="__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("stages",nargs="+")
    for stage in cli.parse_args().stages:
        make(stage)
