"""Descriptive, within-launch decomposition. Never filter the registered gates."""
from __future__ import annotations

from collections import defaultdict
from math import isclose
from statistics import median

from .round3_audit import require
from .runner import percentile


def occupancy(calls, duration):
    """Union of in-flight client intervals, separate from board busy samples."""
    events=defaultdict(lambda:[0,0,0])
    for r in calls:
        ready,begin,end=r["ready_s"],r["start_s"],r["end_s"]
        require(0<=begin<=end<=duration and ready<=begin+1e-6,"invalid client timing")
        kind=1 if r["turn"]==1 else 2
        events[max(0,min(ready,begin))][kind]+=1
        events[begin][kind]-=1
        events[begin][0]+=1
        events[end][0]-=1
    prev=empty=pending=first=area=0.
    running=fresh=returning=0
    for t,(d,a,b) in sorted(events.items()):
        dt=t-prev
        area+=dt*running
        if not running:
            empty+=dt
            if fresh or returning:
                pending+=dt
            if fresh:
                first+=dt
        prev=t
        running+=d
        fresh+=a
        returning+=b
        require(min(running,fresh,returning)>=0,"negative client queue")
    require(duration==prev>0 and running==fresh==returning==0,"incomplete client timeline")
    return dict(no_inflight_ms=empty*1000, waiting_no_inflight_ms=pending*1000,
                first_no_inflight_ms=first*1000, mean_inflight=area/duration)


def components(rows):
    """Resolve fixed-work speed ratios into step count and mean time per step."""
    by=defaultdict(dict)
    for row in rows:
        if row["fixed"]:
            by[row["job"],row["scenario"],row["repeat"]][row["strategy"]]=row
    for (job,case,rep),arms in sorted(by.items()):
        a=arms["tide"]
        for ref,b in sorted(arms.items()):
            if ref=="tide":
                continue
            require(a["output_tokens"]==b["output_tokens"] and a["plan_hash"]==b["plan_hash"],
                    "cannot decompose unequal work")
            speed=a["output_tokens_s"]/b["output_tokens_s"]
            count=b["steps"]/a["steps"]
            time_a=1000*a["makespan_s"]/a["steps"]
            time_b=1000*b["makespan_s"]/b["steps"]
            cost=time_b/time_a
            require(isclose(speed,count*cost,rel_tol=1e-10),"incomplete speed decomposition")
            same_run=a["launch"]==b["launch"] and a["attempt"]==b["attempt"]
            same_order=a["order6"]==b["order6"]
            same_work=all(a[k]==b[k] for k in ("steps","scheduled_tokens","prefill","kv_active_blocks_peak",
                                                "scheduler_preemptions","rescheduled_tokens"))
            same_tasks=a["step6"]==b["step6"]
            adjusted=None
            if a["ref_speed"] and b["ref_speed"]:
                adjusted=speed*b["ref_speed"]/a["ref_speed"]
            yield dict(job=job,scenario=case,model=a["model"],reference=ref,repeat=rep,
                       launch=a["launch"],control_launch=b["launch"],same_run=same_run,
                       tide_first=a["position"]<b["position"] if same_run else None,
                       flagged=bool(a["flag"] or b["flag"]),same_order=same_order,
                       sensors_complete=all(not r["warnings"] and not r["gaps_over_400ms"]
                                            and not r["gpu_missing"] and not r["util_missing"]
                                            and not r["live_missing"] for r in (a,b)),
                       same_work=same_work,same_tasks=same_tasks,
                       speed_ratio=speed,adjusted_ratio=adjusted,step_factor=count,cost_factor=cost,
                       tide_steps=a["steps"],control_steps=b["steps"],
                       tide_wall_ms_per_step=time_a,control_wall_ms_per_step=time_b,
                       extra_client_ms=a["client_ms"]-b["client_ms"],
                       extra_decision_ms=a["decisions_ms"]-b["decisions_ms"],
                       **{prefix+k:r[k] for prefix,r in (("tide_",a),("control_",b))
                          for k in ("power_w","sm_mhz","gpu_peak","temperature_c","memory_stall",
                                    "max_gap_ms","sample_timeout","observed_s","board_busy_s")})


def describe(pairs):
    """Order effects and residual dispersion at progressively stricter matches.

    These are observations, not measurement-error estimates or extra gates.
    Equal issue and task order still leaves HTTP timing and service overhead.
    """
    groups=defaultdict(list)
    for row in pairs:
        groups[row["job"],row["scenario"],row["reference"]].append(row)
    for (job,case,ref),g in sorted(groups.items()):
        item=dict(job=job,scenario=case,reference=ref,n=len(g))
        for metric in ("step_factor","cost_factor","speed_ratio"):
            item[metric]=median(x[metric] for x in g)
        for name,test in (
           ("first",lambda r:r["tide_first"] is True),
           ("last",lambda r:r["tide_first"] is False),
           ("clean_sensors",lambda r:r["sensors_complete"] and not r["flagged"]),
           ("shape",lambda r:r["same_work"] and r["same_order"]),
           ("trace",lambda r:r["same_work"] and r["same_order"] and r["same_tasks"]),
           ("clean_trace",lambda r:r["same_work"] and r["same_order"] and r["same_tasks"]
                                          and not r["flagged"])):
            block=[x for x in g if x["same_run"] and test(x)]
            item[name+"_n"]=len(block)
            item[name+"_speed"]=median(x["speed_ratio"] for x in block) if block else None
            for metric in ("speed_ratio","adjusted_ratio"):
                noise=[abs(r[metric]-1) for r in block if r[metric] is not None]
                item[name+"_"+metric+"_abs_p95"]=percentile(noise,.95)
        yield item


def host_windows(path,rows):
    """Join only samples inside each UTC observation bracket. No extrapolation."""
    import csv
    from datetime import datetime
    from bisect import bisect_left,bisect_right
    from statistics import fmean
    from .host6 import FIELDS

    def parse(text):
        return datetime.fromisoformat(text).timestamp()
    data=[]
    parts=[p for p in path.parent.glob("host[0-9]*.csv") if p.stem[4:].isdigit()]
    for part in [path,*sorted(parts,key=lambda p:int(p.stem[4:]))]:
        with part.open(encoding="ascii",newline="") as f:
            reader=csv.DictReader(f)
            require(tuple(reader.fieldnames)==FIELDS,"host telemetry fields")
            for row in reader:
                row["source"]=part.name
                data.append(row)
    times=[parse(x["utc"]) for x in data]
    require(times and times==sorted(times),"host clock not monotonic")
    for r in rows:
        start,end=map(parse,(r["start_utc"],r["end_utc"]))
        lo,hi=bisect_left(times,start),bisect_right(times,end)
        samples=data[lo:hi]
        busy=coverage=0.
        gaps=[]
        for j in range(lo+1,hi):
            dt=times[j]-times[j-1]
            gaps.append(dt)
            if (0<dt<=1 and data[j-1]["source"]==data[j]["source"] and
                    data[j-1]["util_pct"] and data[j]["util_pct"]):
                busy+=dt*(float(data[j-1]["util_pct"])+float(data[j]["util_pct"]))/200
                coverage+=dt
        metrics={}
        for field in FIELDS[2:]:
            values=[float(x[field]) for x in samples if x[field]]
            metrics[field]=fmean(values) if values else None
            metrics[field+"_missing"]=len(samples)-len(values)
            if field=="memory_mib":
                metrics["peak_mib"]=max(values,default=None)
        yield dict(phase=r["phase"],job=r["job"],launch=r["launch"],window=r["window"],
                   attempt=r.get("attempt",0),excluded=int("exclusion" in r),
                   role=r["role"],scenario=r["scenario"],strategy=r["strategy"],
                   flag=r["flag"],wsl_timeout=r["sample_timeout"],wsl_gap_ms=r["max_gap_ms"],
                   wsl_fraction=r["observed_s"]/r["board_intervals_s"],
                   start_utc=r["start_utc"],end_utc=r["end_utc"],n=len(samples),
                   sources=sorted({v["source"] for v in samples}),
                   host_fraction=coverage/(end-start) if samples and end>start else None,
                   busy_s=busy if coverage else None,
                   max_gap_ms=max(gaps)*1000 if gaps else None,
                   max_receive_lag_ms=max((1000*(parse(v["received_utc"])-parse(v["utc"]))
                                           for v in samples),default=None),**metrics)
