"""Deterministic cross-checks, launch summaries and gate receipts."""
from collections import defaultdict
from statistics import median
from .study7 import read, write, study6, load, digest, require, references
from .offline8 import ROOT8
from . import metrics8 as m, audit7
from .archive5 import table

OUT = ROOT8/"analysis"
GATES = ROOT8/"gates"
CRITICAL = ("temperature_c","gpu_memory_used_mib","sm_mhz","power_w","gpu_util_pct")


def device(folder,windows):
    info = audit7.device(folder,windows)
    tags = info["flags"].split("|") if info["flags"] else []
    if any(w["monitor_missing"] or w["gpu_missing"] for w in windows):
        tags.append("monitor")
    if any(w["live_missing"] for w in windows):
        tags.append("live")
    if not info["checks"] or info["unknown"]:
        tags.append("unknown")
    evidence = read(folder.parent/("overlap-"+folder.name[-3:]+".json"))
    samples = [s for s in evidence if windows[0]["left"]<=audit7.stamp(s[0])<=windows[-1]["right"]]
    if any(r[1]!=1 for r in samples):
        tags.append("visibility")
    info["board_flags"] = "|".join(tags)
    # Process MiB and the board are distinct. Never fill a WDDM hole from total VRAM.
    if info["missing_proc"]:
        tags.append("proc_mib")
    info["flags"] = "|".join(tags)
    for w in windows:
        w.update(clean=not tags,flags=info["flags"])
    return info


def check(p,plans,job,folder,tok=None):
    rec = study6.record(folder)
    require(rec is not None,"incomplete launch")
    meta = read(folder/"manifest.json")
    expected = references("qwen",[x for g in job["groups"] for x in g])
    require(meta["protocol"]==digest(p) and meta["order"]==expected and meta["job"]==job["id"]
            and meta["pool"]==job["pool"] and meta["warmups"]==4 and meta["packages"]==p["packages"]
            and meta["flags"][-1]=="rollout_bench.protect6.GuardedScheduler","protocol or service drift")
    windows,calls,steps,details,obs = [],[],[],[],[]
    stage = job["series"]
    for pos,(rep,c,arm,label,role) in enumerate(expected):
        r = load(folder/"raw"/(label+".json.gz"))
        require([r[k] for k in ("repeat","case","strategy","window","role")]==expected[pos] and
                r["job"]==job["id"] and r["plan_hash"]==p["plans"]["qwen"][c]==digest(plans[c]),
                "workload mismatch")
        if tok:
            for a in r["tokens"]:
                if "text" in a:
                    require(tok.decode(a["output_ids"],skip_special_tokens=True)==a["text"],"decoder mismatch")
        w,cc,ss,rs = m.validate(meta,plans[c],p["cases"][c],r)
        left,right = [audit7.stamp(r[k]) for k in ("start_utc","end_utc")]
        points = [s["elapsed_s"] for s in r["samples"]]
        w.update(stage=stage,case=c,role=role,pos=pos,stamp=(left+right)/2,left=left,right=right,
                 process_mib=r["process_mib"],salt=digest(r["cache_salt"]),
                 pgmajfault=r["pressure"]["pgmajfault"],psi_us=r["pressure"]["memory_full_us"],
                 monitor_missing=len(points)<2 or any(s.get(k) is None for s in r["samples"] for k in CRITICAL),
                 max_gap_ms=1000*max((b-a for a,b in zip(points,points[1:])),default=0))
        windows.append(w)
        if role!="test":
            continue
        if stage in ("dev","confirm","bound"):
            summary,detail = m.observe_window(r,w,cc,ss,rs)
            obs.append(summary)
            details.append(detail)
        calls.extend(cc)
        steps.extend(ss)
    info = device(folder,windows)
    tests = [x for x in windows if x["role"]=="test"]
    info.update(safe=all(x["safe"] for x in windows),calls=sum(x["requests"] for x in tests),
                output=sum(x["output_tokens"] for x in tests),pool=meta["pool"])
    require(len({w["salt"] for w in windows})==len(windows),"salt reuse")
    comparison = []
    for c in sorted({x["case"] for x in obs}):
        data = [x for x in obs if x["case"]==c]
        paired = m.contrast(data)
        paired.update(flags=info["flags"])
        comparison.append(paired)
    return dict(launches=[info],windows=windows,calls=calls,steps=steps,branch=obs,
                details=details,comparison=comparison)


def validate_after(p,plans,job,folder,tok):
    parts = check(p,plans,job,folder,tok)
    info = parts["launches"][0]
    # Feedback correctness and answers stay outside these pre-blind receipts.
    write(folder/"checked.json",dict(summary=info,decoded=p["models"]["qwen"]["files"]["tokenizer.json"],
           verified=[dict(window=w["window"],tokens=w["output_tokens"],steps=w["steps"],
                          calls=w["requests"],replay=w["rescheduled_tokens"],
                          preemptions=w["scheduler_preemptions"],safe=w["safe"]) for w in parts["windows"]]))
    return info


def summarize(p,plans,stage,save=True):
    rows = defaultdict(list)
    jobs = [j for j in p["jobs"].values() if j["series"]==stage]
    require(jobs,"stage unavailable")
    for job in jobs:
        root = ROOT8/job["id"]
        complete = [d for d in sorted(root.glob("attempt-*")) if (d/"finished.json").exists()]
        require(len(complete)==1,"one complete independent launch required")
        folder, = complete
        parts = check(p,plans,job,folder)
        require(read(folder/"checked.json")["summary"]==parts["launches"][0],"checked receipt")
        if save:
            audit7.emit(OUT/stage/(job["id"]+"-steps.csv.gz"),parts["steps"])
        for k,v in parts.items():
            if k!="steps":
                rows[k].extend(v)
    require(len({w["salt"] for w in rows["windows"]})==len(rows["windows"]),"reused salt")
    result = m.stage_result(stage,rows["launches"],rows["windows"],rows["comparison"])
    if stage=="confirm":
        held = [plans[j["groups"][0][0][1]] for j in jobs]
        require(len({x["source_line"] for g in held for x in g})==48 and
                len({j["groups"][0][0][0] for j in jobs})==12,"independent inputs")
        result["independence_supported"] = all(x["checks"] and not (x["unknown"] or x["external"])
                                                for x in rows["launches"])
        result["passed"] &= result["independence_supported"]
    if save:
        for name,items in rows.items():
            if items:
                if name=="details":
                    write(OUT/stage/"snapshots.json",items)
                else:
                    table(OUT/stage/(name+".csv"),items)
    return result
