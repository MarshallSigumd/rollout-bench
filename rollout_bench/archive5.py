"""Append-only archive for fifth-round captures. Re-check every file before reuse."""
from __future__ import annotations

import argparse
import csv
import io
import json
import re
import shutil
from collections import defaultdict
from decimal import Decimal
from pathlib import Path

from .analysis5 import summary,paired,gates
from .audit5 import audit5
from .decision_check import check_decisions
from .feedback import judge
from .round3_audit import validate_engine,require
from .round3_stats import read_records
from .round4_probe import analyze_blocks
from .round4_sensitivity import checked_calls
from .runner import summarize
from .scheduler_stats import read_stats
from .study3 import ROOT,load,digest,scenario
from .study4 import windows4
from .study5 import sha,sources
from .tables5 import stages,tables

PUBLIC=ROOT/"experiments"/"round5"
CALIBRATIONS=("a-stock","a-end","a-block","b-end","b-block","b-stock")


def add(path, data, check=False):
    if check or path.exists():
        require(path.read_bytes()==data,"mismatched artifact "+str(path))
    else:
        path.parent.mkdir(exist_ok=True,parents=True)
        with path.open("xb") as f:
            f.write(data)


def table(path,rows,check=False):
    f=io.StringIO(newline="")
    fields=list(dict.fromkeys(k for r in rows for k in r))
    require(len(rows)>0,"no values for "+str(path))
    writer=csv.DictWriter(f,fields,lineterminator="\n")
    writer.writeheader()
    for r in rows:
        writer.writerow({k:(json.dumps(v,ensure_ascii=False) if isinstance(v,(list,dict)) else v)
                         for k,v in r.items()})
    add(path,f.getvalue().encode("utf-8-sig"),check)


def archive(directory, dest):
    """Only allow defined, fully drained, de-identified benchmark outputs."""
    for p in directory.rglob("*"):
        if not p.is_file():
            continue
        if ((p.parent.name=="raw" and p.name.endswith(".json.gz"))
            or p.name in ("manifest.json","plans.json.gz")
            or p.parent.name=="frozen" and (p.name=="protocol.json" or p.name.endswith(".json.gz"))):
            add(dest/p.relative_to(directory),p.read_bytes())


def calibration(path):
    rows=[]
    seen={}
    for key in CALIBRATIONS:
        folder=path/key
        meta=json.loads((folder/"manifest.json").read_text())
        plans=load(folder/"plans.json.gz")
        require(meta["plans_hash"]==digest(plans) and meta["probe"]==key.split("-")[1]
                and meta["pool"]==148 and meta["apc"]=="on" and meta["model"]=="qwen",
                "invalid calibration")
        for case,rep,arm,label in windows4(meta):
            spec=scenario(case)
            plan=plans[spec.name]
            raw=load(folder/"raw"/(label+".json.gz"))
            calls=checked_calls(raw,plan,True)
            require(raw["plan_hash"]==digest(plan) and raw["strategy"]==arm=="baseline"
                    and raw["repeat"]==rep and len(calls)==16,"calibration plan")
            fingerprint=digest(plan)
            require(seen.setdefault(spec.name,fingerprint)==fingerprint,"calibration input changed")
            check_decisions(plan,case,rep,arm,148,"on",raw)
            _,stats=summarize(spec,raw["requests"],raw["duration"])
            if meta["probe"]=="block":
                steps,done=read_records(raw["steps"].encode())
                validate_engine(raw,stats,steps,done,meta)
                analyze_blocks(raw,steps,done)
            elif meta["probe"]=="end":
                obs=read_stats(raw["scheduler"].encode(),0,16)
                require(not obs["scheduler_warnings"] and not raw["steps"]
                        and obs["scheduler_preemptions"]==raw["server"]["preemptions"],
                        "invalid release probe")
            else:
                require(not raw["steps"] and not raw["scheduler"],"unintended calibration probe")
            require(stats["successful_requests"]==16 and stats["output_tokens"]==
                    raw["server"]["generation_tokens"]==2048,"calibration budget")
            rows.append(dict(job=key,probe=meta["probe"],scenario=spec.name,repeat=rep,
                             salt=raw["cache_salt"],output_tokens=2048,
                             output_tokens_s=stats["output_tokens_s"],makespan_s=raw["duration"],
                             preemptions=raw["server"]["preemptions"],
                             client_ms=raw["client_cpu_ns"]/1e6,
                             warnings=raw["server"]["warnings"]))
    return rows


def loose_number(text):
    values=re.findall(r"(?<![A-Za-z\d])[-+]?\d+(?:,\d{3})*(?:\.\d+)?",text)
    return values[-1].replace(",","") if values else ""


def additional(root,rows):
    """Window-level rollups do not replace individual calls or actual generated IDs."""
    calls,answers,reasons=[],[],[]
    plans=load(root/"frozen/qwen.json.gz")
    for r in rows:
        raw=load(root/r["job"]/"raw"/(r["window"]+".json.gz"))
        meta={k:r[k] for k in ("job","window","scenario","strategy","repeat","fixed")}
        for call in raw["requests"]:
            calls.append(dict(meta,**{k:v for k,v in call.items() if k!="first_text"}))
        if r["job"]=="qwen-feedback":
            tasks={p["id"]:p for p in plans[r["scenario"]]}
            output={(t["trajectory"],t["turn"]):t["text"] for t in raw["tokens"]}
            for tr,p in tasks.items():
                row=dict(meta,trajectory=tr,group=p["group_id"],reference=p["reference"],
                         source=p["source"],line=p["source_line"])
                for phase,turn in [("first",1),("last",2)]:
                    text=output[tr,turn]
                    v=judge(text,p["reference"])
                    number=loose_number(text)
                    row[phase+"_strict"]=v
                    row[phase+"_last_number"]=number
                    row[phase+"_loose_correct"]=int(bool(number) and
                                        Decimal(number)==Decimal(p["reference"].replace(",","")))
                    row[phase+"_copied17"]=int(judge(text,"17")=="correct")
                row["gain"]=int(row["last_strict"]=="correct")-int(row["first_strict"]=="correct")
                answers.append(row)
        for d in raw["trace"]["decisions"]:
            detail=d.get("detail",{})
            sample=d.get("sample")
            i=d["index"]
            reasons.append(dict(meta,at_s=d["at"],n_live=len(d["active"]),waiting=len(d["ready"]),
                     sleeper_count=len(d["sleeping"]),chosen=(d["ready"][i] if i is not None else None),
                     reason=detail.get("reason"),age_ms=sample["age_ms"] if sample else None,
                     used=sample["used"] if sample else None,step=sample["step"] if sample else None,
                     predicted=detail.get("estimate"),full=detail.get("full"),
                     release_steps=detail.get("release_steps"),history=detail.get("history_blocks"),
                     age_fallback=detail.get("fresh") is False,
                     decision_us=d["cost_ns"]/1000,read_us=d["read_ns"]/1000))
    return calls,answers,reasons


def validate_frozen(root,config):
    data=json.loads((root/"frozen"/"protocol.json").read_text())
    require(data["config"]==json.loads((ROOT/"configs"/config).read_text()),"config drift")
    if config!="round5_pilot.json":
        require(data["sources"]==sources(),"unrecorded source change")
    else:
        import hashlib
        code=load(root/"frozen"/"source-pilot.json.gz")
        require(data["sources"]=={k:hashlib.sha256(v.encode()).hexdigest() for k,v in code.items()},
                "pilot snapshot")
    for name,model in data["models"].items():
        plans=load(root/"frozen"/(name+".json.gz"))
        for case,p in plans.items():
            require(digest(p)==data["plans"][name][case],"modified inputs")
            for row in p:
                require(sum(row["budgets"])+len(row["prompt_ids"])+
                        sum(map(len,row["observations"]))<=model["shape"][0],"context overflow")
    return data


def calibration_series(base,live,decode=False,reverse=False):
    """Check the two capture formats against identical tokenized inputs."""
    validate_frozen(live,"round5_live.json")
    plans=load(live/"frozen/qwen.json.gz")
    comparison={}
    for k,plan in plans.items():
        require(all(p["arrival_ms"]==p["wait_ms"]==0 for p in plan),"timed calibration")
        comparison[k]=[{a:b for a,b in p.items() if a not in ("arrival_ms","wait_ms")}
                       for p in plan]
    stamps={}
    for name in (*CALIBRATIONS,"a-live","b-live"):
        path=(live if name.endswith("-live") else base)/name
        if path.parent==base:
            require(load(path/"plans.json.gz")==comparison,"calibration inputs differ")
        stamps[name]=json.loads((path/"manifest.json").read_bytes())["created_utc"]
    if reverse:
        require(sorted(stamps,key=stamps.get)==["a-stock","a-end","a-block","a-live",
            "b-live","b-block","b-end","b-stock"],"calibration order")
    cal=calibration(base)
    for r in audit5(live,decode=decode):
        p=next(x for x in cal if x["scenario"]==r["scenario"] and x["repeat"]==r["repeat"])
        require(r["output_tokens"]==p["output_tokens"],"live calibration work")
        cal.append(dict(r,probe="live",preemptions=r["scheduler_preemptions"]))
    require(len(cal)==32,"incomplete calibration")
    for r in cal:
        r["created_utc"]=stamps[r["job"]]
    return sorted(cal,key=lambda x:x["created_utc"])


def build(out,check=False,decode=False):
    root=out/"formal"
    dev=out/"development"
    live=out/"live"
    protocol=validate_frozen(root,"round5_campaign.json")
    validate_frozen(dev,"round5_pilot.json")
    rows=audit5(root,decode=decode)
    pilots=audit5(dev,decode=decode)
    cal=calibration_series(out/"calibration",live,decode)
    second=out/"paired_calibration"
    extra_cal=[]
    if second.exists():
        extra_cal=calibration_series(second/"base",second/"live",decode,True)
        table(second/"windows.csv",extra_cal,check)
    all_rows=rows+pilots+cal+extra_cal
    require(len({r["salt"] for r in all_rows})==len(all_rows),"cache salt reused")
    comparisons,aggregate=paired(rows)
    tests=gates(aggregate,protocol["config"]["targets"])
    calls,quality,decisions=additional(root,rows)
    artifacts=dict(windows=rows,development_windows=pilots,calibration_windows=cal,
                   summary=summary(rows),pairs=comparisons,effects=aggregate,targets=tests,
                   requests=calls,answers=quality,decisions=decisions,stages=stages(calls))
    for name,data in artifacts.items():
        table(out/(name+".csv"),data,check)
    add(out/"tables.md",tables(artifacts),check)
    if (out/"transfer").is_dir():
        from .unseen5 import verify_new
        verify_new(out/"transfer",root/"frozen")
        extra=audit5(out/"transfer",decode=decode)
        require(not {r["salt"] for r in extra}.intersection(
                r["salt"] for r in all_rows),"transfer salt reused")
        comparisons,aggregate=paired(extra)
        for name,data in (("windows",extra),("summary",summary(extra)),("pairs",comparisons),
                          ("effects",aggregate),("requests",additional(out/"transfer",extra)[0])):
            table(out/"transfer"/(name+".csv"),data,check)
    print("Main windows, calls, decisions, targets",len(rows),len(calls),len(decisions),
          sum(t["passed"] for t in tests),"/",len(tests))
    return artifacts


def checksum(out,check=False):
    name=out/"checksums.sha256"
    files=sorted(p for p in out.rglob("*") if p.is_file() and p!=name)
    text="".join(sha(p)+"  "+p.relative_to(out).as_posix()+"\n" for p in files)
    add(name,text.encode(),check)
    print("Verified files",len(files))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--publish",type=Path,nargs=4,metavar=("formal","development","calibration","live"))
    p.add_argument("--decode",action="store_true")
    p.add_argument("--check",action="store_true")
    p.add_argument("--out",type=Path,default=PUBLIC)
    args=p.parse_args()
    if args.publish:
        require(not args.check,"cannot publish while checking")
        for source,folder in zip(args.publish,("formal","development","calibration","live")):
            archive(source,args.out/folder)
    artifacts=build(args.out,args.check,args.decode)
    from .view5 import render
    add(args.out/"index.html",render(artifacts).encode("utf-8"),args.check)
    checksum(args.out,args.check)
