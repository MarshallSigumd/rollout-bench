"""Publish immutable sixth-round evidence or regenerate and compare every table."""
from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path
from statistics import median

from .archive5 import add, table
from .audit6 import PHASES, phase_rows
from .evidence6 import Evidence
from .device6 import components, describe, host_windows
from .replay6 import publish as replay, serialize
from .round3_audit import require
from .study3 import ROOT
from .study5 import sha
from .tables6 import build as compare, markdown, uncertainty

PUBLIC=ROOT/"experiments"/"round6"


def collect(source,dest):
    for name in ("round6-host.csv","host.csv"):
        if (source/name).is_file():
            add(dest/"host.csv",(source/name).read_bytes())
            prefix=name[:-4]
            for part in source.glob(prefix+"[0-9]*.csv"):
                suffix=part.stem[len(prefix):]
                if suffix.isdigit():
                    add(dest/("host"+suffix+".csv"),part.read_bytes())
            break
    for phase in PHASES:
        root=source/phase
        if not root.is_dir():
            root=source/("round6-"+phase)
        require(root.is_dir(),"missing "+str(root))
        for path in sorted(root.rglob("*")):
            if path.is_file() and (path.name in {"manifest.json","finished.json","protocol.json","interrupted.json",
                  "verdict.json"} or (path.parent.name in {"raw","frozen"}
                                     and path.name.endswith(".json.gz"))):
                add(dest/phase/path.relative_to(root),path.read_bytes())


def protection(rows):
    by=defaultdict(dict)
    for row in rows:
        k=(row["scenario"],row["repeat"])
        require(row["strategy"] not in by[k],"duplicate arm in guard trial")
        by[k][row["strategy"]]=row
    measures=["first_p95","first_queue_p95","second_p95","history_miss","history_refill_tokens",
              "block_replaced_miss_tokens","block_resident_miss_tokens","steps","prefill",
              "scheduler_preemptions","rescheduled_tokens","length","stop_at_cap","output_tokens"]
    groups=defaultdict(list)
    for (case,repeat),arms in by.items():
        controls={"affinity","cohort","tide","nearest6","queue6"}
        require(set(arms)==controls|{"keep_"+arm for arm in controls},
                "incomplete guard arms")
        for name,row in arms.items():
            enabled=name.startswith("keep_")
            control=name.removeprefix("keep_")
            # Both halves of the plot use the same plain Affinity denominator,
            # never a ratio of two unrelated marginal medians.
            refs={control,"affinity","cohort"} if enabled else {"affinity"}
            for ref in sorted(refs):
                other=arms[ref]
                require(row["plan_hash"]==other["plan_hash"] and row["guarded"]==enabled
                        and not other["guarded"] and not other["moved"],"guard assignment")
                for metric in measures+(["output_tokens_s"] if row["fixed"] else []):
                    a,b=row[metric],other[metric]
                    groups[case,name,ref,metric].append((a,b,row["flag"] or other["flag"],
                                                       row["moved"],repeat))
    for (case,arm,ref,m),items in groups.items():
        require(len(items)==4,"unpaired guard control")
        usable=all(b for a,b,*_ in items)
        ratios=[a/b for a,b,*_ in items] if usable else []
        clean=[a/b if b else None for a,b,f,*_ in items if not f]
        yield dict(scenario=case,strategy=arm,reference=ref,metric=m,n=len(items),
                   guarded=arm.startswith("keep_"),within_policy=arm=="keep_"+ref,
                   moved=sum(x[3] for x in items),
                   guard_median=median(x[0] for x in items),control_median=median(x[1] for x in items),
                   guard_sum=sum(x[0] for x in items),control_sum=sum(x[1] for x in items),
                   paired_median=median(ratios) if usable else None,
                   clean_n=sum(not x[2] for x in items),
                   clean_median=median(clean) if clean and None not in clean else None,**uncertainty(ratios))


def work(rows):
    by=defaultdict(list)
    for r in rows:
        by[r["phase"],r["role"],r["model"],r["fixed"]].append(r)
    for (phase,role,m,fixed),g in by.items():
        yield dict(phase=phase,role=role,model=m,fixed=fixed,windows=len(g),
                **{name:sum(r[name] for r in g) for name in
                   ("requests","planned_requests","successful_requests","completed_trajectories",
                    "planned_trajectories","budget_tokens","input_tokens","output_tokens","length",
                    "stop_at_cap","scheduler_preemptions","rescheduled_tokens","steps","decisions")},
                failed=sum(r["failed_requests"] for r in g),
                flagged=sum(r["flag"] for r in g),missing_live=sum(r["live_missing"] for r in g))


def restart_pairs(excluded,rows):
    """Same policy and plan across starts. Only a diagnostic, never a formal pair."""
    good={(r["phase"],r["launch"],r["window"]):r for r in rows}
    for old in excluded:
        new=good.get((old["phase"],old["launch"],old["window"]))
        if new is None:
            continue
        require(old["attempt"]<new["attempt"] and
                all(old[k]==new[k] for k in ("plan_hash","strategy","repeat","requests",
                                            "budget_tokens","model","fixed","apc","pool")),
                "changed conditions after restart")
        yield dict(phase=old["phase"],launch=old["launch"],window=old["window"],
                   strategy=old["strategy"],role=old["role"],same_order=old["order6"]==new["order6"],
                   before_attempt=old["attempt"],after_attempt=new["attempt"],
                   speed_ratio=new["output_tokens_s"]/old["output_tokens_s"] if old["fixed"] else None,
                   **{prefix+k:r[k] for prefix,r in (("before_",old),("after_",new))
                      for k in ("start_utc","output_tokens","output_tokens_s","steps","prefill",
                                "scheduler_preemptions","rescheduled_tokens","power_w","sm_mhz",
                                "temperature_c","gpu_peak","memory_stall","max_gap_ms","sample_timeout")})


def artifact_set(out,check=False,decode=False):
    evidence=Evidence()
    rows,runs,failed,salts,excluded=[],[],[],set(),[]
    for phase in PHASES:
        data,launches,attempts=phase_rows(out/phase,phase,salts,evidence,decode,excluded_rows=excluded)
        rows+=data
        runs+=launches
        failed+=attempts
    require(max(r["end"] for r in runs if r["phase"].startswith("cal-"))<
            min(r["start"] for r in runs if r["phase"]=="formal"),"calibration after main")
    tests=[r for r in rows if r["role"]=="test"]
    main=[r for r in tests if r["phase"]=="formal"]
    guard=[r for r in tests if r["phase"]=="protection"]
    require(len(guard)==80 and len(tests)-len(main)-len(guard)==44,"secondary coverage")
    decomposition=list(components(main))
    artifacts={"windows.csv":rows,"launches.csv":runs,"work.csv":list(work(rows)),
               "components.csv":decomposition,"structure.csv":list(describe(decomposition)),
               "guard.csv":list(protection(guard)),**compare(main),**evidence.tables()}
    if failed:
        artifacts["interruptions.csv"]=failed
    if excluded:
        artifacts["excluded.csv"]=excluded
        diagnostic=list(restart_pairs(excluded,rows))
        if diagnostic:
            artifacts["restart.csv"]=diagnostic
    if (out/"host.csv").is_file():
        artifacts["host_windows.csv"]=list(host_windows(out/"host.csv",rows+excluded))
    for name,data in artifacts.items():
        table(out/name,data,check)
    for name,data in replay().items():
        add(out/"replay"/(name+".csv"),serialize(data),check)
    from .view6 import render
    from .plots6 import throughput, history, timeline
    add(out/"tables.md",markdown(artifacts),check)
    add(out/"throughput.svg",throughput(artifacts),check)
    add(out/"history.svg",history(artifacts),check)
    add(out/"timeline.svg",timeline(artifacts),check)
    add(out/"index.html",render(artifacts).encode(),check)
    print("Replayed",len(rows),"windows;",len(main),"formal tests;",
          sum(r["requests"] for r in main),"formal calls;",len(salts),"unique salts")
    return artifacts


def checksum(out,check):
    path=out/"checksums.sha256"
    names=sorted(p.relative_to(out).as_posix() for p in out.rglob("*") if p.is_file() and p!=path)
    data="".join(sha(out/name)+"  "+name+"\n" for name in names)
    add(path,data.encode(),check)
    print("Verified",len(names),"files")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,default=PUBLIC)
    parser.add_argument("--publish",type=Path,help="root containing all five phase directories")
    parser.add_argument("--check",action="store_true")
    parser.add_argument("--decode",action="store_true",help="verify model text with the local tokenizers")
    args=parser.parse_args()
    if args.publish:
        require(not args.check,"cannot publish during replay")
        collect(args.publish,args.out)
    if args.check:
        checksum(args.out,True)
    artifact_set(args.out,args.check,args.decode)
    if not args.check:
        checksum(args.out,False)


if __name__=="__main__":
    main()
