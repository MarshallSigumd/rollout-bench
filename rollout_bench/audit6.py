"""Offline verification of sixth-round launches and their device controls."""
from __future__ import annotations

from datetime import datetime
import json
from pathlib import Path

from . import protection6
from .audit5 import analyze5
from .device6 import occupancy
from .engine6 import ORIGINAL, bracket
from .loads6 import catalog6
from .round3_audit import require
from .study3 import ROOT, digest, load
from .study5 import sha
from .study6 import factory, inputs, record, schedule

CONFIG={"pilot":"pilot","formal":"campaign","protection":"protection"}
PHASES=("cal-qwen","cal-3b",*CONFIG)
GUARD_PHASES=("protection","supplement")


def read(path):
    return json.loads(path.read_bytes())


def frozen(root,phase):
    parent=read(ORIGINAL/"protocol.json")
    cal=phase.startswith("cal-")
    base=ORIGINAL if cal else root/"frozen"
    p=read((root if cal else base)/"protocol.json")
    require(digest(parent)==p["parent"],"wrong parent protocol")
    if cal:
        model="qwen" if phase=="cal-qwen" else "qwen3b"
        other="grouped" if model=="qwen" else "shared_c16"
        require(p["engine6"]==sha(ROOT/"rollout_bench/engine6.py")
                and p["cases"]==parent["cases"] and p["plans"]=={model:parent["plans"][model]}
                and p["schedule"]=={f"cal-{i}":[list(x) for x in bracket(model,
                    [(91,other,"affinity","middle-"+other,"cal")])] for i in range(3)},
                "calibration schedule")
    else:
        config="supplement" if phase=="supplement" else CONFIG[phase]
        cfg=read(ROOT/"configs"/("round6_"+config+".json"))
        order=schedule
        if phase=="supplement":
            from .roots6 import schedule as order
        require(cfg==p["design"] and cfg["phase"]==phase and
                p["jobs"]==order(cfg) and p["sources"]==inputs(phase)
                and (p["seed"],p["temperature"],p["top_p"])==(42,.8,.95),
                "protocol or code changed")
        if phase=="protection":
            require(p["guard_sources"]==protection6.inputs(),"changed free-list implementation")
        if phase=="supplement":
            from . import supplement6
            require(p["guard_sources"]==supplement6.inputs(),"changed supplementary implementation")
        catalog=catalog6()
        require(all(p["cases"][name]==catalog[name] for name in p["cases"]),"case mismatch")
    plans={}
    for m,info in p["models"].items():
        require(info==parent["models"][m],"model drift")
        data=load(base/(m+".json.gz"))
        hashes={k:digest(v) for k,v in data.items()}
        require(hashes==p["plans"][m] and all(h==parent["plans"][m].get(k,h)
                for k,h in hashes.items()),"plan mismatch")
        plans[m]=data
    return p,plans


def sensors(raw):
    samples=raw["samples"]
    elapsed=[s["elapsed_s"] for s in samples]
    require(len(samples)==raw["server"]["sample_count"] and elapsed==sorted(elapsed),
            "invalid telemetry clock")
    # Per-board busy time proxy on observed intervals. Never substitute WSL
    # process usage or count missing or very long intervals as idle time.
    busy=coverage=0.
    gaps=[]
    for a,b in zip(samples,samples[1:]):
        dt=b["elapsed_s"]-a["elapsed_s"]
        gaps.append(dt)
        if dt<=.4 and None not in (a["gpu_util_pct"],b["gpu_util_pct"]):
            coverage+=dt
            busy+=dt*(a["gpu_util_pct"]+b["gpu_util_pct"])/200
    return dict(process_mib=raw["process_mib"],util_pct=raw["server"]["gpu_util_pct_mean"],
                board_busy_s=busy if coverage else None,observed_s=coverage,
                board_intervals_s=elapsed[-1],max_gap_ms=max(gaps)*1000,
                gaps_over_400ms=sum(d>.4 for d in gaps),
                sample_timeout=int(any("timeout" in s.lower() for s in raw["server"]["warnings"])),
                util_missing=sum(s["gpu_util_pct"] is None for s in samples),
                decode_s=raw["server"]["decode_s_sum"],prefill_s=raw["server"]["prefill_s_sum"],
                start_utc=raw["start_utc"],end_utc=raw["end_utc"],
                midpoint=raw["trace"]["zero"]+raw["duration"]/2,
                **{"host_"+k:v for k,v in raw["pressure"].items()})


def decisions(raw,pool):
    chosen=[d for d in raw["trace"]["decisions"] if d["index"] is not None]
    order=[d["ready"][d["index"]] for d in chosen]
    extra=[d["detail"] for d in chosen if d["detail"].get("full",0)>pool]
    cold=sum(d.get("reason")=="cold" for d in extra)
    policy=raw["policy"]
    delegate=policy.get("delegate",{})
    return dict(route6=policy.get("route") or raw["strategy"],delegate6=delegate.get("route"),
                reason6=policy.get("reasons",{}),release6=len(extra)-cold,cold6=cold,
                order6=digest(order),extra6=len(extra))


def guard(raw):
    expected=raw["strategy"].startswith("keep_")
    calls={r["seed"]:r for r in raw["requests"]}
    end=[]
    free=148
    for e in map(json.loads,raw["steps"].splitlines()):
        if e["event"]=="step":
            free=e["free"]
            continue
        if e["event"]!="done":
            continue
        end.append(e)
        g=e["guard6"]
        free+=e.get("released",0)
        require(g["enabled"]==expected and g["turn"]==calls[e["seed"]]["turn"] and
                0<=g["eligible"]<=g["free"]==free<=148 and g["moved"]==g["eligible"]*expected
                and 0<=g["head_changed"]<=min(1,g["changed_positions"])
                and 0<=g["changed_positions"]<=free*expected,
                "guard intervention differs from protocol")
    require(end and free==148 and (raw["role"]!="test" or end[-1]["guard6"]["pending"]==0),
            "unfinished cache intervention")
    return dict(guarded=expected,moved=sum(e["guard6"]["moved"] for e in end),
                order_changed=sum(e["guard6"]["changed_positions"]>0 for e in end),
                head_changed=sum(e["guard6"]["head_changed"] for e in end),
                eligible=sum(e["guard6"]["eligible"] for e in end))


def identity(meta,p,job,phase,order):
    m=job["model"]
    info=p["models"][m]
    flags=meta["flags"]
    shape=[int(flags[flags.index(k)+1]) for k in
           ("--max-model-len","--max-num-seqs","--max-num-batched-tokens")]
    cls=("rollout_bench.protect6.GuardedScheduler" if phase in GUARD_PHASES else
         "rollout_bench.probe5.LiveScheduler")
    require(meta["job"]==job["id"] and meta["model"]==m and
            meta["protocol"]==digest(p) and meta["revision6"]==1 and
            meta["pool"]==job.get("pool",info["pool"]) and meta["apc"]==job.get("apc","on")
            and meta["service_model"]==info["name"] and meta["packages"]["vllm"]=="0.12.0"
            and shape==info["shape"] and shape[0]==meta["max_context"] and cls==flags[-1]
            and meta["warmups"]==4 and meta["interval_s"]==.2 and
            digest(meta["order"])==digest(order),"launch disagrees with frozen order or model")


def check_ids(arms,raw,case):
    # Natural second inputs depend on the sampled first output. Fixed inputs
    # must match per-call shape; the replay separately checks the actual
    # history was appended with the exact prescribed tool response.
    ids={(r["trajectory"],r["turn"]):(r["seed"],r["budget"],
         r["input_tokens"] if r["turn"]==1 or case["fixed"] else None,
         r["output_tokens"] if case["fixed"] else None,
         r["finish_reason"] if case["fixed"] else None) for r in raw["requests"]}
    k=raw["case"],raw["repeat"]
    require(arms.setdefault(k,ids)==ids,"unmatched sampling identities, lengths or budgets")


def capture(folder,phase,p,plans,job,order,keep,salts,matched,tok,evidence,attempt):
    m=job["model"]
    meta=read(folder/"manifest.json")
    identity(meta,p,job,phase,order)
    receipt=record(folder)
    path=folder/"raw"
    if receipt:
        require({f.name for f in path.iterdir()}=={x[3]+".json.gz" for x in order},
                "missing or extra capture")
    run=job["id"]
    series=job.get("series",phase)
    policy=protection6.factory if phase=="protection" else factory(phase)
    if phase=="supplement":
        from . import roots6
        policy=roots6.factory
    rows=[]
    previous=0
    for i,(repeat,name,arm,label,role) in enumerate(keep):
        file=path/(label+".json.gz")
        raw=load(file)
        require([raw[k] for k in ("repeat","case","strategy","window","role")]==
                [repeat,name,arm,label,role] and raw["job"]==run and
                raw["plan_hash"]==p["plans"][m][name],"wrong capture")
        require(raw["trace"]["zero"]>=previous and
                datetime.fromisoformat(raw["start_utc"])<=datetime.fromisoformat(raw["end_utc"]),
                "nonmonotonic window")
        previous=raw["trace"]["zero"]+raw["duration"]
        salt=raw["cache_salt"]
        require(salt not in salts and len(salt)==48,"window salt reused")
        salts.add(salt)
        case,plan=p["cases"][name],plans[m][name]
        try:
            row=analyze5(meta,case,plan,raw,policy)
            check_ids(matched,raw,case)
            if tok:
                for t in raw["tokens"]:
                    if "text" in t:
                        require(tok.decode(t["output_ids"],skip_special_tokens=True)==t["text"],
                                "decoded text changed")
        except Exception as exc:
            raise ValueError(f"{phase}/{run}/{attempt}/{label}: {exc}") from exc
        if receipt:
            r=receipt["rows"][i]
            require(r["tokens_s"]==row["output_tokens_s"] and r["stall"]==row["memory_stall"],
                    "receipt telemetry mismatch")
        row.update(phase=phase,job=series,launch=run,attempt=attempt,role=role,position=i,
                   max_bypassed=row["max_bypass"],raw_sha256=sha(file),
                   **sensors(raw),**decisions(raw,meta["pool"]),
                   **occupancy(raw["requests"],raw["duration"]))
        if phase in GUARD_PHASES:
            row.update(guard(raw))
        rows.append(row)
    first,last=rows[0],rows[-1]
    drift=last["output_tokens_s"]/first["output_tokens_s"]-1 if receipt else None
    require(not receipt or (drift==receipt["drift"] and first["role"]=="before"
            and last["role"]=="after"),"missing or incorrect references")
    stall=max(r["memory_stall"] for r in rows)
    flag=int(not receipt or abs(drift)>.10 or stall>.01)
    for row in rows:
        ref=None
        if receipt:
            frac=(row["midpoint"]-first["midpoint"])/(last["midpoint"]-first["midpoint"])
            ref=first["output_tokens_s"]*(1-frac)+last["output_tokens_s"]*frac
        row.update(flag=flag,ref_speed=ref,drift=drift)
        if evidence is not None and row["role"]=="test":
            evidence.add(row,load(path/(row["window"]+".json.gz")),p["cases"][row["scenario"]],
                         plans[m][row["scenario"]],meta)
    info=dict(phase=phase,job=series,launch=run,attempt=attempt,model=m,closed=int(bool(receipt)),
              start=first["start_utc"],end=last["end_utc"],windows=len(rows),flag=flag,
              before=first["output_tokens_s"],after=last["output_tokens_s"] if receipt else None,
              drift=drift,peak_stall=stall,board_mib=max(r["gpu_peak"] or 0 for r in rows),
              timeouts=sum(r["sample_timeout"] for r in rows),gaps=sum(r["gaps_over_400ms"] for r in rows),
              warnings=sum(bool(r["warnings"]) for r in rows),
              missing_process=sum(r["process_mib"] is None for r in rows),**meta["gpu"],**meta["host_kib"])
    return rows,info


def excluded_capture(folder,phase,p,plans,job,order,keep,salts,matched,tok,attempt):
    """Replay valid interrupted rows, without admitting them to any main table."""
    files={f.name[:-8] for f in (folder/"raw").glob("*.json.gz")}
    require(files=={x[3] for x in order[:len(files)]},"invalid interrupted prefix")
    inventory=folder/"interrupted.json"
    if inventory.exists():
        require(read(inventory)==dict(manifest_sha=sha(folder/"manifest.json"),
                windows={f.name:sha(f) for f in (folder/"raw").glob("*.json.gz")},
                missing=[r[3] for r in order if r[3] not in files]),"changed interrupted files")
    skipped=order[len(keep):len(files)]
    if not skipped:
        return []
    complete=[]
    for item in skipped:
        f=folder/"raw"/(item[3]+".json.gz")
        try:
            v=load(f)
        except (EOFError,OSError,ValueError):
            require(item==skipped[-1],"corrupt internal window")
            break
        if not v["requests"] or any(r["error"] for r in v["requests"]):
            require(item==skipped[-1],"failed internal window")
            break
        complete.append(item)
    if not complete:
        return []
    rows,_=capture(folder,phase,p,plans,job,order,complete,salts,matched,tok,None,attempt)
    for r in rows:
        r["position"]+=len(keep)
        r["exclusion"]="incomplete comparison without closing reference"
    return rows


def phase_rows(root,phase,salts,evidence=None,decode=False,selected=None,excluded_rows=None):
    p,plans=frozen(root,phase)
    cal=phase.startswith("cal-")
    rows,launches,interruptions=[],[],[]
    if cal:
        jobs={k:dict(id=k,model=next(iter(plans))) for k in p["schedule"]}
    else:
        jobs=p["jobs"]
    tokens={}
    if decode:
        from .local import HOME
        from tokenizers import Tokenizer
        tokens={k:Tokenizer.from_file(str(HOME/"models"/v["name"]/"tokenizer.json"))
                for k,v in p["models"].items()}
    names=list(jobs) if cal else p["design"].get("sequence",list(jobs))
    require(set(names)==jobs.keys() and len(names)==len(jobs),"invalid launch order")
    if selected is not None:
        require(set(selected)<=set(names),"unknown launch")
    for key in names:
        if selected is not None and key not in selected:
            continue
        job=jobs[key]
        directory=root/key
        attempts=[directory] if cal else sorted(directory.glob("attempt-*"))
        require(attempts and (attempts[-1]/"finished.json").exists(),"unfinished "+key)
        groups=[] if cal else job["groups"]
        offset=0
        matched={}
        for a,folder in enumerate(attempts):
            closed=(folder/"finished.json").exists()
            require((cal or folder.name==f"attempt-{a:03d}") and closed==(a==len(attempts)-1),
                    "attempt gap or post-closure rerun")
            order=(p["schedule"][key] if cal else
                   bracket(job["model"],[x for g in groups[offset:] for x in g]))
            keep=order
            if not closed:
                # Derive the completed prefix without examining any later attempt.
                old=offset
                for group in groups[offset:]:
                    try:
                        batch=[load(folder/"raw"/(r[3]+".json.gz")) for r in group]
                        if not all(raw["requests"] and not any(r["error"] for r in raw["requests"])
                                   for raw in batch):
                            break
                    except (OSError,EOFError,KeyError,ValueError):
                        break
                    offset+=1
                keep=order[:1+sum(map(len,groups[old:offset]))] if offset>old else []
                excluded=sorted(f.name for f in (folder/"raw").glob("*.json.gz")
                                if f.name not in {x[3]+".json.gz" for x in keep})
                discarded=excluded_capture(folder,phase,p,plans,job,order,keep,salts,
                                              matched,tokens.get(job["model"]),a)
                if excluded_rows is not None:
                    excluded_rows.extend(discarded)
                interruptions.append(dict(phase=phase,launch=key,attempt=a,prior_groups=old,
                                     retained=offset-old,excluded=excluded,restart=offset,
                                     replayed_excluded=len(discarded),
                                     excluded_calls=sum(v["requests"] for v in discarded),
                                     excluded_tokens=sum(v["output_tokens"] for v in discarded)))
                if not keep:
                    continue
            data,info=capture(folder,phase,p,plans,job,order,keep,salts,matched,
                              tokens.get(job["model"]),evidence,a)
            rows.extend(data)
            launches.append(info)
        print("AUDITED",phase,key,len(matched),"conditions",flush=True)
    if cal and not selected:
        drift=[r["drift"] for r in launches]
        passed=sum(abs(d)>.10 for d in drift)<2
        require(read(root/"verdict.json")==dict(ok=passed,drift=drift) and passed,
                "calibration stopped or changed")
    return rows,launches,interruptions


if __name__=="__main__":
    import argparse
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root",type=Path)
    cli.add_argument("phase",choices=(*PHASES,"supplement"))
    cli.add_argument("launches",nargs="*")
    cli.add_argument("--decode",action="store_true")
    args=cli.parse_args()
    from .evidence6 import Evidence
    evidence=Evidence()
    rows,runs,aborted=phase_rows(args.root,args.phase,set(),evidence,args.decode,args.launches or None)
    print(len(rows),"windows",len(runs),"starts",len(aborted),"interruptions",
          {k:len(v) for k,v in evidence.tables().items()})
