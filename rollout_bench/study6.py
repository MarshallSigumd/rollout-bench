"""Immutable sixth-round protocols, counterbalanced whole groups and restart receipts."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from .bench import json_file
from .engine6 import ORIGINAL, HOME, launch, bracket, utc
from .loads6 import catalog6, plan6
from .round3_audit import require
from .study3 import ROOT, digest, save, load
from .study5 import sha, sources


def inputs(phase):
    own=["engine6","loads6","study6","pilot6","study3","workloads","feedback",
         "round3_data","round4_data","guard","bench"]
    if phase!="pilot":
        own+=["tide"]
    return dict(sources(),**{name+".py":sha(ROOT/"rollout_bench"/(name+".py")) for name in own})


def factory(phase):
    if phase=="pilot":
        from .pilot6 import factory6
    else:
        from .tide import factory6
    return factory6


def schedule(design):
    runs={}
    for j in design["jobs"]:
        repeats=j["repeats"]
        starts=j["starts"]
        require(0<starts<=repeats and repeats%starts==0 and repeats>=2,"empty launch")
        for k in range(repeats):
            group=j["name"]
            name=f"{group}-{k*starts//repeats:02d}"
            target=runs.setdefault(name,dict(id=name,series=group,model=j["model"],groups=[],
                                       **{v:j[v] for v in ("pool","apc") if v in j}))
            slot=min(k,repeats-k-1)
            reverse=k>=repeats/2
            rep=k+j["first"]
            i=0
            seq=[]
            for b in j["blocks"]:
                arms=b["arms"]
                require(len(set(arms))==len(arms) and arms,"duplicate strategy")
                for case in b["cases"]:
                    shift=(slot+i)%len(arms)
                    order=arms[shift:]+arms[:shift]
                    if reverse:
                        order=order[::-1]
                    seq.append([[rep,case,arm,f"{rep:03d}-{case}-{arm}","test"] for arm in order])
                    i+=1
            if reverse:
                seq.reverse()
            target["groups"]+=seq
    require(len(runs)==sum(j["starts"] for j in design["jobs"]),"duplicate job")
    for job in runs.values():
        labels=[x[3] for g in job["groups"] for x in g]
        require(len(set(labels))==len(labels),"duplicate window")
    return runs


def freeze(cfg,dest):
    os.environ["USE_TORCH"]="0"
    from transformers import AutoTokenizer
    parent=json.loads((ORIGINAL/"protocol.json").read_bytes())
    require(parent["sources"]==sources(),"changed fifth-round runtime")
    design=json.loads(cfg.read_bytes())
    jobs=schedule(design)
    cases=catalog6()
    manifest=dict(design=design,created_utc=utc(),seed=42,temperature=.8,top_p=.95,
                  parent=digest(parent),sources=inputs(design["phase"]),jobs=jobs,
                  models={},cases={},plans={},references={})
    dest.mkdir(parents=True,exist_ok=False)
    for model in sorted({j["model"] for j in jobs.values()}):
        info=parent["models"][model]
        manifest["models"][model]=info
        ref=bracket(model,[])[0][1]
        manifest["references"][model]=ref
        old=load(ORIGINAL/(model+".json.gz"))
        path=HOME/"models"/info["name"]
        require(all(sha(path/k)==h for k,h in info["files"].items()),"model changed")
        tok=AutoTokenizer.from_pretrained(path,local_files_only=True)
        data={}
        names=sorted({ref}|{x[1] for j in jobs.values() if j["model"]==model
                             for g in j["groups"] for x in g})
        for name in names:
            c=cases[name]
            p=plan6(c,tok,info["shape"][0])
            if name in old:
                require(digest(p)==parent["plans"][model][name],"legacy geometry changed "+name)
            if "questions6" in c:
                previous={tuple(row["prompt_ids"]) for items in old.values() for row in items}
                require(all(tuple(x["prompt_ids"]) not in previous for x in p),"copied prompt")
            manifest["cases"][name]=c
            data[name]=p
        save(dest/(model+".json.gz"),data)
        manifest["plans"][model]={k:digest(v) for k,v in data.items()}
    json_file(dest/"protocol.json",manifest)
    print("FROZEN",digest(manifest),len(jobs),"launches",
          sum(len(g) for j in jobs.values() for g in j["groups"]),"tests",flush=True)


def record(folder):
    path=folder/"finished.json"
    if not path.exists():
        return None
    f=json.loads(path.read_bytes())
    meta=json.loads((folder/"manifest.json").read_bytes())
    require([r["window"] for r in f["rows"]]==[x[3] for x in meta["order"]],"receipt mismatch")
    require(all(sha(folder/"raw"/(r["window"]+".json.gz"))==r["sha"] for r in f["rows"]),
            "changed capture")
    return f


def remaining(job,folder):
    """A fully durable group is never rerun. Incomplete groups restart from arm one."""
    groups=job["groups"]
    offset=0
    attempts=sorted(folder.glob("attempt-*"))
    for i,attempt in enumerate(attempts):
        require(attempt.name==f"attempt-{i:03d}","attempt gap")
        done=record(attempt)
        if done:
            require(i+1==len(attempts),"repetition after successful launch")
            return len(groups),i+1,True
        # A published completion is a commit point. Without a closing reference
        # mark all verified old groups as unbracketed in the final analysis.
        if not (attempt/"manifest.json").exists():
            continue
        for group in groups[offset:]:
            if not all((attempt/"raw"/(x[3]+".json.gz")).is_file() for x in group):
                break
            valid=True
            for _,_,_,label,_ in group:
                try:
                    raw=load(attempt/"raw"/(label+".json.gz"))
                    valid &= bool(raw["requests"]) and not any(r["error"] for r in raw["requests"])
                except (OSError,EOFError,ValueError,KeyError):
                    valid=False
            if not valid:
                break
            offset+=1
    return offset,len(attempts),False


def execute(root,selected):
    p=json.loads((root/"frozen/protocol.json").read_bytes())
    phase=p["design"]["phase"]
    require(p["sources"]==inputs(phase) and p["jobs"]==schedule(p["design"]),"protocol drift")
    names=selected or p["design"].get("sequence",list(p["jobs"]))
    if not selected:
        require(len(names)==len(set(names)) and set(names)==p["jobs"].keys(),"invalid sequence")
    for key in names:
        job=p["jobs"][key]
        folder=root/key
        offset,i,done=remaining(job,folder)
        if done:
            print("VERIFIED",key,flush=True)
            continue
        order=bracket(job["model"],[x for g in job["groups"][offset:] for x in g])
        plans=load(root/"frozen"/(job["model"]+".json.gz"))
        launch(p,plans,job,folder/f"attempt-{i:03d}",order,factory(phase))
    print("FINISHED",len(names),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    cli=p.add_subparsers(dest="action",required=True)
    f=cli.add_parser("freeze")
    f.add_argument("cfg",type=Path)
    f.add_argument("root",type=Path)
    r=cli.add_parser("run")
    r.add_argument("root",type=Path)
    r.add_argument("jobs",nargs="*")
    a=p.parse_args()
    if a.action=="freeze":
        freeze(a.cfg,a.root/"frozen")
    else:
        execute(a.root,a.jobs)
