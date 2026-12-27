"""Repeat an incomplete comparison *in full*, retaining superseded windows separately."""
from __future__ import annotations

import argparse
from copy import deepcopy
from datetime import datetime
import json
from pathlib import Path
from .bench import json_file
from .round3_audit import require
from .study3 import digest, load
from .study5 import run,sha


def protocol_for_group(parent,job,case,repeat):
    batch=deepcopy(parent)
    block=[r for r in parent["schedule"][job] if r[0]==repeat and r[1]==case]
    arms=next(j["arms"] for j in parent["config"]["jobs"] if j["id"]==job)
    require(sorted(r[2] for r in block)==sorted(arms),"not a complete comparison")
    # Restart on the affected group boundary. Run subsequent untouched
    # groups in the original order under the same new engine instance.
    order=parent["schedule"][job]
    start=order.index(block[0])
    require(order[start:start+len(block)]==block,"non-contiguous comparison")
    batch["schedule"]={job:order[start:]}
    batch["retry"]=dict(parent=digest(parent),job=job,case=case,repeat=repeat)
    return batch


def prepare(root,where,job,case,repeat):
    parent=json.loads((root/"frozen/protocol.json").read_bytes())
    batch=protocol_for_group(parent,job,case,repeat)
    labels={r[3] for r in batch["schedule"][job]}
    old=root/job/"raw"
    kept={p.name[:-8] for p in old.glob("*.json.gz")} & labels
    ordered=[r[3] for r in parent["schedule"][job]]
    existing={p.name[:-8] for p in old.glob("*.json.gz")}
    require(existing==set(ordered[:len(existing)]),"first run is not an ordered prefix")
    first_group={r[3] for r in batch["schedule"][job] if r[0]==repeat and r[1]==case}
    require(len(existing)==len(ordered)-len(labels)+len(kept) and kept<first_group,
            "must resume from the first incomplete group")
    require(not where.exists(),"never overwrite an earlier attempt")
    (where/"frozen").mkdir(parents=True)
    json_file(where/"frozen/protocol.json",batch)
    model=next(j["model"] for j in parent["config"]["jobs"] if j["id"]==job)
    p=root/"frozen"/(model+".json.gz")
    (where/"frozen"/p.name).write_bytes(p.read_bytes())
    print("Retry parent",digest(parent),"complete group",sorted(labels),"missing",sorted(labels-kept),
          flush=True)


def assemble(orig,rerun,out,others=()):
    """Materialize a canonical job tree, leaving all input captures intact."""
    from .archive5 import add,archive
    protocol=json.loads((orig/"frozen/protocol.json").read_bytes())
    jobs={j["id"] for j in protocol["config"]["jobs"]}
    for path in (rerun,*others):
        key=assemble_replacement(orig,path,out,protocol)
        require(key in jobs,"duplicated or unknown retry job")
        jobs.remove(key)
    for key in sorted(jobs):
        expected={r[3]+".json.gz" for r in protocol["schedule"][key]}
        require({p.name for p in (orig/key/"raw").glob("*.json.gz")}==expected,
                "incomplete input job "+key)
        archive(orig/key,out/key)
    for p in (orig/"frozen").iterdir():
        require(p.name=="protocol.json" or p.name.endswith(".json.gz"),"unexpected input file")
        add(out/"frozen"/p.name,p.read_bytes())


def assemble_replacement(orig,rerun,out,protocol):
    from .archive5 import add
    import re
    sub=json.loads((rerun/"frozen/protocol.json").read_bytes())
    info=sub["retry"]
    key=info["job"]
    require(sub==protocol_for_group(protocol,key,info["case"],info["repeat"]),"wrong retry plan")
    group={r[3]+".json.gz" for r in sub["schedule"][key]}
    source=orig/key
    replacement=rerun/key
    require({p.name for p in (replacement/"raw").glob("*.json.gz")}==group,
            "incomplete replacement group")
    target=out/key
    add(target/"manifest.json",(source/"manifest.json").read_bytes())
    add(target/"retry/manifest.json",(replacement/"manifest.json").read_bytes())
    add(target/"retry/protocol.json",(rerun/"frozen/protocol.json").read_bytes())
    for p in (source/"raw").glob("*.json.gz"):
        add(target/("interrupted" if p.name in group else "raw")/p.name,p.read_bytes())
    for name in group:
        add(target/"raw"/name,(replacement/"raw"/name).read_bytes())
    old=(source/"apc-on.log").read_text(encoding="utf-8",errors="replace").splitlines()
    tail=re.sub(r"\x1b\[[0-9;]*m","","\n".join(old[-8:])+"\n")
    add(target/"interrupted/shutdown.txt",tail.encode("utf-8"))
    add(target/"interrupted/inventory.json",(json.dumps(
        {p.name:sha(p) for p in sorted((source/"raw").glob("*.json.gz"))},
        indent=2)+"\n").encode())
    return key


def audit_replacement(folder,meta,protocol,case_plans,job):
    from .audit5 import analyze5
    if not (folder/"retry").exists():
        return {},set()
    sub=json.loads((folder/"retry/protocol.json").read_bytes())
    alt=json.loads((folder/"retry/manifest.json").read_bytes())
    tag=sub["retry"]
    key=job["id"]
    require(sub==protocol_for_group(protocol,key,tag["case"],tag["repeat"]) and
            alt["protocol"]==digest(sub),"retry not linked to parent")
    require(datetime.fromisoformat(meta["created_utc"])<datetime.fromisoformat(alt["created_utc"]),
            "retry must start after the original run")
    for field in ("job","model","revision5","pool","apc","kv_budget_bytes","flags",
                  "packages","python","interval_s","warmups","service_model","max_context"):
        require(meta[field]==alt[field],"changed retry setting "+field)
    for field in ("gpu_name","driver","memory_mib"):
        require(meta["gpu"][field]==alt["gpu"][field],"changed retry device "+field)
    group={r[3] for r in sub["schedule"][key]}
    source=folder/"interrupted"
    first=json.loads((source/"inventory.json").read_bytes())
    retained={p.name[:-8] for p in source.glob("*.json.gz")}
    first_group={r[3] for r in sub["schedule"][key] if r[:2]==[tag["repeat"],tag["case"]]}
    require(retained<first_group,"retry must retain incomplete attempt")
    require(set(first)=={r[3]+".json.gz" for r in protocol["schedule"][key]
                       if r[3] not in group or r[3] in retained},"inconsistent initial inventory")
    for name,h in first.items():
        require(sha((source if name[:-8] in retained else folder/"raw")/name)==h,
                "changed original record")
    salts=set()
    prior=0
    gap=False
    for rep,c,arm,label in sub["schedule"][key]:
        if label in retained:
            raw=load(source/(label+".json.gz"))
            require(not gap and raw["trace"]["zero"]>=prior and
                    (raw["window"],raw["strategy"],raw["repeat"])==(label,arm,rep),
                    "old attempt label")
            prior=raw["trace"]["zero"]+raw["duration"]
            analyze5(meta,protocol["cases"][c],case_plans[c],raw)
            salts.add(raw["cache_salt"])
        else:
            gap=True
    require(len(salts)==len(retained),"duplicate initial salts")
    return {label:alt for label in group},salts


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("rerun",type=Path)
    p.add_argument("--job",default="large-main")
    p.add_argument("--case",default="long_c32")
    p.add_argument("--repeat",type=int,default=66)
    p.add_argument("--assemble",type=Path)
    p.add_argument("--also",action="append",type=Path,default=[])
    a=p.parse_args()
    if a.assemble:
        assemble(a.root,a.rerun,a.assemble,a.also)
    else:
        prepare(a.root,a.rerun,a.job,a.case,a.repeat)
        run(a.rerun/"frozen",a.rerun,a.job)
