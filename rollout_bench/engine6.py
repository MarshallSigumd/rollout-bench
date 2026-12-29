"""One synchronous local engine per launch, with reproducible timing references."""
from __future__ import annotations
import argparse
import hashlib
import json
from datetime import datetime,timezone
from importlib.metadata import version
import os
from pathlib import Path
import secrets
import subprocess
import sys
import time
from contextlib import contextmanager

from .bench import json_file
from .client import Client
from .dispatch5 import dispatch5, make_policy
from .local import HOME, block_bytes, device_info, server
from .plans5 import MODELS5, spec5
from .probe5 import LiveReader
from .round3_audit import require
from .study3 import ROOT, _tail, digest, pressure, responder, save, load
from .study4 import device
from .study5 import BoardMonitor, score, sha, sources

ORIGINAL=ROOT/"experiments"/"round5"/"formal"/"frozen"


def utc():
    return datetime.now(timezone.utc).isoformat()


def process_memory():
    """WSL may omit CUDA process accounting. Never substitute board-wide memory."""
    try:
        rows=subprocess.run(["nvidia-smi","--id=0","--query-compute-apps=pid,used_memory",
                             "--format=csv,noheader,nounits"],text=True,capture_output=True,
                             timeout=3,check=True).stdout.splitlines()
        measured=[]
        for line in rows:
            pid,used=[s.strip() for s in line.split(",")]
            if not pid.isdigit() or not used.isdigit():
                continue
            if not Path("/proc",pid,"comm").exists():
                continue
            if "VLLM" in Path("/proc",pid,"comm").read_text():
                measured.append(int(used))
        return measured[0] if len(measured)==1 else None
    except (ValueError,OSError,subprocess.SubprocessError):
        return None


def acquire(job,c,plan,arm,repeat,label,client,reader,probe,args,tok,out,policy_factory,
            role="test"):
    spec=spec5(c)
    policy=policy_factory(arm,args.pool,args.apc,spec)
    react=responder(plan,tok) if c["kind"]=="feedback" else None
    salt=secrets.token_hex(24)
    steps=probe.with_name("steps.jsonl")
    left,right=probe.stat().st_size,steps.stat().st_size
    monitor=BoardMonitor(client.url+"/metrics",.20,None)
    dev=device(args.gpu)
    proc=process_memory()
    first=pressure()
    started=utc()
    monitor.start()
    try:
        geometry=monitor.cache_config()
        require(geometry["kv_blocks_per_engine"]==args.pool+1 and
                geometry["kv_block_tokens"]==16 and
                geometry["prefix_caching_enabled"]==(args.apc=="on"),"cache geometry changed")
        start=time.process_time_ns()
        raw=dispatch5(spec,plan,repeat,c["fixed"],client,salt,policy,reader,
                      c["kind"] in ("tool","feedback"),react)
        cpu=time.process_time_ns()-start
    finally:
        samples,stats=monitor.stop()
    last=pressure()
    raw.update(job=job["id"],window=label,repeat=repeat,strategy=arm,case=spec.name,
               cache_salt=salt,plan_hash=digest(plan),device_before=dev,client_cpu_ns=cpu,
               pressure={k:last[k]-v for k,v in first.items()},samples=samples,server=stats,
               scheduler=_tail(probe,left).decode(),steps=_tail(steps,right).decode(),
               role=role,start_utc=started,end_utc=utc(),process_mib=proc)
    score(raw,plan,tok)
    target=out/"raw"/(label+".json.gz")
    save(target,raw)
    rows=raw["requests"]
    require(len(rows)==len(plan)*spec.turns and not any(r["error"] for r in rows)
            and (not c["fixed"] or all(r["full"] and r["finish_reason"]=="length" for r in rows)),
            "Work mismatch "+label)
    total=sum(r["output_tokens"] for r in rows)
    replay=sum(json.loads(s)["replayed"] for s in raw["scheduler"].splitlines())
    print(job["id"],label,total,round(raw["duration"],3),round(total/raw["duration"],3),
          stats["preemptions"],replay,sum(r["history_refill_tokens"] for r in rows),
          raw["policy"].get("route","-"),stats["warnings"],flush=True)
    return dict(window=label,sha=sha(target),tokens_s=total/raw["duration"],
                stall=raw["pressure"].get("memory_full_us",0)/1e6/raw["duration"])


def launch(protocol,plans,job,dest,order,factory=make_policy):
    from tokenizers import Tokenizer
    model=job["model"]
    conf=protocol["models"][model]
    path=HOME/"models"/conf["name"]
    for file,h in conf["files"].items():
        require(sha(path/file)==h,"local model changed "+file)
    for _,name,_,_,_ in order:
        require(protocol["plans"][model][name]==digest(plans[name]),"plan changed")
    tok=Tokenizer.from_file(str(path/"tokenizer.json"))
    (dest/"raw").mkdir(parents=True,exist_ok=False)
    args=argparse.Namespace(model_dir=path,gpu="0",seed=42,startup_timeout=480,
                        pool=job.get("pool",conf["pool"]),shape=conf["shape"],
                        apc=job.get("apc","on"),live5=True,no_probe=False,step_probe=True)
    args.kv_bytes=(args.pool+1)*block_bytes(json.loads((path/"config.json").read_bytes()))
    packages={n:version(n) for n in ("vllm","torch","transformers","nvidia-cuda-runtime-cu12")}
    require(packages["vllm"]=="0.12.0","engine version")
    meta=dict(job=job["id"],model=model,pool=args.pool,apc=args.apc,kv_budget_bytes=args.kv_bytes,
              revision5=2,revision6=1,protocol=digest(protocol),gpu=device_info(args.gpu),
              packages=packages,created_utc=utc(),order=order,warmups=4,interval_s=.2,
              python=sys.version.split()[0],host_kib={a.strip(":"):int(b) for a,b,*_ in
              map(str.split,Path("/proc/meminfo").read_text().splitlines())
              if a in ("MemTotal:","SwapTotal:")})
    json_file(dest/"manifest.json",meta)
    results=[]
    with server(args,dest,args.apc) as (_,url,probe,flags):
        client=Client(url,conf["name"],1800,details_enabled=True)
        require(client.max_context==args.shape[0],"unexpected context")
        reader=LiveReader(probe.with_name("live.bin"))
        meta.update(flags=flags,service_model=client.model,max_context=client.max_context)
        json_file(dest/"manifest.json",meta)
        try:
            for i in range(meta["warmups"]):
                client.complete(client.encode("Solve 7*8 and explain the answer.\nAnswer:"),
                                24,i,secrets.token_hex(24))
            for rep,name,arm,label,role in order:
                results.append(acquire(job,protocol["cases"][name],plans[name],arm,rep,label,
                                       client,reader,probe,args,tok,dest,factory,role))
        finally:
            reader.close()
    drift=results[-1]["tokens_s"]/results[0]["tokens_s"]-1
    json_file(dest/"finished.json",dict(end=utc(),rows=results,drift=drift))
    print("CLOSED",job["id"],"drift",round(drift,5),flush=True)
    return drift


def bracket(model,order):
    c={"qwen":"four","smol":"four","qwen3b":"fanout_c32"}[model]
    def ref(phase):
        return (91,c,"affinity",phase+"-"+c+"-affinity",phase)
    return [ref("before"),*order,ref("after")]


def calibrate(folder,model):
    parent=json.loads((ORIGINAL/"protocol.json").read_bytes())
    require(parent["sources"]==sources(),"fifth-round runtime changed")
    plans=load(ORIGINAL/(model+".json.gz"))
    other="shared_c16" if model=="qwen3b" else "grouped"
    p=dict(parent=digest(parent),engine6=sha(Path(__file__)),models={model:parent["models"][model]},
           cases=parent["cases"],plans={model:parent["plans"][model]},schedule={},created_utc=utc(),
           design="Three cold starts, identical first/last Affinity, 10 percent limit")
    folder.mkdir(parents=True,exist_ok=False)
    for i in range(3):
        p["schedule"][f"cal-{i}"]=bracket(model,[(91,other,"affinity","middle-"+other,"cal")])
    json_file(folder/"protocol.json",p)
    drift=[]
    for k,order in p["schedule"].items():
        drift.append(launch(p,plans,dict(id=k,model=model),folder/k,order))
    ok=sum(abs(x)>.10 for x in drift)<2
    json_file(folder/"verdict.json",dict(ok=ok,drift=drift))
    print("CALIBRATED",model,ok,drift)
    if not ok:
        raise SystemExit(2)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder",type=Path)
    cli.add_argument("model",choices=MODELS5)
    a=cli.parse_args()
    calibrate(a.folder,a.model)
