"""Round five. Each job uses a fresh isolated engine and an immutable execution plan."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import secrets
import shutil
import subprocess
import sys
import time
from datetime import datetime,timezone
from importlib.metadata import version
from pathlib import Path

from .bench import json_file
from .client import Client
from .dispatch5 import dispatch5, make_policy
from .feedback import judge
from .local import HOME, block_bytes, device_info, server
from .plans5 import CONFIG, MODELS5, catalog, plan5, spec5
from .probe5 import LiveReader
from .study3 import ROOT, _tail, digest, pressure, responder, save, load
from .study4 import device
from .telemetry import Monitor


def windows(job):
    arms = job["arms"]
    for k in range(job["repeats"]):
        repeat=job["first"]+k
        for i,name in enumerate(job["cases"]):
            shift=(k+i)%len(arms)
            order=arms[shift:]+arms[:shift]
            if k//len(arms)%2:
                order=order[::-1]
            for arm in order:
                yield repeat,name,arm,f"{repeat:03d}-{name}-{arm}"


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def sources():
    return {p.name:sha(p) for p in sorted((ROOT/"rollout_bench").glob("*.py"))
            if p.stem in ("study5","plans5","dispatch5","probe5","cohort","adaptive","wave","arrival5",
                          "balanced","affinity","admission","study4","runner","client",
                          "local","telemetry","round3_probe","round4_probe","scheduler")}


def freeze(cfg, out):
    os.environ["USE_TORCH"]="0"
    from transformers import AutoTokenizer
    data=json.loads(cfg.read_text())
    cases=catalog()
    out.mkdir(parents=True,exist_ok=False)
    names=set()
    manifest=dict(config=data, cases={}, sources=sources(), models={},
                  created_utc=datetime.now(timezone.utc).isoformat(), seed=42,
                  temperature=0.8,top_p=0.95,plans={},schedule={})
    for j in data["jobs"]:
        key=j["id"]
        if (key in names or not key.replace("-","").isalnum() or j["repeats"]<=0 or
            len(set(j["cases"]))!=len(j["cases"]) or not j["cases"] or
            len(set(j["arms"]))!=len(j["arms"]) or not j["arms"]):
            raise ValueError("Invalid experimental design")
        names.add(key)
        manifest["schedule"][key]=list(windows(j))
        for c in j["cases"]:
            manifest["cases"][c]=cases[c]
    for model in sorted({j["model"] for j in data["jobs"]}):
        conf=MODELS5[model]
        path=HOME/"models"/conf["name"]
        tok=AutoTokenizer.from_pretrained(path,local_files_only=True)
        ids=sorted({k for j in data["jobs"] if j["model"]==model for k in j["cases"]})
        artifacts={p:sha(path/p) for p in ["tokenizer.json","tokenizer_config.json",
                                           "config.json","model.safetensors"]}
        if conf.get("weights_sha256",artifacts["model.safetensors"])!=artifacts["model.safetensors"]:
            raise ValueError("Model checksum")
        manifest["models"][model]=dict(conf,files=artifacts)
        plans={k:plan5(cases[k],tok,conf["shape"][0]) for k in ids}
        from .arrival5 import event_replay
        for k in ids:
            if "arrivals" in cases[k] or "waits" in cases[k]:
                for arm in ("span","affinity","adaptive","wave","cohort"):
                    result=event_replay(cases[k],plans[k],arm)
                    if result!=event_replay(cases[k],plans[k],arm):
                        raise ValueError("Non-reproducible event replay")
                    manifest.setdefault("arrival_checks",{})[model+"/"+k+"/"+arm]=result
        save(out/(model+".json.gz"),plans)
        manifest["plans"][model]={k:digest(p) for k,p in plans.items()}
    json_file(out/"protocol.json",manifest)
    print("FROZEN",digest(manifest),{k:len(v) for k,v in manifest["schedule"].items()},flush=True)


class BoardMonitor(Monitor):
    """Read clock, power and device-wide memory in one nvidia-smi call per sample."""
    def _sample(self):
        super()._sample()
        fields=("gpu_memory_used_mib","gpu_memory_total_mib","gpu_util_pct",
                "sm_mhz","power_w","temperature_c")
        r=self._rows[-1]
        r.update(dict.fromkeys(fields))
        try:
            data=subprocess.run(["nvidia-smi","--id=0","--format=csv,noheader,nounits",
                "--query-gpu=memory.used,memory.total,utilization.gpu,clocks.sm,power.draw,temperature.gpu"],
                text=True,capture_output=True,check=True,timeout=2).stdout.split(",")
            for name,v in zip(fields,data,strict=True):
                try:
                    r[name]=float(v.strip())
                except ValueError:
                    self._warnings.add("missing "+name)
        except (OSError,subprocess.SubprocessError,ValueError) as exc:
            self._warnings.add("GPU sample: "+type(exc).__name__)


def score(raw,plan,tokenizer):
    by_id={p["id"]:p for p in plan}
    outputs={(v["trajectory"],v["turn"]):v for v in raw["tokens"]}
    for r in raw["requests"]:
        item=outputs[r["trajectory"],r["turn"]]
        reference=by_id[r["trajectory"]].get("reference")
        if reference is not None:
            item["text"]=tokenizer.decode(item["output_ids"],skip_special_tokens=True)
            r["verdict"]=judge(item["text"],reference)
            r["reward"]=int(r["verdict"]=="correct")


def measure(job,c,plan,arm,repeat,label,client,reader,probe,args,tok,out):
    spec=spec5(c)
    policy=make_policy(arm,args.pool,args.apc,spec)
    react=responder(plan,tok) if c["kind"]=="feedback" else None
    salt=secrets.token_hex(24)
    steps=probe.with_name("steps.jsonl")
    left,right=probe.stat().st_size,steps.stat().st_size
    monitor=BoardMonitor(client.url+"/metrics",0.20,None)
    dev,first=device(args.gpu),pressure()
    monitor.start()
    try:
        geometry=monitor.cache_config()
        if (geometry["kv_blocks_per_engine"]!=args.pool+1 or geometry["kv_block_tokens"]!=16
            or geometry["prefix_caching_enabled"]!=(args.apc=="on")):
            raise RuntimeError(f"Unexpected cache geometry {geometry}")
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
               scheduler=_tail(probe,left).decode(),steps=_tail(steps,right).decode())
    score(raw,plan,tok)
    save(out/"raw"/(label+".json.gz"),raw)
    rows=raw["requests"]
    if (len(rows)!=len(plan)*spec.turns or any(r["error"] for r in rows)
        or c["fixed"] and any(not r["full"] or r["finish_reason"]!="length" for r in rows)):
        raise RuntimeError("Workload mismatch: "+str([r["error"] for r in rows if r["error"]]))
    total=sum(r["output_tokens"] for r in rows)
    replay=sum(json.loads(s)["replayed"] for s in raw["scheduler"].splitlines())
    print(job["id"],label,total,round(raw["duration"],3),round(total/raw["duration"],3),
          stats["preemptions"],replay,sum(r["history_refill_tokens"] for r in rows),
          raw["policy"].get("route","-"),stats["warnings"],flush=True)


def run(frozen,root,job_id,attempt=None):
    from tokenizers import Tokenizer
    manifest=json.loads((frozen/"protocol.json").read_text())
    job=next(j for j in manifest["config"]["jobs"] if j["id"]==job_id)
    model=job["model"]
    conf=manifest["models"][model]
    path=HOME/"models"/conf["name"]
    if sources()!=manifest["sources"]:
        raise ValueError("Re-freeze in a new directory after source changes")
    for file,h in conf["files"].items():
        if sha(path/file)!=h:
            raise ValueError("Local model changed")
    tok=Tokenizer.from_file(str(path/"tokenizer.json"))
    plans=load(frozen/(model+".json.gz"))
    for k,p in plans.items():
        if manifest["plans"][model][k]!=digest(p):
            raise ValueError("Plan mismatch")
    out=root/(attempt or job_id)
    out.mkdir(parents=True,exist_ok=False)
    (out/"raw").mkdir()
    pool=job.get("pool",conf["pool"])
    args=argparse.Namespace(model_dir=path,gpu="0",seed=42,startup_timeout=420,pool=pool,
                        shape=conf["shape"],apc=job.get("apc","on"),live5=True,
                        no_probe=False,step_probe=True)
    args.kv_bytes=(pool+1)*block_bytes(json.loads((path/"config.json").read_text()))
    packages={n:version(n) for n in ("vllm","torch","transformers","nvidia-cuda-runtime-cu12")}
    if packages["vllm"]!="0.12.0":
        raise ValueError("Only validated on vLLM 0.12.0")
    meta=dict(job=job_id,model=model,pool=pool,apc=args.apc,kv_budget_bytes=args.kv_bytes,revision5=2,
              protocol=digest(manifest),gpu=device_info(args.gpu),packages=packages,
              created_utc=datetime.now(timezone.utc).isoformat(),warmups=4,interval_s=.20,
              python=sys.version.split()[0],host_kib={a.strip(":"):int(b) for a,b,*_ in
              map(str.split,Path("/proc/meminfo").read_text().splitlines())
              if a in ("MemTotal:","SwapTotal:")})
    json_file(out/"manifest.json",meta)
    with server(args,out,args.apc) as (_,url,probe,flags):
        client=Client(url,conf["name"],1800,details_enabled=True)
        if client.max_context!=args.shape[0]:
            raise ValueError("Unexpected model length")
        reader=LiveReader(probe.with_name("live.bin"))
        meta.update(flags=flags,service_model=client.model,max_context=client.max_context)
        json_file(out/"manifest.json",meta)
        try:
            for i in range(meta["warmups"]):
                client.complete(client.encode("Solve 7*8 and explain the answer.\nAnswer:"),
                                24,i,secrets.token_hex(24))
            for rep,name,arm,label in manifest["schedule"][job_id]:
                measure(job,manifest["cases"][name],plans[name],arm,rep,label,
                        client,reader,probe,args,tok,out)
        finally:
            reader.close()


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    actions=cli.add_subparsers(dest="action",required=True)
    p=actions.add_parser("freeze")
    p.add_argument("cfg",type=Path)
    p.add_argument("out",type=Path)
    p=actions.add_parser("run")
    p.add_argument("frozen",type=Path)
    p.add_argument("root",type=Path)
    p.add_argument("jobs",nargs="+")
    opt=cli.parse_args()
    if opt.action=="freeze":
        freeze(opt.cfg,opt.out)
    else:
        for item in opt.jobs:
            key,_,retry=item.partition("=")
            run(opt.frozen,opt.root,key,retry or None)
