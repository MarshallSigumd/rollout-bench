"""Append-only launcher for R7. One synchronous server per independent comparison."""
import argparse
import importlib.util
import json
import os
from contextlib import contextmanager
from pathlib import Path
import subprocess
import time

from . import audit5,branches7,dispatch5,engine6,protection6,study6
from .archive5 import add
from .loads7 import catalog7,plan7
from .metrics7 import extract
from .offline7 import DEST
from .round3_audit import require
from .study3 import ROOT,load,save,digest
from .study5 import sha

CFG = ROOT/"configs"/"round7.json"
FROZEN = DEST/"frozen"


def read(p):
    return json.loads(p.read_bytes())


def write(p,data):
    add(p,(json.dumps(data,ensure_ascii=False,indent=2,sort_keys=True)+"\n").encode())


def sources():
    return {**study6.inputs("supplement"),**protection6.inputs(),**{
        s+".py":sha(ROOT/"rollout_bench"/(s+".py")) for s in
        ("roots6","study7","branches7","loads7","secondary7","metrics7","offline7","audit5",
         "live_audit5","round3_stats","round3_audit","round4_probe","engine6")}}


def engine_files():
    root = Path(importlib.util.find_spec("vllm").origin).parent/"v1"/"core"
    return {s:sha(root/s) for s in ("block_pool.py","kv_cache_manager.py",
                                    "single_type_kv_cache_manager.py","sched/scheduler.py")}


def design(config):
    jobs = {}
    for stage,model,start,n,cases,arms,params in config["stages"]:
        for j in range(n):
            name = f"{stage}-{j:02d}"
            groups = []
            reverse = j>=n/2
            for i,c in enumerate(cases.split()):
                order = arms.split()
                shift = (min(j,n-1-j)+i)%len(order)
                order = order[shift:]+order[:shift]
                groups.append([[start+j,c,a,f"{start+j}-{c}-{a}","test"] for a in
                               (order[::-1] if reverse else order)])
            if reverse:
                groups.reverse()
            jobs[name] = dict(id=name,series=stage,model=model,groups=groups,
                              reverse=reverse,rep=start+j,**params)
    return jobs


def freeze():
    os.environ["USE_TORCH"]="0"
    from transformers import AutoTokenizer
    from .offline7 import main
    main()
    config = read(CFG)
    old = read(engine6.ORIGINAL/"protocol.json")
    jobs = design(config)
    cases = catalog7()
    dest = FROZEN
    require(not dest.exists(),"already frozen")
    p = dict(created=engine6.utc(),config=sha(CFG),rules=config,jobs=jobs,
             old=digest(old),models=old["models"],cases={},plans={},sources=sources(),
             engine=engine_files(),sampling=dict(temperature=.8,top_p=.95,seed=42),
             offline={x.name:sha(x) for x in (DEST/"offline").iterdir()})
    storage = {}
    for model,conf in old["models"].items():
        path = engine6.HOME/"models"/conf["name"]
        require(all(sha(path/k)==h for k,h in conf["files"].items()),"model mismatch")
        tok = AutoTokenizer.from_pretrained(path,local_files_only=True)
        names = {x[1] for job in jobs.values() if job["model"]==model for g in job["groups"] for x in g}
        names.add("fanout_c32" if model=="qwen3b" else "four")
        stored = load(engine6.ORIGINAL/(model+".json.gz"))
        storage[model] = {}
        for name in sorted(names):
            c = cases[name]
            rows = plan7(c,tok,conf["shape"][0])
            if name in stored:
                require(digest(rows)==digest(stored[name]),"old workload changed "+name)
            require(len({r["id"] for r in rows})==len(rows)==c["samples_per_prompt"]*c["groups"],
                    "unique identities")
            require(all(len(r["prompt_ids"])+sum(r["budgets"])+sum(map(len,r["observations"]))
                        <=conf["shape"][0] for r in rows),"context "+name)
            if c.get("parent7") in ("long_tool","multi_eos"):
                require(len(rows)==8 and sum(sum(r["budgets"]) for r in rows)==2048
                        and sum(len(r["prompt_ids"]) for r in rows)==4096,"load "+name)
            if c.get("questions7"):
                previous = {tuple(x["prompt_ids"]) for v in stored.values() for x in v}
                require(not any(tuple(x["prompt_ids"]) in previous for x in rows),"seen")
            p["cases"][name] = c
            storage[model][name] = rows
        p["plans"][model] = {k:digest(v) for k,v in storage[model].items()}
    p["loads"] = {m:{k:dict(calls=sum(len(t["budgets"]) for t in v),
             budget=sum(sum(t["budgets"]) for t in v),prompt=sum(len(t["prompt_ids"]) for t in v))
             for k,v in data.items()} for m,data in storage.items()}
    for job in jobs.values():
        for group in job["groups"]:
            rep,c = group[0][:2]
            seeds = [(r["seed"]+(rep-1)*10007+t*1000003)%2**31 for r in storage[job["model"]][c]
                     for t in range(len(r["budgets"]))]
            require(len(set(seeds))==len(seeds),"nonunique sampling keys")
    dest.mkdir(exist_ok=False,parents=True)
    for model,data in storage.items():
        save(dest/(model+".json.gz"),data)
    write(dest/"protocol.json",p)
    write(dest/"lock.json",dict(protocol=digest(p),files={f.name:sha(f) for f in dest.iterdir()}))
    print("FROZEN",digest(p),len(jobs),p["loads"]["qwen"]["long_tool"],flush=True)


def verify():
    p = read(FROZEN/"protocol.json")
    lock = read(FROZEN/"lock.json")
    require(digest(p)==lock["protocol"] and all(sha(FROZEN/f)==v for f,v in lock["files"].items())
            and p["sources"]==sources() and sha(CFG)==p["config"] and p["jobs"]==design(read(CFG))
            and all(sha(DEST/"offline"/f)==v for f,v in p["offline"].items()),"protocol drift")
    return p


def references(model,order):
    name = "fanout_c32" if model=="qwen3b" else "four"
    def ref(tag):
        return [199,name,"affinity",tag+"-"+name+"-affinity",tag]
    mid = len(order)//2
    return [ref("before"),*order[:mid],ref("middle"),*order[mid:],ref("after")]


def validate(meta,plan,case,raw):
    original = audit5.decide
    try:
        audit5.decide = branches7.decide
        r = audit5.analyze5(meta,case,plan,raw,branches7.factory)
    finally:
        audit5.decide = original
    extra,calls,steps = extract(raw,plan,meta)
    r.update(extra)
    if raw["strategy"].removesuffix("_plain") in branches7.OPTIONS and r.get("route")=="return":
        require(not r["shared_duplicate_peak"] and r["physical_peak"]<=meta["pool"]
                and not r["scheduler_preemptions"] and not r["rescheduled_tokens"],"new safety failure")
        for e in raw["trace"]["decisions"]:
            if e["index"] is not None:
                require(e["detail"]["full"]<=meta["pool"],"unsafe full price")
    if case["fixed"]:
        require(r["budget_tokens"]==r["output_tokens"],"length")
    return r,calls,steps


def preflight():
    apps = subprocess.check_output(["nvidia-smi","--query-compute-apps=pid",
                  "--format=csv,noheader,nounits"],text=True).strip()
    require(not apps,"other GPU process active; leave alone")
    return dict(utc=engine6.utc(),gpu=subprocess.check_output(["nvidia-smi",
        "--query-gpu=memory.used,power.draw,temperature.gpu,clocks.sm,utilization.gpu",
        "--format=csv,noheader,nounits"],text=True).strip(),compute=apps,
        available_kib=next(int(v.split()[1]) for v in Path("/proc/meminfo").read_text().splitlines()
                           if v.startswith("MemAvailable:")))


def run(p,job):
    require(p["engine"]==engine_files(),"APC implementation changed")
    model = job["model"]
    plans = load(FROZEN/(model+".json.gz"))
    folder = DEST/job["id"]
    offset,i,done = study6.remaining(job,folder)
    if done:
        return
    order = references(model,[x for g in job["groups"][offset:] for x in g])
    require(not any("$" in v[2] for v in order),"unresolved candidate")
    preflight()
    time.sleep(8)
    before = preflight()
    dest = folder/f"attempt-{i:03d}"
    dest.mkdir(exist_ok=False,parents=True)
    write(dest/"preflight.json",before)
    controlled = job.get("pool",148)==148 and job.get("apc","on")=="on" and model=="qwen"
    original,previous = engine6.server,dispatch5.decide
    switch = None

    @contextmanager
    def server(*args):
        nonlocal switch
        with (protection6.server if controlled else original)(*args) as conn:
            switch = conn[2].with_name("protect")
            yield conn

    def policy(arm,*args):
        if branches7.guarded(arm):
            require(controlled,"missing guard")
            switch.touch()
        elif switch.exists():
            switch.unlink()
        return branches7.factory(arm,*args)
    try:
        engine6.server,dispatch5.decide = server,branches7.decide
        engine6.launch(p,plans,job,dest,order,policy)
    finally:
        engine6.server,dispatch5.decide = original,previous
    check_attempt(p,dest)


def check_attempt(p,dest):
    receipt = study6.record(dest)
    require(receipt is not None,"missing receipt")
    meta = read(dest/"manifest.json")
    require(meta["protocol"]==digest(p),"wrong protocol")
    plans = load(FROZEN/(meta["model"]+".json.gz"))
    rows = []
    for rep,c,a,label,role in meta["order"]:
        raw = load(dest/"raw"/(label+".json.gz"))
        require((raw["repeat"],raw["case"],raw["strategy"],raw["role"])==(rep,c,a,role),"mismatch")
        data,_,_ = validate(meta,plans[c],p["cases"][c],raw)
        rows.append(dict(window=label,role=role,steps=data["steps"],calls=len(raw["requests"]),
                  tokens=data["output_tokens"],duration=raw["duration"],four=data["four_output_steps"],
                  replay=data["rescheduled_tokens"],preemptions=data["scheduler_preemptions"],
                  peak=data["physical_peak"],duplicate=data["shared_duplicate_peak"],
                  changed=sum(e["detail"].get("v7",{}).get("validated",e["index"])!=e["index"]
                              for e in raw["trace"]["decisions"])))
    write(dest/"checked.json",dict(drift=receipt["drift"],rows=rows))
    return rows


def calibrate(p,stage):
    drifts = []
    for job in p["jobs"].values():
        if job["series"]!=stage:
            continue
        run(p,job)
        folder = sorted((DEST/job["id"]).glob("attempt-*"))[-1]
        check_attempt(p,folder)
        drifts.append(read(folder/"finished.json")["drift"])
    ok = len(drifts)==3 and sum(abs(v)<=.1 for v in drifts)>=2
    write(DEST/"gates"/(stage+".json"),dict(drift=drifts,passed=ok,at=read(folder/"finished.json")["end"]))
    print("CALIBRATION",stage,drifts,ok,flush=True)
    require(ok,"calibration failed")


if __name__=="__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("command",choices=["freeze","cal","cal_smol","cal_large","start"])
    cli.add_argument("name",nargs="?")
    args = cli.parse_args()
    if args.command=="freeze":
        freeze()
    elif args.command=="start":
        p = verify()
        j = p["jobs"][args.name]
        require(read(DEST/"gates"/("permit-"+j["series"]+".json"))["passed"],"stage closed")
        run(p,j)
    else:
        p = verify()
        if args.command=="cal_large":
            require(read(DEST/"gates"/"large-entry.json")["passed"],"3B not eligible")
        calibrate(p,args.command)
