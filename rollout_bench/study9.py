"""One named R9 stage. An existing capture is never resampled for its outcome."""
from __future__ import annotations
import argparse
import json
import os
import sys
import time
from pathlib import Path

from . import study7, study8, audit9, matrix9, engine6, engine9, protect9, feedback9
from .archive5 import add
from .client9 import BASE, CELLS, LABELS
from .audit9 import GATES
from .matrix9 import PLAN, HELD
from .study7 import ROOT, sha, read, write, load, save, digest, require

STAGES = ("cal","aa","dev","p4","confirm")
READY = BASE/"offline"
SPECS = ROOT/"docs"/"round9-protocol.md"


def inputs():
    files = [*study8.inputs(),"data/round3/fetch_gsm8k.py","data/round9/test.jsonl",
             "docs/round8-errata.md","docs/round9-protocol.md"]
    paths = {ROOT/p for p in files}
    for folder in (BASE/"errata",READY):
        paths.update(f for f in folder.rglob("*") if f.is_file())
    paths.update(study8.FROZEN/name for name in ("protocol.json","qwen.json.gz","lock.json"))
    paths.update(ROOT/"rollout_bench"/(name+".py") for name in
                 ("scheduler_stats","scheduler","probe5","round3_probe","admission","affinity",
                  "study8","probe9","protect9","server9","matrix9","study9","audit9","client9",
                  "engine9","errata9","feedback9","stats9","replay9","replay9_inputs",
                  "replay9_pool","replay9_bounds","replay9_r8"))
    paths.update((ROOT/"rollout_bench").glob("replay9*.py"))
    paths.update((ROOT/"tests").glob("*9.py"))
    return {p.relative_to(ROOT).as_posix():sha(p) for p in sorted(paths)}


def prerequisite():
    u = read(READY/"client/checks.json")
    r = read(READY/"recovery/summary.json")
    require(u["windows"]==80 and u["checks"]==dict(fixed=[210,0,0,5],rotate=[226,9,7,3]) and
            r["windows"]==80 and r["ok"] and r["partial"]==72 and r["long_tool"]==8
            and r["enumerated"]==3402 and r["H1"]["floor"]==[1168]*4 and
            r["A0"]["median"]==488 and r["H1"]["median"]==464 and
            all(r[k]["direct"]>=2 for k in ("A0","H1")),"offline falsification")
    tests = read(READY/"testing.json")
    require(tests["cpu"] and tests["passed"] and not tests["cuda_initialized"],"fault tests")
    return dict(offline=digest(r),clients=digest(u),tested=digest(tests))


def contracts(plans,cases,jobs):
    records = {}
    for job in jobs.values():
        for rep,c,arm,window,role in study7.references("qwen",[x for g in job["groups"] for x in g]):
            if c not in plans and job["series"]=="confirm":
                continue
            spec = cases[c]
            keys,d = set(),[]
            for x in plans[c]:
                seeds = [(x["seed"]+10007*(rep-1)+1000003*j)%2**31 for j in range(len(x["budgets"]))]
                keys.update(seeds)
                length = len(x["prompt_ids"])
                obs = [len(b) for b in x["observations"]]
                peak = length+sum(x["budgets"])+sum(obs)
                if spec["kind"]=="feedback":
                    require(x["budgets"]==[192,192] and x["wait_ms"]==80,"P4 budgets")
                    peak = length+384+max(map(len,x["feedback_options"].values()))
                elif role=="test":
                    require(x["budgets"]==[64,192] and length==512 and
                            (peak+14)//16 in (50,51),"P1 budgets")
                require(peak<=2048,"context")
                d.append(dict(identity=x["id"],topic=x["group_id"],seed=seeds,input=length,
                         prompt=digest(x["prompt_ids"]),wait=x["wait_ms"],observation=obs,
                         tool=digest(x.get("feedback_options") or x["observations"]),
                         budget=x["budgets"],maximum=peak,
                         full=[(length+x["budgets"][0]+14)//16,(peak+14)//16]))
            require(len(keys)==16==sum(len(x["budget"]) for x in d) and
                    len(set(x["identity"] for x in d))==len(d)==spec["groups"]*spec["samples_per_prompt"]
                    and spec["concurrency"]==8,"identities")
            tag = str(rep)+"-"+c
            require(records.setdefault(tag,d)==d,"different workloads")
    return records


def freeze():
    require(not (PLAN/"protocol.json").exists() and not (PLAN/"lock.json").exists(),"already frozen")
    os.environ["USE_TORCH"] = "0"
    from transformers import AutoTokenizer
    basis = prerequisite()
    old,_ = study8.verify()
    conf = old["models"]["qwen"]
    path = engine6.HOME/"models"/conf["name"]
    require(all(sha(path/k)==v for k,v in conf["files"].items()),"model changed")
    require(study8.env()==old["packages"] and study7.engine_files()==old["engine"],"runtime drift")
    tok = AutoTokenizer.from_pretrained(path,local_files_only=True)
    new = [json.loads(b) for b in HELD.read_bytes().splitlines()]
    count = len(new)
    require(count==read(PLAN/"selection.json")["accepted"]==len({x["line"] for x in new})
            ==len({matrix9.normalize(x["question"]) for x in new}) and
            all(x["line"]>400 for x in new),"independent questions")
    cases,plans,geometry = matrix9.inputs(tok,new)
    before = study7.preflight()
    path = PLAN/"draw.json"
    if not path.exists():
        seed,order = [int.from_bytes(os.urandom(8),"big") for _ in range(2)]
        write(path,dict(seed=seed,order_seed=order,coins=list(os.urandom(32)),
              generator="os.urandom, fixed then rotating within launch, even A0 first, odd A1 first",
              at=engine6.utc()))
    lottery = read(path)
    jobs = matrix9.design(lottery)
    work = contracts(plans,cases,jobs)
    p = dict(created=engine6.utc(),sources=inputs(),old=digest(old),jobs=jobs,proof=basis,
             draw=digest(lottery),bootstrap=matrix9.BOOT,confirm_questions=count,
             engine=study7.engine_files(),python=sys.version.split()[0],packages=study8.env(),
             models={"qwen":conf},cases=cases,geometry=geometry,sampling=old["sampling"],
             plans={"qwen":{c:digest(v) for c,v in plans.items()}},contract=digest(work),
             arms={k:dict(client=v[0],mode=v[1],measurement=protect9.MEASUREMENT) for k,v in CELLS.items()},
             labels=LABELS,before=before,device=engine6.device_info("0"))
    write(PLAN/"work.json",work)
    save(PLAN/"qwen.json.gz",plans)
    write(PLAN/"protocol.json",p)
    write(PLAN/"lock.json",dict(protocol=digest(p),files={x.name:sha(x) for x in PLAN.iterdir()}))
    write(GATES/"offline.json",dict(at=p["created"],passed=True,protocol=digest(p),p4=True,
          development=True,independent=count==64,proof=basis))
    print("FROZEN",digest(p),len(plans),"plans",count,"new questions")


def verify():
    p = read(PLAN/"protocol.json")
    lock = read(PLAN/"lock.json")
    require(p["sources"]==inputs() and digest(p)==lock["protocol"] and
            all(sha(PLAN/n)==v for n,v in lock["files"].items()) and
            p["jobs"]==matrix9.design(read(PLAN/"draw.json")) and
            read(GATES/"offline.json")["protocol"]==digest(p) and p["proof"]==prerequisite(),"lock changed")
    plans = load(PLAN/"qwen.json.gz")
    require({c:digest(v) for c,v in plans.items()}==p["plans"]["qwen"] and
            digest(contracts(plans,p["cases"],p["jobs"]))==p["contract"],"work changed")
    return p,plans


def entry(stage):
    deps = dict(cal=[],aa=["cal"],dev=["cal","aa"],p4=["cal"],confirm=["cal","aa","dev"])
    states = {}
    for name in ["offline",*deps[stage]]:
        f = GATES/(name+".json")
        states[name] = read(f) if f.exists() else {}
    denied = [k for k,s in states.items() if not s.get("safe" if stage=="dev" and k=="aa" else "passed")]
    if stage=="confirm" and not states["offline"].get("independent"):
        denied.append("questions")
    return dict(stage=stage,allowed=not denied,denied=denied,
                requires={k:digest(s) if s else None for k,s in states.items()})


def execute(p,plans,job,tok):
    folder = BASE/job["id"]
    old = sorted(folder.glob("attempt-*"))
    if old and (old[-1]/"finished.json").exists():
        require(not (old[-1]/"failure.json").exists(),"failed receipt")
        return audit9.validated(p,plans,job,old[-1],tok,commit=True)
    if old:
        path = old[-1]/"external-interruption.json"
        require(path.exists() and len(old)==1 and not list(BASE.glob("*/attempt-001")),"cannot retry")
        r = read(path)
        require(r["job"]==job["id"] and r["external"] is True and r["evidence"] and
                not (old[-1]/"failure.json").exists() and
                len(list((old[-1]/"raw").glob("*.json.gz")))<3+sum(map(len,job["groups"])),
                "only incomplete services after documented external interruption")
    study7.preflight()
    time.sleep(8)
    before = study7.preflight()
    dest = folder/f"attempt-{len(old):03d}"
    dest.mkdir(exist_ok=False,parents=True)
    write(dest/"preflight.json",before)
    print("OPEN",job["id"],before["utc"],flush=True)
    try:
        engine9.launch(p,plans,job,dest)
        parts = audit9.validated(p,plans,job,dest,tok,commit=True)
        require(parts["services"][0]["safe"],"unsafe capture")
        return parts
    except Exception as err:
        write(dest/"failure.json",dict(at=engine6.utc(),kind=type(err).__name__,
              captured=sorted(x.name for x in (dest/"raw").glob("*.json.gz"))))
        raise


def run(stage):
    p,plans = verify()
    permit = entry(stage)
    write(GATES/("entry-"+stage+".json"),permit)
    if not permit["allowed"]:
        print("CLOSED",stage,"denied",permit["denied"])
        return
    from tokenizers import Tokenizer
    require(study7.engine_files()==p["engine"] and study8.env()==p["packages"],"installation changed")
    tok = Tokenizer.from_file(str(engine6.HOME/"models"/p["models"]["qwen"]["name"]/"tokenizer.json"))
    parts = []
    for job in p["jobs"].values():
        if job["series"]!=stage:
            continue
        data = execute(p,plans,job,tok)
        parts.append(data)
        s = data["services"][0]
        print("CHECKED",s["job"],s["safe"],s["flags"],s["duration"],flush=True)
    result,_ = audit9.summarize(stage,parts,save=stage!="p4")
    write(GATES/(stage+".json"),result)
    print("STAGE",stage,result["passed"],result["tests"],result["elapsed"],flush=True)
    if stage=="p4":
        feedback9.first(feedback_raw(p),plans,feedback9.P4,result)


def feedback_raw(p):
    return [load(dest/"raw"/(row[3]+".json.gz")) for job in p["jobs"].values() if job["series"]=="p4"
            for dest in [sorted((BASE/job["id"]).glob("attempt-*"))[-1]]
            for g in job["groups"] for row in g]


if __name__=="__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("stage",choices=["verify","freeze",*STAGES],default="verify",nargs="?")
    args = cli.parse_args()
    if args.stage=="freeze":
        freeze()
    elif args.stage=="verify":
        print("VERIFIED",digest(verify()[0]))
    else:
        run(args.stage)
