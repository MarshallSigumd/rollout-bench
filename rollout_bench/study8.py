"""Run one explicitly named R8 stage. No implicit confirmation or background queue."""
import argparse
from contextlib import contextmanager
from importlib.metadata import version
import os
import sys
import threading
import time
from unittest.mock import patch

from . import study7, engine6, campaign7, matrix8, server8, choice8, audit8, feedback8
from .dispatch8 import dispatch8
from .offline8 import ROOT8, R7
from .study7 import ROOT, sha, read, write, load, save, digest, require
from .audit8 import GATES

FROZEN = ROOT8/"frozen"
P4 = ROOT8/"feedback"
STAGES = ("cal","aa","dev","confirm","bound","p4","follow")
SOURCES = ("study8","choice8","dispatch8","server8","audit8","metrics8","offline8","matrix8",
           "feedback8","secondary8","errata8","unseen8","campaign7","audit7","study7","metrics7",
           "live_audit5","probe5","study6","engine6","study5","study3","study4","plans5","local",
           "runner","client","round3_data","guard","feedback","replay6","dispatch5","tide",
           "pilot6","roots6","branches7","cohort","adaptive","loads7","round4_probe","archive5",
           "round3_stats","round3_audit","audit5","protect6","protection6","workloads")


def inputs():
    paths = [ROOT/"rollout_bench"/(k+".py") for k in SOURCES]
    paths.extend(ROOT/"rollout_bench"/k for k in study7.sources())
    paths.extend(ROOT/k for k in ("configs/round8_questions.json","docs/round8-protocol.md",
                                  "docs/round8-feedback-method.md","data/round8/test.jsonl",
                                  "data/round3/test.jsonl","data/round3/train.jsonl",
                                  "tests/test_choice8.py","tests/test_feedback8.py"))
    paths.extend([study7.FROZEN/"lock.json",study7.FROZEN/"qwen.json.gz",
                  engine6.ORIGINAL.parent/"qwen-main"/"manifest.json"])
    for k in ("offline","secondary","errata"):
        entries = sorted((ROOT8/k).glob("*"))
        require(entries,"missing offline evidence")
        paths.extend(x for x in entries if x.is_file())
    return {x.relative_to(ROOT).as_posix():sha(x) for x in sorted(set(paths))}


def env():
    return {k:version(k) for k in ("vllm","torch","transformers","nvidia-cuda-runtime-cu12")}


def counts(rows):
    return dict(calls=sum(len(t["budgets"]) for t in rows),budget=sum(sum(t["budgets"]) for t in rows),
                input=sum(len(t["prompt_ids"]) for t in rows))


def freeze():
    os.environ["USE_TORCH"] = "0"
    from transformers import AutoTokenizer
    old = study7.verify()
    conf = old["models"]["qwen"]
    path = engine6.HOME/"models"/conf["name"]
    require(all(sha(path/k)==v for k,v in conf["files"].items()),"model changed")
    require(env()==read(R7/"base-00"/"attempt-000"/"manifest.json")["packages"],"package drift")
    tok = AutoTokenizer.from_pretrained(path,local_files_only=True)
    cases,plans,geo = matrix8.inputs(tok)
    sources = inputs()
    packages,engine = env(),study7.engine_files()
    require(not (FROZEN/"protocol.json").exists(),"already frozen")
    for c,rows in plans.items():
        spec = cases[c]
        require(len(rows)==len(set(x["id"] for x in rows))==spec["groups"]*spec["samples_per_prompt"]
                and all(len(x["prompt_ids"])+sum(x["budgets"])+sum(map(len,x["observations"]))<=2048
                        for x in rows),"input count or context")
        if c in geo:
            require(counts(rows)==dict(calls=16,budget=2048,input=4096),"P1 budget")
        if spec["kind"]=="feedback":
            require(counts(rows)==dict(calls=16,budget=3072,input=4096),"P4 budget")
    before = study7.preflight()
    path = FROZEN/"lottery.json"
    if not path.exists():
        write(path,dict(bytes=list(os.urandom(12)),at=engine6.utc(),even="SD",odd="DS",
                        generator="os.urandom(12)",other_seed=matrix8.SEED))
    lottery = read(path)
    jobs = matrix8.design(lottery["bytes"])
    for job in jobs.values():
        for group in job["groups"]:
            rep,c = group[0][:2]
            seeds = [(x["seed"]+(rep-1)*10007+t*1000003)%2**31 for x in plans[c]
                     for t in range(len(x["budgets"]))]
            require(len(seeds)==len(set(seeds)),"sampling keys")
    p = dict(created=engine6.utc(),sources=sources,old=digest(old),jobs=jobs,lottery=lottery,
             engine=engine,python=sys.version.split()[0],packages=packages,cases=cases,geometry=geo,
             models={"qwen":conf},plans={"qwen":{c:digest(v) for c,v in plans.items()}},
             loads={c:counts(v) for c,v in plans.items()},sampling=old["sampling"],
             before=before,device=engine6.device_info("0"))
    save(FROZEN/"qwen.json.gz",plans)
    write(FROZEN/"protocol.json",p)
    write(FROZEN/"lock.json",dict(protocol=digest(p),files={x.name:sha(x) for x in FROZEN.iterdir()}))
    write(GATES/"offline.json",dict(at=p["created"],passed=True,protocol=digest(p),
          arms=choice8.ARMS,opportunities=20,original_V=4,ready="cal",starts=len(jobs)))
    print("FROZEN",digest(p),len(jobs),len(plans),"S-first coins",sum(b%2==0 for b in lottery["bytes"]))


def verify():
    p = read(FROZEN/"protocol.json")
    lock = read(FROZEN/"lock.json")
    require(p["sources"]==inputs() and digest(p)==lock["protocol"]
            and all(sha(FROZEN/n)==v for n,v in lock["files"].items())
            and p["jobs"]==matrix8.design(p["lottery"]["bytes"])
            and read(GATES/"offline.json")["protocol"]==digest(p),"protocol changed")
    plans = load(FROZEN/"qwen.json.gz")
    require({c:digest(v) for c,v in plans.items()}==p["plans"]["qwen"],"changed plan")
    return p,plans


def follow(p,plans):
    gate = read(P4/"eligibility.json")
    windows = feedback8.replay(gate,plans)
    require(len(windows) in (2,4),"no follow-up")
    orders = []
    for w in windows:
        name = w["name"]
        plans[name] = w["plan"]
        p["cases"][name] = w["case"]
        p["plans"]["qwen"][name] = digest(w["plan"])
        p["loads"][name] = counts(w["plan"])
        orders.append(matrix8.group(1,name,["affinity"])[0])
    p["jobs"]["follow-00"] = dict(id="follow-00",series="follow",model="qwen",pool=148,
                                    groups=[orders],eligibility=gate["seal"])
    write(P4/"follow-contract.json",dict(protocol=digest(p),inputs=windows,gate=gate["seal"]))
    return p,plans


def entry(stage):
    names = dict(cal=["offline"],aa=["cal"],dev=["cal","aa"],confirm=["cal","aa","dev"],
                 bound=["cal","aa","dev","confirm"],p4=["cal"],follow=["cal","p4"])[stage]
    checks = {name:read(GATES/(name+".json")) for name in names}
    ok = all(row["passed"] or (stage=="dev" and k=="aa" and row["safe"]) for k,row in checks.items())
    if stage=="follow":
        ok &= read(P4/"eligibility.json")["ok"]
    return dict(stage=stage,allowed=ok,requires={k:digest(r) for k,r in checks.items()})


def execute(p,plans,job,tok):
    folder = ROOT8/job["id"]
    old = sorted(folder.glob("attempt-*"))
    if old and (old[-1]/"finished.json").exists():
        return audit8.validate_after(p,plans,job,old[-1],tok)
    if old:
        rec = read(old[-1]/"external-interruption.json")
        require(rec["restart"] and rec["job"]==job["id"] and
                not any(all((old[-1]/"raw"/(v[3]+".json.gz")).exists() for v in group)
                        for group in job["groups"]),"ineligible restart")
    study7.preflight()
    time.sleep(8)
    before = study7.preflight()
    dest = folder/f"attempt-{len(old):03d}"
    dest.mkdir(exist_ok=False,parents=True)
    write(dest/"preflight.json",before)
    order = study7.references("qwen",[x for g in job["groups"] for x in g])
    evidence,stop = [],threading.Event()
    thread = threading.Thread(target=campaign7.monitor,args=(evidence,stop),daemon=True)
    switch = None

    @contextmanager
    def server(*args):
        nonlocal switch
        with server8.server(*args) as conn:
            switch = conn[2].with_name("protect")
            yield conn

    def policy(arm,*args):
        if arm in choice8.ARMS[:-1]:
            switch.touch()
        elif switch.exists():
            switch.unlink()
        return choice8.factory(arm,*args)

    print("OPEN",job["id"],before["utc"],flush=True)
    thread.start()
    try:
        with patch.object(engine6,"server",server),patch.object(engine6,"dispatch5",dispatch8):
            engine6.launch(p,plans,job,dest,order,policy)
    finally:
        stop.set()
        thread.join()
        write(folder/f"overlap-{len(old):03d}.json",evidence)
    return audit8.validate_after(p,plans,job,dest,tok)


def finish(p,plans,stage,save=True):
    result = audit8.summarize(p,plans,stage,save)
    write(GATES/(stage+".json"),result)
    print("STAGE",stage,{k:v for k,v in result.items() if k!="primary"},flush=True)
    return result


def run(stage):
    from tokenizers import Tokenizer
    p,plans = verify()
    permit = entry(stage)
    write(GATES/("entry-"+stage+".json"),permit)
    require(permit["allowed"],"stage not admitted")
    require(study7.engine_files()==p["engine"] and env()==p["packages"],"installation changed")
    if stage=="follow":
        follow(p,plans)
    tok = Tokenizer.from_file(str(engine6.HOME/"models"/p["models"]["qwen"]["name"]/"tokenizer.json"))
    jobs = [j for j in p["jobs"].values() if j["series"]==stage]
    for job in jobs:
        summary = execute(p,plans,job,tok)
        print("CHECKED",job["id"],summary["safe"],summary["flags"],summary["duration"],flush=True)
        if not summary["safe"]:
            write(GATES/(stage+"-failure.json"),summary)
            raise RuntimeError("safety failure")
    finish(p,plans,stage,save=stage not in ("p4","follow"))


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
