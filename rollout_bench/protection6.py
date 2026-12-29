"""Isolated, switchable free-list experiment after the frozen main campaign."""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import time

from . import engine6, study6
from .local import HOME, _port, _ready
from .round3_audit import require
from .study3 import ROOT, digest, load
from .study5 import sha
from .tide import factory6


def factory(arm,pool,apc,spec,*,pilot=False):
    return factory6(arm.removeprefix("keep_"),pool,apc,spec,pilot=pilot)


def inputs():
    return {file:sha(ROOT/"rollout_bench"/file)
            for file in ("protect6.py","protection6.py")}


@contextmanager
def server(args,out,apc):
    port=_port()
    log=out/"apc-on.log"
    base=json.loads((engine6.ORIGINAL.parent/"qwen-main"/"manifest.json").read_bytes())
    flags=base["flags"]
    require(apc=="on" and args.kv_bytes==base["kv_budget_bytes"] and
            flags[-1]=="rollout_bench.probe5.LiveScheduler","guard engine geometry")
    flags[-1]="rollout_bench.protect6.GuardedScheduler"
    cmd=[sys.executable,"-m","rollout_bench.guard",str(os.getpid()),str(HOME),str(args.gpu),
         "--model",str(args.model_dir),"--served-model-name",args.model_dir.name,
         "--host","127.0.0.1","--port",str(port),*flags]
    with tempfile.TemporaryDirectory(prefix="rollout-") as temp,log.open("wb") as stream:
        probe=Path(temp)/"scheduler.jsonl"
        env=dict(os.environ,CUDA_VISIBLE_DEVICES=args.gpu,VLLM_NO_USAGE_STATS="1",
                 DO_NOT_TRACK="1",HF_HUB_OFFLINE="1",OMP_NUM_THREADS="2",
                 VLLM_USE_V1="1",TOKENIZERS_PARALLELISM="false",ROLLOUT_SCHED_LOG=str(probe),
                 ROLLOUT_STEP_LOG=str(probe.with_name("steps.jsonl")),
                 ROLLOUT_LIVE_FILE=str(probe.with_name("live.bin")),
                 PYTHONPATH=str(ROOT),PYTHONDONTWRITEBYTECODE="1")
        env.pop("VLLM_API_KEY",None)
        p=subprocess.Popen(cmd,stdout=stream,stderr=subprocess.STDOUT,env=env,start_new_session=True)
        try:
            deadline=time.monotonic()+args.startup_timeout
            while not _ready(port):
                if p.poll() is not None or time.monotonic()>=deadline:
                    raise RuntimeError("Guarded engine failed: "+str(log))
                time.sleep(1)
            yield "apc-on",f"http://127.0.0.1:{port}",probe,flags
        finally:
            if p.poll() is None:
                p.terminate()
                try:
                    p.wait(timeout=25)
                except subprocess.TimeoutExpired:
                    os.killpg(p.pid,signal.SIGKILL)
                    p.wait()


def run(root):
    p=json.loads((root/"frozen/protocol.json").read_bytes())
    require(p["design"]["phase"]=="protection" and p["guard_sources"]==inputs()
            and p["jobs"]==study6.schedule(p["design"])
            and p["sources"]==study6.inputs("protection"),"guard protocol drift")
    plans=load(root/"frozen/qwen.json.gz")
    # Install only in this CLI process and restore on every exit. The normal
    # launch, bracket, capture timing and metrics remain identical.
    original=engine6.server
    try:
        for key,job in p["jobs"].items():
            dest=root/key
            offset,i,done=study6.remaining(job,dest)
            if done:
                continue
            order=engine6.bracket("qwen",[x for g in job["groups"][offset:] for x in g])
            @contextmanager
            def controlled(*args):
                nonlocal switch
                with server(*args) as conn:
                    switch=conn[2].with_name("protect")
                    yield conn
            def policy(arm,*args):
                if arm.startswith("keep_"):
                    switch.touch()
                elif switch.exists():
                    switch.unlink()
                return factory(arm,*args)
            switch=None
            engine6.server=controlled
            engine6.launch(p,plans,job,dest/f"attempt-{i:03d}",order,policy)
    finally:
        engine6.server=original


def freeze(cfg,root):
    from .bench import json_file
    study6.freeze(cfg,root/"frozen")
    path=root/"frozen/protocol.json"
    p=json.loads(path.read_bytes())
    p["guard_sources"]=inputs()
    json_file(path,p)
    print("GUARD FROZEN",digest(p),flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root",type=Path)
    cli.add_argument("--freeze",type=Path)
    args=cli.parse_args()
    if args.freeze:
        freeze(args.freeze,args.root)
    else:
        run(args.root)
