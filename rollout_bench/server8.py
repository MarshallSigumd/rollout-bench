"""Original guards. Only the actual configured physical pool may vary."""
from __future__ import annotations

from contextlib import contextmanager
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import time

from . import engine6
from .local import HOME, _port, _ready
from .round3_audit import require
from .study3 import ROOT


@contextmanager
def server(args,out,apc):
    port=_port()
    log=out/"apc-on.log"
    base=json.loads((engine6.ORIGINAL.parent/"qwen-main"/"manifest.json").read_bytes())
    flags=base["flags"]
    require(apc=="on" and args.pool in (148,152) and args.kv_bytes==(args.pool+1)*196608 and
            flags[-1]=="rollout_bench.probe5.LiveScheduler","guard engine geometry")
    flags[flags.index("--kv-cache-memory-bytes")+1]=str(args.kv_bytes)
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
