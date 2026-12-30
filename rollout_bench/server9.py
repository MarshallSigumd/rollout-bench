"""R9 synchronous single-service launcher. No scheduling of subsequent jobs."""
from __future__ import annotations

from contextlib import contextmanager
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import tempfile
import time

from . import engine6
from .local import HOME, _port, _ready
from .round3_audit import require
from .study3 import ROOT

SCHEDULER = "rollout_bench.protect9.GuardedScheduler"


def flags9(args, apc):
    """Pin the R8 148-slot geometry, including the otherwise unused null slot."""
    flags = json.loads((engine6.ORIGINAL.parent / "qwen-main" /
                        "manifest.json").read_bytes())["flags"]
    require(apc == "on" and args.pool == 148 and args.kv_bytes == 149 * 196608 and
            flags[-2:] == ["--scheduler-cls", "rollout_bench.probe5.LiveScheduler"] and
            "--no-async-scheduling" in flags and "--enable-prefix-caching" in flags and
            all(flags[flags.index(k) + 1] == str(n) for k, n in
                (("--kv-cache-memory-bytes", args.kv_bytes), ("--block-size", 16),
                 ("--max-model-len", 2048), ("--max-num-seqs", 16),
                 ("--max-num-batched-tokens", 2048))), "R9 engine geometry")
    flags[-1] = SCHEDULER
    return flags


@contextmanager
def server(args, out, apc):
    flags = flags9(args, apc)
    port = _port()
    log = out / "apc-on.log"
    cmd = [sys.executable, "-m", "rollout_bench.guard", str(os.getpid()), str(HOME),
           str(args.gpu), "--model", str(args.model_dir), "--served-model-name",
           args.model_dir.name, "--host", "127.0.0.1", "--port", str(port), *flags]
    with tempfile.TemporaryDirectory(prefix="rollout-9-") as temp, log.open("wb") as stream:
        probe = Path(temp) / "scheduler.jsonl"
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=args.gpu, VLLM_NO_USAGE_STATS="1",
                   DO_NOT_TRACK="1", HF_HUB_OFFLINE="1", OMP_NUM_THREADS="2",
                   VLLM_USE_V1="1", TOKENIZERS_PARALLELISM="false",
                   ROLLOUT_SCHED_LOG=str(probe),
                   ROLLOUT_STEP_LOG=str(probe.with_name("steps.jsonl")),
                   ROLLOUT_LIVE_FILE=str(probe.with_name("live.bin")),
                   PYTHONPATH=str(ROOT), PYTHONDONTWRITEBYTECODE="1")
        env.pop("VLLM_API_KEY", None)
        record = dict(start_ns=time.perf_counter_ns(), ppid=os.getpid(), scheduler=SCHEDULER)

        def record_service(**changes):
            record.update(changes)
            tmp = out / "server9.json.tmp"
            tmp.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
            os.replace(tmp, out / "server9.json")

        p = subprocess.Popen(cmd, stdout=stream, stderr=subprocess.STDOUT, env=env,
                             start_new_session=True)
        try:
            args.server_pid = p.pid
            record_service(pid=p.pid)
            deadline = time.monotonic() + args.startup_timeout
            while not _ready(port):
                if p.poll() is not None or time.monotonic() >= deadline:
                    raise RuntimeError("R9 engine failed: " + str(log))
                time.sleep(1)
            require(p.poll() is None and probe.is_file() and
                    probe.with_name("live.bin").is_file(), "R9 observer unavailable")
            record_service(ready_ns=time.perf_counter_ns())
            yield "apc-on", f"http://127.0.0.1:{port}", probe, flags
            require(p.poll() is None, "R9 engine exited before controlled shutdown")
        finally:
            failed = sys.exc_info()[0] is not None or p.poll() is not None
            if p.poll() is None:
                p.terminate()
                try:
                    p.wait(timeout=25)
                except subprocess.TimeoutExpired:
                    os.killpg(p.pid, signal.SIGKILL)
                    p.wait()
            record_service(exit_ns=time.perf_counter_ns(), returncode=p.returncode)
            if failed:
                # Local troubleshooting only. Keep this directory out of export.
                fault = out / "fault"
                fault.mkdir(exist_ok=True)
                for name in ("scheduler.jsonl", "steps.jsonl", "config9.json", "live.bin"):
                    path = probe.with_name(name)
                    if path.is_file():
                        shutil.copyfile(path, fault / name)
