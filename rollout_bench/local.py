"""Launch a private vLLM on WSL/Linux and release it after benchmarking."""

from __future__ import annotations

import argparse
import http.client
import importlib.metadata
import json
import os
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import time
from contextlib import contextmanager
from pathlib import Path

from .bench import finish, new_run, options, run_windows

HOME = Path(os.getenv("ROLLOUT_HOME", Path.home() / ".local/share/rollout-bench"))
MODELS = {
    "qwen": ("Qwen2.5-0.5B-Instruct", "7ae557604adf67be50417f59c2c2f167def9a775"),
    "smol": ("SmolLM2-135M-Instruct", "12fd25f77366fa6b3b4b768ec3050bf629380bac"),
}


def block_bytes(config):
    """Full-attention GQA, FP16 keys and values, 16 tokens per block."""
    dim = config["hidden_size"] // config["num_attention_heads"]
    return 2 * 2 * 16 * dim * config["num_key_value_heads"] * config["num_hidden_layers"]


def device_info(device):
    props = "name,driver_version,memory.total,memory.free"
    result = subprocess.run(
        ["nvidia-smi", "--id=" + device, "--query-gpu=" + props, "--format=csv,noheader,nounits"],
        capture_output=True, text=True, check=True, timeout=10,
    )
    return dict(zip(("gpu_name", "driver", "memory_mib", "initial_free_mib"),
                    (s.strip() for s in result.stdout.split(","))))


def _port():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def _ready(port):
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=2)
    try:
        conn.request("GET", "/health")
        return conn.getresponse().status == 200
    except (OSError, http.client.HTTPException):
        return False
    finally:
        conn.close()


@contextmanager
def server(args, out, apc):
    label = "apc-" + apc
    port = _port()
    log = out / f"{label}.log"
    flags = [
        "--dtype", "half", "--enforce-eager", "--gpu-memory-utilization", "0.45",
        "--max-model-len", "2048", "--max-num-seqs", "16", "--max-num-batched-tokens", "2048",
        "--block-size", "16", "--kv-cache-memory-bytes", str(args.kv_bytes),
        "--enable-prefix-caching" if apc == "on" else "--no-enable-prefix-caching",
        "--no-async-scheduling", "--enable-prompt-tokens-details", "--disable-uvicorn-access-log",
        "--generation-config", "vllm", "--seed", str(args.seed % 2**31),
    ]
    if getattr(args, "live5", False):
        # Only the fifth-round caller opts into live observation and larger batches.
        for field, n in zip(("--max-model-len", "--max-num-seqs", "--max-num-batched-tokens"),
                            args.shape):
            flags[flags.index(field) + 1] = str(n)
        flags.extend(["--swap-space", "0", "--scheduler-cls", "rollout_bench.probe5.LiveScheduler"])
    elif getattr(args, "round4_probe", None):
        flags.extend(["--swap-space", "0"])
        if args.round4_probe != "stock":
            cls = {"end": "rollout_bench.scheduler.MeasuredScheduler",
                   "block": "rollout_bench.round4_probe.BlockScheduler"}[args.round4_probe]
            flags.extend(["--scheduler-cls", cls])
    elif getattr(args, "step_probe", False):
        # V1 here uses recompute. Avoid reserving a nominal 4 GiB of CPU
        # swap on small WSL guests. Keep all previous suites unchanged.
        flags.extend(["--swap-space", "0", "--scheduler-cls",
                      "rollout_bench.round3_probe.StepScheduler"])
    elif not args.no_probe:
        flags.extend(["--scheduler-cls", "rollout_bench.scheduler.MeasuredScheduler"])
    cmd = [sys.executable, "-m", "rollout_bench.guard", str(os.getpid()), str(HOME), str(args.gpu),
           "--model", str(args.model_dir), "--served-model-name", args.model_dir.name,
           "--host", "127.0.0.1", "--port", str(port), *flags]
    print(f"Starting {args.model_dir.name} on GPU {args.gpu}, {label}, "
          f"KV {args.kv_bytes / 2**20:.3f} MiB. Log: {log}", flush=True)
    with tempfile.TemporaryDirectory(prefix="rollout-") as temp, log.open("wb") as stream:
        probe = Path(temp) / "scheduler.jsonl"
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=args.gpu, VLLM_NO_USAGE_STATS="1",
                   DO_NOT_TRACK="1", HF_HUB_OFFLINE="1", OMP_NUM_THREADS="2",
                   VLLM_USE_V1="1", TOKENIZERS_PARALLELISM="false", ROLLOUT_SCHED_LOG=str(probe),
                   PYTHONPATH=str(Path(__file__).resolve().parents[1]), PYTHONDONTWRITEBYTECODE="1")
        env.pop("VLLM_API_KEY", None)
        if getattr(args, "step_probe", False):
            env["ROLLOUT_STEP_LOG"] = str(probe.with_name("steps.jsonl"))
        if getattr(args, "live5", False):
            env["ROLLOUT_LIVE_FILE"] = str(probe.with_name("live.bin"))
        p = subprocess.Popen(cmd, stdout=stream, stderr=subprocess.STDOUT, env=env,
                             start_new_session=True)
        try:
            deadline = time.monotonic() + args.startup_timeout
            while not _ready(port):
                if p.poll() is not None or time.monotonic() >= deadline:
                    stream.flush()
                    tail = log.read_text(encoding="utf-8", errors="replace")[-3000:]
                    raise RuntimeError(f"vLLM startup failed, see {log}\n{tail}")
                time.sleep(1)
            yield label, f"http://127.0.0.1:{port}", (None if args.no_probe else probe), flags
        finally:
            if p.poll() is None:
                p.terminate()
                try:
                    p.wait(timeout=25)
                except subprocess.TimeoutExpired:
                    os.killpg(p.pid, signal.SIGKILL)
                    p.wait()
            if probe.is_file() and not getattr(args, "step_probe", False):
                shutil.copyfile(probe, out / f"{label}-scheduler.jsonl")


def main():
    parser = options(argparse.ArgumentParser(description="Run RolloutBench on one local GPU"))
    parser.add_argument("--gpu", default="0", help="physical GPU ID")
    parser.add_argument("--apc", choices=["on", "off", "both"], default="on")
    parser.add_argument("--model", choices=MODELS, default="qwen")
    parser.add_argument("--kv-mib", type=int, help="override KV capacity in MiB")
    parser.add_argument("--no-probe", action="store_true", help="use stock scheduler, no replay count")
    parser.add_argument("--startup-timeout", type=int, default=300)
    args = parser.parse_args()
    name, revision = MODELS[args.model]
    args.model_dir = HOME / "models" / name
    if not (args.model_dir / "model.safetensors").is_file():
        parser.error("model missing, run bash scripts/setup.sh")
    size = block_bytes(json.loads((args.model_dir / "config.json").read_text()))
    blocks = 149 if args.suite in ("pressure", "comparison", "mixed") else 512
    args.kv_bytes = size * blocks if args.kv_mib is None else args.kv_mib * 2**20
    if args.kv_bytes < 129 * size or args.startup_timeout <= 0:
        parser.error("KV must fit 2048 tokens plus a reserved block, and startup timeout must be >0")
    versions = {pkg: importlib.metadata.version(pkg) for pkg in
                ("vllm", "torch", "transformers", "nvidia-cuda-runtime-cu12")}
    if versions["vllm"] != "0.12.0" and not args.no_probe:
        parser.error("scheduler probe requires vLLM 0.12.0")
    out, meta, scenarios = new_run(args, {"mode": "local", "packages": versions,
        "model_revision": revision, "hardware": device_info(args.gpu),
        "kv_mib": args.kv_bytes / 2**20, "kv_budget_bytes": args.kv_bytes, "apc": args.apc})
    results = []
    try:
        for mode in (["off", "on"] if args.apc == "both" else [args.apc]):
            with server(args, out, mode) as (label, url, probe, flags):
                results += run_windows(args, out, meta, scenarios, label, url, details=True,
                                       gpu=args.gpu, scheduler_log=probe, server_options={"flags": flags})
            if any(row["failed_requests"] for row in results):
                break
    finally:
        status = finish(out, meta, results)
    return status


if __name__ == "__main__":
    raise SystemExit(main())
