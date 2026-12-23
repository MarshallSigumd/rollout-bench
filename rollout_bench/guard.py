"""Linux guard for a temporary, single-GPU RolloutBench vLLM child."""

import os
import signal
import sys
from pathlib import Path


def lock_device(home: Path, gpu: str):
    import fcntl
    from urllib.parse import quote

    handle = (home / f"device-{quote(gpu, safe='')}.lock").open("a")
    try:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        handle.close()
        raise SystemExit(f"RolloutBench is already running on GPU {gpu}. Wait for it to finish.")
    return handle


def watch_parent(parent_pid: int):
    # Inherited across exec. Also catch a parent that died before prctl.
    import ctypes

    libc = ctypes.CDLL(None, use_errno=True)
    pr_set_pdeathsig = 1
    if libc.prctl(pr_set_pdeathsig, signal.SIGTERM, 0, 0, 0) != 0:
        raise OSError(ctypes.get_errno(), "cannot arm server shutdown")
    if os.getppid() != parent_pid:
        raise SystemExit("RolloutBench parent already exited")


if __name__ == "__main__":
    watch_parent(int(sys.argv[1]))
    with lock_device(Path(sys.argv[2]), sys.argv[3]) as lock:
        os.set_inheritable(lock.fileno(), True)
        os.execv(sys.executable, [sys.executable, "-m", "vllm.entrypoints.openai.api_server", *sys.argv[4:]])
