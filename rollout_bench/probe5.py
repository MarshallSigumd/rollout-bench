"""Round 5 single-writer, read-only scheduler feedback for synchronous vLLM.

Use a fresh path in a private local temporary directory per engine. The
64 KiB mapping is independent of the append-only step and completion logs.
An absent, updating, oversized or invalid snapshot yields None. Consumers
are responsible for their staleness cutoff and per-window preemption delta.
"""

from __future__ import annotations

import json
import mmap
import os
import struct
from time import perf_counter_ns
from zlib import crc32


_SIZE = 64 * 1024
_HEADER = struct.Struct("<4sQII")  # format, publication epoch, length, CRC32
_MAGIC = b"KV05"
_BLANK = bytes(_HEADER.size)


class _Publisher:
    def __init__(self, path):
        with open(path, "w+b") as f:
            f.truncate(_SIZE)
            self._mem = mmap.mmap(f.fileno(), _SIZE, access=mmap.ACCESS_WRITE)

    def publish(self, step, phase, used, preemptions, requests):
        ns = perf_counter_ns()
        # num_computed_tokens includes prefill and can fall to zero during
        # replay. Only num_output_tokens is confirmed sampling progress.
        records = [(key, req.sampling_params.seed, req.num_output_tokens)
                   for key, req in requests.items()]
        data = json.dumps((step, phase, used, preemptions, records),
                          separators=(",", ":")).encode("ascii")
        mem = self._mem
        mem[:_HEADER.size] = _BLANK
        if len(data) <= _SIZE - _HEADER.size:
            mem[_HEADER.size:_HEADER.size + len(data)] = data
            mem[:_HEADER.size] = _HEADER.pack(_MAGIC, ns, len(data), crc32(data))

    def close(self):
        self._mem[:_HEADER.size] = _BLANK
        self._mem.close()


class LiveReader:
    """Read the latest coherent scheduler sample, without importing vLLM."""

    def __init__(self, path):
        self.path = path
        self._mem = None

    def read(self):
        """Map engine request IDs to generated counts and sampling seeds."""
        if self._mem is None:
            try:
                with open(self.path, "rb") as f:
                    if os.fstat(f.fileno()).st_size != _SIZE:
                        return None
                    self._mem = mmap.mmap(f.fileno(), _SIZE, access=mmap.ACCESS_READ)
            except OSError:
                return None
        mem = self._mem
        for _ in range(3):
            header = mem[:_HEADER.size]
            magic, ns, size, check = _HEADER.unpack(header)
            if magic != _MAGIC or not 0 < size <= _SIZE - _HEADER.size:
                continue
            data = mem[_HEADER.size:_HEADER.size + size]
            if header != mem[:_HEADER.size] or crc32(data) != check:
                continue
            try:
                step, phase, used, preemptions, records = json.loads(data)
                progress = {key: count for key, _, count in records}
                seeds = {key: seed for key, seed, _ in records}
                if (phase not in ("idle", "scheduled", "released")
                        or len(progress) != len(records)
                        or not all(isinstance(key, str) for key in progress)
                        or not all(type(n) is int and n >= 0 for n in
                                   (step, used, preemptions, *progress.values()))):
                    return None
            except (ValueError, TypeError):
                return None
            age = perf_counter_ns() - ns
            if age < 0:
                return None
            return dict(ns=ns, step=step, phase=phase, used=used,
                        preemptions=preemptions, age_ms=age/1e6,
                        progress=progress, seeds=seeds)
        return None

    def read_by_seed(self):
        """Join to the benchmark's per-turn seed instead of random server IDs."""
        sample = self.read()
        if sample is None:
            return None
        seeds = sample.pop("seeds")
        if not all(type(s) is int for s in seeds.values()):
            return None
        progress = {seeds[key]: n for key, n in sample["progress"].items()}
        if len(progress) != len(seeds):
            return None
        sample["progress"] = progress
        return sample

    def close(self):
        if self._mem is not None:
            self._mem.close()
            self._mem = None


class _LiveHooks:
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._live = _Publisher(os.environ["ROLLOUT_LIVE_FILE"])
        self._live_preemptions = 0
        self._publish("idle")

    def _publish(self, phase):
        used = self._blocks - 1 - self._pool.get_num_free_blocks()
        self._live.publish(self._iteration, phase, used, self._live_preemptions,
                           self.requests)

    def _update_after_schedule(self, scheduler_output):
        # StepScheduler rolls these counters into its trace then clears them.
        count = len(self._preempted)
        result = super()._update_after_schedule(scheduler_output)
        if count or scheduler_output.num_scheduled_tokens:
            self._live_preemptions += count
            self._publish("scheduled")
        return result

    def _free_request(self, request):
        result = super()._free_request(request)
        self._publish("released")
        return result

    def shutdown(self):
        self._live.close()
        return super().shutdown()


def __getattr__(name):
    if name != "LiveScheduler":
        raise AttributeError(name)
    from .round4_probe import BlockScheduler

    class LiveScheduler(_LiveHooks, BlockScheduler):
        """Add a live snapshot without changing vLLM admission or allocation."""

    LiveScheduler.__qualname__ = name
    globals()[name] = LiveScheduler
    return LiveScheduler
