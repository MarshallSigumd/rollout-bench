"""vLLM-independent counters and reader for the optional V1 scheduler probe."""

from __future__ import annotations

import json
from io import BytesIO
from pathlib import Path


class ReplayCounter:
    """Track only preempted requests, including interrupted chunked prefills."""

    def __init__(self):
        self.pending: dict[str, int] = {}
        self.tokens: dict[str, int] = {}

    def preempt(self, request_id: str, computed: int) -> None:
        # Another preemption may happen before the previous frontier is reached.
        self.pending[request_id] = max(self.pending.get(request_id, 0), computed)

    def schedule(self, request_id: str, start: int, count: int) -> None:
        frontier = self.pending[request_id]
        # [start, start+count) excludes prefix hits on resumption.
        overlap = max(0, min(start + count, frontier) - start)
        self.tokens[request_id] = self.tokens.get(request_id, 0) + overlap
        if start + count >= frontier:
            del self.pending[request_id]

    def finish(self, request_id: str) -> int:
        self.pending.pop(request_id, None)
        return self.tokens.pop(request_id, 0)


def read_stats(path: Path | bytes, start: int, expected_requests: int | None = None,
               end: int | None = None) -> dict:
    """Read one isolated, drained measurement window beginning at a byte offset."""
    result = dict.fromkeys((
        "scheduler_requests", "scheduler_preemptions", "preempted_requests",
        "scheduled_tokens", "rescheduled_tokens", "rescheduled_ratio",
        "rescheduled_requests", "kv_blocks_total",
        "kv_blocks_usable", "kv_block_bytes", "kv_pool_mib",
        "kv_active_blocks_peak", "kv_active_mib_peak", "kv_active_ratio_peak",
    ))
    result["scheduler_warnings"] = []
    try:
        with (BytesIO(path) if isinstance(path, bytes) else path.open("rb")) as log:
            log.seek(start)
            if end is not None and end < start:
                raise ValueError("invalid scheduler window offsets")
            data = log.read() if end is None else log.read(end - start)
            rows = [json.loads(line) for line in data.splitlines()]
        result["scheduler_requests"] = len(rows)
        if not rows:
            raise ValueError("empty scheduler window")
        if expected_requests is not None and len(rows) != expected_requests:
            raise ValueError(f"{len(rows)} scheduler records for {expected_requests} requests")
        blocks = rows[0]["blocks_total"]
        size = rows[0]["block_bytes"]
        seen = set()
        for row in rows:
            fields = ("blocks_total", "block_bytes", "active_peak",
                      "preemptions", "replayed", "scheduled_delta")
            if any(type(row[k]) is not int or row[k] < 0 for k in fields):
                raise ValueError("invalid scheduler counters")
            if (row["blocks_total"], row["block_bytes"]) != (blocks, size):
                raise ValueError("KV pool geometry changed during the measurement")
            if size == 0 or not 0 < row["active_peak"] < blocks:
                raise ValueError("invalid KV pool size or peak")
            if row["replayed"] and not row["preemptions"]:
                raise ValueError("replay without a preemption")
            if row["id"] in seen or row["status"] not in (
                "FINISHED_STOPPED", "FINISHED_LENGTH_CAPPED"
            ):
                raise ValueError("duplicate or unsuccessful scheduler request")
            seen.add(row["id"])
        scheduled = sum(row["scheduled_delta"] for row in rows)
        replayed = sum(row["replayed"] for row in rows)
        if not scheduled or replayed > scheduled:
            raise ValueError("invalid scheduler token totals")
    except (OSError, KeyError, TypeError, ValueError) as exc:
        result["scheduler_warnings"].append(f"Scheduler statistics unavailable: {exc}")
        return result

    # vLLM reserves a null block that is never available to requests.
    peak = max(row["active_peak"] for row in rows)
    result.update(
        scheduler_preemptions=sum(row["preemptions"] for row in rows),
        preempted_requests=sum(row["preemptions"] > 0 for row in rows),
        scheduled_tokens=scheduled,
        rescheduled_tokens=replayed,
        rescheduled_ratio=replayed / scheduled,
        rescheduled_requests=sum(row["replayed"] > 0 for row in rows),
        kv_blocks_total=blocks,
        kv_blocks_usable=blocks - 1,
        kv_block_bytes=size,
        kv_pool_mib=blocks * size / 2**20,
        kv_active_blocks_peak=peak,
        kv_active_mib_peak=peak * size / 2**20,
        kv_active_ratio_peak=peak / (blocks - 1),
    )
    return result
