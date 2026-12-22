"""Sample a dedicated vLLM endpoint and, optionally, one local NVIDIA device.

The sample rows contain cumulative counters. Summary counters are *window*
deltas. Fractions are in [0, 1], device utilization in percent and memory in
MiB. Missing data is None. vLLM 0.11/0.12 V1 do not report recomputed token
counts. Newer prompt_tokens_recomputed refers to the cached last token, not
the full cost of preemption. See vllm/v1/metrics/{loggers,stats}.py.
"""

from __future__ import annotations

import math
import re
import subprocess
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from http.client import HTTPException
from statistics import fmean


_GAUGES = {
    "kv_cache_usage_perc": "kv_usage",
    "num_requests_running": "running",
    "num_requests_waiting": "waiting",
}
_PHASES = ("queue", "prefill", "decode")
_COUNTERS = {
    "prefix_cache_hits_total": "prefix_hits_tokens",
    "prefix_cache_queries_total": "prefix_queries_tokens",
    "num_preemptions_total": "preemptions",
    "prompt_tokens_total": "prompt_tokens",
    "generation_tokens_total": "generation_tokens",
    "prompt_tokens_cached_total": "prompt_tokens_cached",
    "prompt_tokens_recomputed_total": "prompt_tokens_recomputed",
    "prompt_tokens_by_source_total": "prompt_tokens_local_compute",
    "request_prefill_kv_computed_tokens_sum": "prefill_kv_computed_tokens",
    **{
        f"request_{phase}_time_seconds_{suffix}": f"{phase}_s_{suffix}"
        for phase in _PHASES for suffix in ("count", "sum")
    },
}
_GPU_FIELDS = ("gpu_memory_used_mib", "gpu_memory_total_mib", "gpu_util_pct")
_CONFIG = {
    "enable_prefix_caching": "prefix_caching_enabled",
    "block_size": "kv_block_tokens",
    "num_gpu_blocks": "kv_blocks_per_engine",
    "kv_cache_memory_bytes": "kv_budget_bytes",
}
_LINE = re.compile(r'^vllm:(\w+)(?:\{((?:[^"}]|"(?:\\.|[^"\\])*")*)\})?\s+(\S+)')
_LABEL = re.compile(r'(\w+)\s*=\s*"((?:\\.|[^"\\])*)"')
_Series = dict[tuple, float]
_Snapshot = dict[str, _Series]


def _parse(body: str) -> _Snapshot:
    """Keep label sets until after reset detection. Ignore buckets and exemplars."""
    result: _Snapshot = {}
    for line in body.splitlines():
        if not (match := _LINE.match(line)):
            continue
        name, raw, value = match.groups()
        if name not in _GAUGES and name not in _COUNTERS and name != "cache_config_info":
            continue
        labels = tuple(sorted(_LABEL.findall(raw or "")))
        if name == "prompt_tokens_by_source_total" and ("source", "local_compute") not in labels:
            continue
        try:
            number = float(value)
        except ValueError:
            continue
        if math.isfinite(number) and number >= 0:
            result.setdefault(name, {})[labels] = number
    return result


def _cache_config(snapshot: _Snapshot) -> dict:
    result = {}
    for label, field in _CONFIG.items():
        values = {dict(key).get(label) for key in snapshot.get("cache_config_info", {})}
        value = values.pop() if len(values) == 1 else None
        if label == "enable_prefix_caching":
            result[field] = {"true": True, "false": False}.get(str(value).lower())
        else:
            result[field] = int(value) if value and value.isdecimal() else None
    return result


def _row(snapshot: _Snapshot) -> dict:
    row = {}
    for name, key in _GAUGES.items():
        values = snapshot.get(name, {}).values()
        if key == "kv_usage":
            row[key] = fmean(values) if values else None
            row["kv_usage_max"] = max(values, default=None)
        else:
            row[key] = sum(values) if values else None
    for name in _COUNTERS:
        key = "prompt_tokens_local_compute_total" if name == "prompt_tokens_by_source_total" else name
        row[key] = sum(snapshot[name].values()) if name in snapshot else None
    return row


def _delta(snapshots: list[_Snapshot], name: str, warnings: set[str]) -> float | None:
    first, last = snapshots[0].get(name), snapshots[-1].get(name)
    if not first or not last:
        if any(name in snap for snap in snapshots):
            warnings.add(f"{name}: missing initial or final reading")
        return None
    previous = first
    for snap in snapshots[1:]:
        current = snap.get(name)
        if not current:  # A lost intermediate scrape need not invalidate the window.
            continue
        if current.keys() != previous.keys():
            warnings.add(f"{name}: label set changed")
            return None
        if any(value < previous[key] for key, value in current.items()):
            warnings.add(f"{name}: counter reset")
            return None
        previous = current
    return sum(last[key] - value for key, value in first.items())


def _summarize(rows: list[dict], snapshots: list[_Snapshot], warnings: set[str]) -> dict:
    summary = {"sample_count": len(rows), **_cache_config(snapshots[0])}
    for key in (*_GAUGES.values(), *_GPU_FIELDS):
        values = [row[key] for row in rows if row[key] is not None]
        summary[key + "_mean"] = fmean(values) if values else None
        peak_key = "kv_usage_max" if key == "kv_usage" else key
        summary[key + "_peak"] = max(
            (row[peak_key] for row in rows if row[peak_key] is not None), default=None
        )
    for name, key in _COUNTERS.items():
        summary[key] = _delta(snapshots, name, warnings)
    for phase in _PHASES:
        total, count = summary[f"{phase}_s_sum"], summary[f"{phase}_s_count"]
        summary[f"{phase}_ms_mean"] = 1000 * total / count if count and total is not None else None
    hits, queries = summary["prefix_hits_tokens"], summary["prefix_queries_tokens"]
    summary["prefix_hit_rate"] = None
    if hits is not None and queries is not None:
        hit_series = snapshots[0]["prefix_cache_hits_total"]
        query_series = snapshots[0]["prefix_cache_queries_total"]
        if hit_series.keys() != query_series.keys():
            warnings.add("prefix cache hits and queries have different labels")
        elif hits > queries:
            warnings.add("prefix cache hits exceed queries")
        elif queries:
            summary["prefix_hit_rate"] = hits / queries
    if any(snapshots):
        if len(rows) == 2:
            warnings.add("only endpoint samples; transient peaks may be missed")
        for key in ("kv_usage_peak", "prefix_hits_tokens", "prefix_queries_tokens", "preemptions"):
            if summary[key] is None:
                warnings.add(f"{key}: unavailable")
    summary["warnings"] = sorted(warnings)
    return summary


def cache_accounting(row: dict) -> dict:
    """A waiting request can be looked up more than once before allocation.

    In vLLM 0.12, lookups increment counters before allocate_slots(), but
    request.num_cached_tokens is set only after the first allocation succeeds.
    """
    inputs, cached = row["input_tokens"], row.get("client_cached_tokens")
    hits, queries = row.get("prefix_hits_tokens"), row.get("prefix_queries_tokens")
    if cached is not None and not 0 <= cached <= inputs:
        raise ValueError("invalid request-level cached token count")
    extra = None
    if None not in (cached, hits, queries):
        if queries == 0 and hits == cached == 0 and not row.get("prefix_caching_enabled"):
            pass
        elif not (0 <= hits - cached <= queries - inputs):
            raise ValueError("lookup counts cannot cover the successful request hits and misses")
        else:
            extra = queries - inputs
    return {"request_reuse_rate": cached / inputs if cached is not None and inputs else None,
            "extra_lookup_tokens": extra}


def _read_gpu(gpu: str) -> dict:
    output = subprocess.run(
        ["nvidia-smi", f"--id={gpu}", "--query-gpu=memory.used,memory.total,utilization.gpu",
         "--format=csv,noheader,nounits"],
        timeout=2, capture_output=True, text=True, check=True,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    ).stdout
    values = output.strip().split(",")
    if len(values) != 3:
        raise ValueError("expected one NVIDIA device")
    return {key: float(value) if value.strip().isdecimal() else None
            for key, value in zip(_GPU_FIELDS, values)}


class Monitor:
    """Call start before issuing requests and stop once all streams have ended."""

    def __init__(self, metrics_url: str | None, interval: float = 0.25,
                 gpu: str | None = "0", api_key: str | None = None):
        if not math.isfinite(interval) or interval <= 0:
            raise ValueError("interval must be finite and positive")
        self.interval = interval
        self.gpu = gpu
        self._request = urllib.request.Request(metrics_url) if metrics_url else None
        self._open = urllib.request.urlopen
        if metrics_url and urllib.parse.urlsplit(metrics_url).hostname in {"localhost", "127.0.0.1", "::1"}:
            self._open = urllib.request.build_opener(urllib.request.ProxyHandler({})).open
        if self._request and api_key:
            self._request.add_unredirected_header("Authorization", f"Bearer {api_key}")
        self._rows: list[dict] = []
        self._snapshots: list[_Snapshot] = []
        self._warnings: set[str] = set()
        self._done = threading.Event()
        self._worker = threading.Thread(target=self._run, name="rollout-telemetry", daemon=True)

    def _sample(self) -> None:
        snapshot = {}
        elapsed = time.monotonic() - self._start if self._rows else 0.0
        if self._request:
            try:
                with self._open(self._request, timeout=2) as response:
                    snapshot = _parse(response.read().decode("utf-8"))
                if not snapshot:
                    self._warnings.add("no recognized vLLM metrics")
            except urllib.error.HTTPError as exc:
                self._warnings.add(f"metrics HTTP {exc.code}")
                exc.close()
            except (OSError, HTTPException, ValueError) as exc:
                self._warnings.add(f"metrics unavailable: {type(exc).__name__}")
        row = {"elapsed_s": elapsed, **_row(snapshot), **dict.fromkeys(_GPU_FIELDS)}
        if self.gpu is not None:
            try:
                gpu_values = _read_gpu(self.gpu)
                row.update(gpu_values)
                if None in gpu_values.values():
                    self._warnings.add("some nvidia-smi fields unavailable")
            except (OSError, subprocess.SubprocessError, ValueError) as exc:
                self._warnings.add(f"nvidia-smi unavailable: {type(exc).__name__}")
                if isinstance(exc, FileNotFoundError):
                    self.gpu = None
        self._rows.append(row)
        self._snapshots.append(snapshot)

    def _run(self) -> None:
        deadline = time.monotonic() + self.interval
        while not self._done.wait(max(0.0, deadline - time.monotonic())):
            self._sample()
            deadline = max(deadline + self.interval, time.monotonic())

    def start(self) -> None:
        if self._worker.ident is not None:
            raise RuntimeError("use a fresh Monitor for each window")
        self._sample()
        self._start = time.monotonic()
        self._worker.start()

    def cache_config(self) -> dict:
        """Use the engine's actual block geometry, including any rounding."""
        if not self._snapshots or len(self._snapshots[0].get("cache_config_info", {})) != 1:
            raise ValueError("KV admission requires one dedicated vLLM engine with /metrics")
        config = _cache_config(self._snapshots[0])
        if (not config["kv_block_tokens"] or (config["kv_blocks_per_engine"] or 0) < 2
                or config["prefix_caching_enabled"] is None):
            raise ValueError("Missing engine block count, block size or APC state")
        return config

    def stop(self) -> tuple[list[dict], dict]:
        if self._worker.ident is None or self._done.is_set():
            raise RuntimeError("Monitor is not running")
        self._done.set()
        self._worker.join()
        self._sample()
        return self._rows, _summarize(self._rows, self._snapshots, self._warnings)
