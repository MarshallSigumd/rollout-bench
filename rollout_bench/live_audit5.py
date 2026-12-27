"""Rebuild the fifth-round live samples from an independently audited step log.

Use the unfiltered progress maps returned by LiveReader.read_by_seed(), with
the engine preemption counter rebased to the start of the window. The client
may read a publication more than once. A read can also precede the first
scheduled step or return None if the writer was busy. The publisher timestamp,
not the later client read time, determines the corresponding engine event.
"""

from __future__ import annotations

from bisect import bisect_right
from math import isfinite


def _check(ok, reason):
    if not ok:
        raise ValueError("Invalid scheduler feedback: " + reason)


def _progress(sample):
    raw = sample.get("progress")
    _check(isinstance(raw, dict), "missing progress map")
    result = {}
    for key, count in raw.items():
        if isinstance(key, str):
            _check(key.isascii() and key.isdecimal() and str(int(key)) == key,
                   "noncanonical seed")
            key = int(key)
        _check(type(key) is int and key >= 0 and key not in result and
               type(count) is int and count >= 0, "invalid seed or generated count")
        result[key] = count
    return result


def audit_live(samples, steps, done):
    """Check samples against one drained window from round3_stats.read_records.

    Single-GPU synchronous vLLM 0.12.0, no speculation. Output updates follow
    tasks in scheduler order. An individual release is published immediately,
    so only earlier tasks in that same step have committed their new output.
    """
    _check(steps and done, "missing independently verified step records")
    by_seed = {r["seed"]: r for r in done}
    stamps = sorted(r["ns"] for r in (*steps, *done))
    _check(len(stamps) == len(set(stamps)), "ambiguous engine timestamps")
    counts = dict(samples=0, missing=0, initial=0, scheduled=0, released=0,
                  distinct=0, age_ms_max=None, busy_age_ms_max=None, used_peak=0)
    published = {}
    previous_ns = -1
    for s in samples:
        counts["samples"] += 1
        if s is None:
            counts["missing"] += 1
            continue
        _check(isinstance(s, dict) and all(type(s.get(k)) is int and s[k] >= 0
                                         for k in ("ns", "step", "used", "preemptions")),
               "missing or negative counters")
        ns = s["ns"]
        _check(ns >= previous_ns, "nonmonotonic publication time")
        previous_ns = ns
        phase = s.get("phase")
        age = s.get("age_ms")
        _check(type(age) in (float, int) and isfinite(age) and age >= 0, "invalid age")
        progress = _progress(s)
        pos = bisect_right(stamps, ns) - 1
        if pos < 0:
            # A salt is changed only after the previous window has drained.
            _check(phase in ("idle", "released") and s["step"] == steps[0]["step"] - 1
                   and not s["used"] and not s["preemptions"] and not progress,
                   "prior window not drained")
            counts["initial"] += 1
        else:
            _check(phase in ("scheduled", "released"), "unknown sample phase")
            counts[phase] += 1
        snapshot = (ns, s["step"], phase, s["used"], s["preemptions"], progress)
        event = None if pos < 0 else stamps[pos]
        _check(published.setdefault(event, snapshot) == snapshot,
               "multiple publications for one engine event")
        counts["age_ms_max"] = max(counts["age_ms_max"] or 0, age)
        if progress:
            counts["busy_age_ms_max"] = max(counts["busy_age_ms_max"] or 0, age)
        counts["used_peak"] = max(counts["used_peak"], s["used"])
    counts["distinct"] = len(published)
    published.pop(None, None)

    progress = {}
    retired = set()
    preemptions = 0

    def verify(record, phase, used, population):
        snap = published.pop(record["ns"], None)
        if snap is None:
            return
        _, iteration, when, blocks, counter, visible = snap
        _check((iteration, when) == (record["step"], phase), "phase or step mismatch")
        _check(blocks == used, "physical occupancy mismatch")
        _check(counter == preemptions, "preemption count mismatch")
        _check(len(visible) == population and progress.keys() <= visible.keys(),
               "inconsistent request population")
        for seed, generated in visible.items():
            # Newly arrived requests can wait before their first scheduled step.
            _check(seed in by_seed and seed not in retired, "unknown or completed seed")
            _check(progress.setdefault(seed, 0) == generated, "output progress mismatch")

    for row in steps:
        preemptions += row["preemptions"]
        used = row["active"]
        population = row["running"] + row["waiting"]
        for seed, _, _ in row["tasks"]:
            progress.setdefault(seed, 0)
        verify(row, "scheduled", used, population)
        for seed, start, count in row["tasks"]:
            finish = by_seed[seed]
            # A chunked prefill or a recomputation may not generate anything.
            # A final sample is returned without a forward on that token.
            end = start + count
            _check(end <= finish["prompt"] + progress[seed], "noncausal decode")
            progress[seed] = max(progress[seed], end - finish["prompt"] + 1)
            if finish["step"] == row["step"]:
                _check(progress.pop(seed) == finish["output"], "release output mismatch")
                retired.add(seed)
                used -= finish["released"]
                population -= 1
                verify(finish, "released", used, population)
    _check(not published and not progress and len(retired) == len(done), "undrained replay")
    return {"live_" + key: value for key, value in counts.items()}
