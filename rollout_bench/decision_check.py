"""Offline replay of bounded client admission, including overlapping tool waits."""

from __future__ import annotations

import heapq
import math

from .study3 import POLICIES, packed, scenario, states_for


def _require(condition, message):
    if not condition:
        raise ValueError("Admission replay: " + message)


def _number(time_s):
    _require(type(time_s) in (float, int) and math.isfinite(time_s), "invalid time")
    return time_s


def _index(records, expected):
    result = {(r["trajectory"], r["turn"]): r for r in records}
    _require(len(result) == len(records) and result.keys() == expected,
             "duplicate, missing or unexpected request/turn")
    return result


def _replay(plan, case, repeat, strategy, pool, apc, raw):
    spec = scenario(case)
    _require(raw["strategy"] == strategy and raw["repeat"] == repeat and apc in ("on", "off"),
             "wrong experiment arm")
    timed = strategy not in POLICIES
    if timed:
        from .study4 import policy4
        policy = policy4(strategy, pool, apc, spec, overlap=raw.get("overlap", False))
    else:
        cls = POLICIES[strategy]
        policy = cls(pool, 16, apc == "on") if cls else None
    ready = states_for(plan, repeat)
    expected = {(s.trajectory.id, t) for s in ready for t in range(1, spec.turns + 1)}
    _require(len(expected) == len(plan) * spec.turns and
             len(plan) == spec.groups * spec.samples_per_prompt, "invalid plan size")
    calls, tokens = (_index(raw[k], expected) for k in ("requests", "tokens"))
    zero = _number(raw["trace"]["zero"])
    prior = round(zero * 1e9)
    # Converting perf_counter float seconds to ns can round by a few ns.
    tolerance = 100
    active, sleeping, issued = {}, [], set()
    must_retain = deferred = False
    for decision in raw["trace"]["decisions"]:
        when, cost, waiting = (decision[k] for k in ("ns", "cost_ns", "waiting"))
        _require(all(type(v) is int for v in (when, cost, waiting)) and cost >= 0 and
                 prior <= when - cost + tolerance and waiting > 0, "decision timing or queue size")
        live = decision["active"]
        keep = set(live)
        _require(live == [k for k in active if k in keep] and len(live) < spec.concurrency,
                 "unknown, duplicate, reordered or over-capacity active request")
        _require(not must_retain or len(live) == len(active), "early release while issuing")
        departed = len(active) - len(live)
        # Futures that ended may still be in the active map until the next wait().
        # Remove exactly the observed departures, but never before completion.
        floor_ns = prior
        for key in [k for k in active if k not in keep]:
            s = active.pop(key)
            tag = (key, s.turn)
            end = zero + calls[tag]["end_s"]
            floor_ns = max(floor_ns, round(end * 1e9))
            if s.turn < spec.turns:
                output = tokens[tag]["output_ids"]
                s.prompt.extend(output)
                s.history = len(s.prompt)
                observation = s.observations[s.turn - 1]
                if observation and output[-1] == observation[0]:
                    observation = observation[1:]
                s.prompt.extend(observation)
                s.turn += 1
                s.ready = end + spec.tool_wait_ms / 1000
                heapq.heappush(sleeping, (s.ready, key, s))
        _require(floor_ns <= when - cost + tolerance, "released before completion")

        # dispatch samples its wake-up clock before it timestamps choose().
        # Use waiting to locate the cut in deadline order. A timer that expired
        # between these two clock reads can legally wake on either decision.
        woke = waiting - len(ready)
        _require(0 <= woke <= len(sleeping), "impossible waiting count")
        _require(not deferred or departed or woke, "repeated deferral without an event")
        for _ in range(woke):
            deadline, _, s = heapq.heappop(sleeping)
            _require(round(deadline * 1e9) <= when - cost + tolerance, "premature tool wake-up")
            ready.append(s)
        if woke:
            ready.sort(key=lambda state: (state.turn == 1, state.ready))
        if sleeping:
            _require(round(sleeping[0][0] * 1e9) + tolerance >= floor_ns, "missed ready tool")

        if timed:
            at = _number(decision["at_s"])
            _require(floor_ns-tolerance <= round((at+zero)*1e9) <= when-cost+tolerance,
                     "adaptive clock outside decision")
            _require(all(s.ready <= at+zero+1e-8 for s in ready) and
                     (not sleeping or sleeping[0][0] >= at+zero-1e-8), "wrong visible set")
            index = policy.choose_at(ready, list(active.values()), at, len(sleeping))
            _require(packed(decision["detail"]) == packed(policy.last), "decision detail")
        else:
            index = policy.choose(ready, list(active.values())) if policy else 0
        _require(decision["index"] == index and (index is None or
                 type(decision["index"]) is int), "wrong choice or deferral")
        prior = when
        must_retain = False
        deferred = index is None
        if index is None:
            _require((active or (timed and sleeping)) and decision["chosen"] is None and decision["turn"] is None,
                     "invalid deferral")
            continue
        s = ready.pop(index)
        tr = s.trajectory
        tag = (tr.id, s.turn)
        _require((decision["chosen"], decision["turn"]) == tag and tag not in issued,
                 "wrong or duplicate trajectory")
        r = calls[tag]
        start, end = zero + _number(r["start_s"]), zero + _number(r["end_s"])
        _require(round(start * 1e9) + tolerance >= when and end >= start and
                 r["end_s"] <= raw["duration"] and not r["error"], "invalid execution interval")
        _require(abs(_number(r["client_queue_ms"]) -
                     (start - max(s.ready, zero)) * 1000) <= tolerance / 1e6,
                 "client queue time disagrees with eligibility")
        _require((r["input_tokens"], r["history_tokens"], r["budget"], r["seed"]) ==
                 (len(s.prompt), s.history, tr.budgets[s.turn - 1],
                  (tr.seed + (s.turn - 1) * 1_000_003) % 2**31),
                 "prompt, history, generation budget or seed mismatch")
        output = tokens[tag]["output_ids"]
        _require(isinstance(output, list) and len(output) == r["output_tokens"] and
                 0 < len(output) <= r["budget"] and
                 (not case["fixed"] or len(output) == r["budget"]), "incomplete generation")
        issued.add(tag)
        active[tr.id] = s
        must_retain = bool(ready) and len(active) < spec.concurrency
    _require(issued == expected and not ready and not sleeping, "unfinished admission sequence")
    _require(packed(raw["policy"]) == packed(policy.stats() if policy else {}),
             "policy counters disagree with replay")


def check_decisions(plan, case, repeat, strategy, pool, apc, raw) -> None:
    """Audit a drained window in memory without engine, model or tokenizer."""
    try:
        _replay(plan, case, repeat, strategy, pool, apc, raw)
    except (TypeError, KeyError, IndexError, AttributeError, OverflowError) as exc:
        raise ValueError(f"Malformed admission trace: {exc}") from exc
