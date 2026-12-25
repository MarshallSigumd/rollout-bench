"""Round 3 observer counters and offline step-log audit. No vLLM dependency.

One input file represents one fully drained window with a fresh cache salt.
Position intervals are half-open. Each request has a unique integer sampling
seed so the exact scheduler timeline can be joined to the client timeline.
"""

from __future__ import annotations

import json
from pathlib import Path


class BlockTrace:
    """Observe the local block pool instance, preserving arguments and returns.

    `evicted` counts only successful hash removals during allocation. In a
    fresh-salt experiment `evicted_same` excludes cold blocks from other
    windows. A cache reset and a release to the free queue are separate events.
    The touch hook distinguishes sharing live blocks from reclaiming idle ones.
    """

    def __init__(self, pool):
        self._pool = pool
        self._evict = pool._maybe_evict_cached_block
        self._touch = pool.touch
        self._allocate = pool.get_new_blocks
        pool._maybe_evict_cached_block = self._observe_evict
        pool.touch = self._observe_touch
        pool.get_new_blocks = self._observe_allocate
        self.reset()
        self._clear_step()

    def detach(self):
        self._pool._maybe_evict_cached_block = self._evict
        self._pool.touch = self._touch
        self._pool.get_new_blocks = self._allocate

    def reset(self):
        self._salt = None
        self._ids = set()
        self._mixed = False

    def observe_salt(self, salt, busy):
        if salt != self._salt:
            self._ids.clear()
            self._mixed = busy
            self._salt = salt

    def _clear_step(self):
        self._allocated = self._evicted = self._same = self._live = self._idle = 0

    def _observe_evict(self, block):
        removed = self._evict(block)
        if removed:
            self._evicted += 1
            self._same += block.block_id in self._ids
        self._ids.add(block.block_id)
        return removed

    def _observe_touch(self, blocks):
        # vLLM 0.12.0 full attention with one KV group. touch() also runs in
        # decode with an empty block sequence, so keep the common path cheap.
        if blocks and blocks[0]:
            idle = sum(b.ref_cnt == 0 for b in blocks[0])
            self._idle += idle
            self._live += len(blocks[0]) - idle
        return self._touch(blocks)

    def _observe_allocate(self, num_blocks):
        result = self._allocate(num_blocks)
        self._allocated += len(result)
        return result

    def take(self):
        fields = dict(allocated=self._allocated, evicted=self._evicted,
                      evicted_same=self._same if self._salt and not self._mixed else None,
                      hits_live=self._live, hits_idle=self._idle)
        self._clear_step()
        return fields


class Positions:
    """Count scheduled input positions before vLLM advances each request."""

    def __init__(self, seed, prompt):
        self.seed, self.prompt = seed, prompt
        self.prefill = self.decode = self.replay = self.replay_prefill = 0
        self.resume_cached = self.resume_gain = 0
        self.frontier = 0
        self.resuming = False

    def preempt(self, computed):
        self.frontier = max(self.frontier, computed)
        self.resuming = True

    def schedule(self, start, count):
        if self.resuming:
            # A chunked prefill can resume even farther along if another
            # request has since cached a longer prefix of the same prompt.
            self.resume_cached += start
            self.resume_gain += max(0, start - self.frontier)
            self.resuming = False
        prefill = min(count, max(0, self.prompt - start))
        replay = min(count, max(0, self.frontier - start))
        replay_prefill = min(prefill, replay)
        self.prefill += prefill
        self.decode += count - prefill
        self.replay += replay
        self.replay_prefill += replay_prefill
        return prefill, replay, replay_prefill


def _check(test, reason):
    if not test:
        raise ValueError("Invalid step trace: " + reason)


def _counts(row, fields):
    _check(all(type(row[k]) is int and row[k] >= 0 for k in fields.split()),
           "non-integer or negative counter")


def _audit(rows):
    steps = [r for r in rows if r["event"] == "step"]
    done = [r for r in rows if r["event"] == "done"]
    _check(steps and done, "empty or incomplete window")
    usable = steps[0]["usable"]
    by_seed = {r["seed"]: r for r in done}
    _check(len(by_seed) == len(done) == len({r["id"] for r in done}),
           "duplicate request ID or seed")
    for r in done:
        _counts(r, "seed prompt budget output cached resume_cached resume_gain prefill "
                   "decode replay replay_prefill preemptions released")
        _check(r["status"] in ("FINISHED_LENGTH_CAPPED", "FINISHED_STOPPED")
               and 0 < r["output"] <= r["budget"] and r["cached"] < r["prompt"],
               "unsuccessful request or impossible usage")

    # Independently replay every interval and reconcile both the physical
    # block balance and the logical request token counts on each step.
    positions, paused, closed = {}, set(), set()
    active = ns = 0
    index = steps[0]["step"] - 1
    for row in rows:
        _counts(row, "ns step")
        _check(row["ns"] >= ns, "clock moved backwards")
        ns = row["ns"]
        if row["event"] == "reset":
            _check(row["success"] is True and not active and not paused,
                   "failed or mid-window prefix reset")
            continue
        if row["event"] == "done":
            seed = row["seed"]
            _check(row["step"] == index and seed in positions and seed not in paused,
                   "missing final step")
            state = positions[seed]
            _check(state["cursor"] == row["prompt"] + row["output"] - 1,
                   "incomplete output positions")
            for key, count in state.items():
                if key not in ("cursor", "high"):
                    _check(count == row[key], "inconsistent request " + key)
            active -= row["released"]
            _check(active >= 0, "excess release")
            closed.add(seed)
            continue
        index += 1
        _check(row["event"] == "step" and row["step"] == index,
               "unknown event or noncontiguous step")
        _counts(row, "active free usable running waiting scheduled prefill decode replay "
                     "replay_prefill preemptions allocated evicted hits_live hits_idle")
        _check(row["usable"] == usable == row["active"] + row["free"] and usable > 0,
               "invalid KV geometry")
        _check(row["evicted"] <= row["allocated"] and (row["evicted_same"] is None or
               (type(row["evicted_same"]) is int and 0 <= row["evicted_same"] <= row["evicted"])),
               "impossible eviction counts")
        _check(row["preemptions"] == len(row["preempted"]), "preemption count")
        for seed, cursor, released in row["preempted"]:
            _check(seed in positions and seed not in closed and seed not in paused
                   and cursor == positions[seed]["cursor"] and 0 <= released <= usable,
                   "invalid preemption")
            positions[seed]["preemptions"] += 1
            paused.add(seed)
            active -= released
        active += row["allocated"] + row["hits_idle"]
        _check(active == row["active"], "allocation/release mismatch")
        _check(row["running"] >= len(row["tasks"]) == len({t[0] for t in row["tasks"]}),
               "invalid running or scheduled count")
        batch = dict(prefill=0, decode=0, replay=0, replay_prefill=0)
        hits = 0
        for seed, start, count in row["tasks"]:
            _check(seed in by_seed and seed not in closed and start >= 0 and count > 0,
                   "unknown, completed or empty task")
            if seed not in positions:
                positions[seed] = dict(cursor=start, high=0, prefill=0, decode=0, replay=0,
                                       replay_prefill=0, cached=start, resume_cached=0,
                                       resume_gain=0, preemptions=0)
                hits += start
            state = positions[seed]
            if seed in paused:
                paused.remove(seed)
                hits += start
                state["resume_cached"] += start
                state["resume_gain"] += max(0, start - state["high"])
            else:
                _check(start == state["cursor"], "noncontiguous token interval")
            stop = start + count
            prompt = by_seed[seed]["prompt"]
            old = state["high"]
            p = max(0, min(stop, prompt) - start)
            r = max(0, min(stop, old) - start)
            rp = max(0, min(stop, prompt, old) - start)
            state["cursor"], state["high"] = stop, max(old, stop)
            for key, delta in (("prefill", p), ("decode", count-p),
                               ("replay", r), ("replay_prefill", rp)):
                batch[key] += delta
                state[key] += delta
        _check(all(row[k] == v for k, v in batch.items()) and
               row["scheduled"] == batch["prefill"] + batch["decode"], "step token totals")
        _check(hits == 16 * (row["hits_live"] + row["hits_idle"]), "prefix touch count")
    _check(not active and not paused and len(closed) == len(done), "undrained window")
    return steps, done


def read_records(data: bytes) -> tuple[list[dict], list[dict]]:
    """Verify one decompressed, newline-delimited measurement window."""
    try:
        rows = [json.loads(line) for line in data.splitlines()]
        return _audit(rows)
    except (AttributeError, TypeError, KeyError, IndexError) as exc:
        raise ValueError(f"Malformed step log: {exc}") from exc


def read_steps(path: Path, start: int = 0, end: int | None = None):
    """Read raw byte offsets from a live Linux temporary log after draining."""
    if start < 0 or (end is not None and end < start):
        raise ValueError("Invalid step log offsets")
    with Path(path).open("rb") as stream:
        stream.seek(start)
        data = stream.read() if end is None else stream.read(end - start)
    if end is not None and len(data) != end - start:
        raise ValueError("Step log shorter than the requested window")
    return read_records(data)
