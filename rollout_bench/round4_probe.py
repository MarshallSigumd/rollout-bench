"""Anonymous per-window physical KV lineage for synchronous vLLM V1 0.12.0.

Add an ordered list to the existing step record. Entries are either
[seed, prefix slots, newly allocated slots, successful evictions] or [seed]
for a preemption. A final release already has its own "done" event. Slot
ordinals restart for each salt. No cache keys or prompt IDs are collected.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass

from .round3_stats import read_records


class _BlockHooks:
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._slot_names = {}
        self._slot_events = []
        self._slot_evicted = []
        self._slot_salt = None
        self._manager_allocate = self.kv_cache_manager.allocate_slots
        self._inner_evict = self._pool._maybe_evict_cached_block
        self.kv_cache_manager.allocate_slots = self._capture_slots
        self._pool._maybe_evict_cached_block = self._capture_eviction

    def add_request(self, request):
        if request.cache_salt != self._slot_salt:
            if self._positions:
                raise ValueError("BlockScheduler requires one cache salt per drained window")
            self._slot_names.clear()
            self._slot_salt = request.cache_salt
        return super().add_request(request)

    def _slot_number(self, block):
        return self._slot_names.setdefault(block.block_id, len(self._slot_names))

    def _capture_eviction(self, block):
        removed = self._inner_evict(block)
        if removed:
            self._slot_evicted.append(self._slot_number(block))
        return removed

    def _capture_slots(self, request, *args, **kwargs):
        result = self._manager_allocate(request, *args, **kwargs)
        if result is not None:
            # Both request modes are synchronous and single-group. A running
            # request generally returns no new slots on an ordinary decode.
            computed = args[2] if len(args) > 2 else kwargs.get("new_computed_blocks")
            hits = computed.blocks[0] if computed is not None else ()
            fresh = result.blocks[0]
            if fresh or hits:
                self._slot_events.append((self._positions[request.request_id].seed,
                                          list(map(self._slot_number, hits)),
                                          list(map(self._slot_number, fresh)),
                                          self._slot_evicted))
                self._slot_evicted = []
        return result

    def _preempt_request(self, request, timestamp):
        result = super()._preempt_request(request, timestamp)
        self._slot_events.append((self._positions[request.request_id].seed,))
        return result

    def _emit(self, event, **fields):
        if event == "step":
            fields["blocks"] = self._slot_events
            self._slot_events = []
        return super()._emit(event, **fields)

    def shutdown(self):
        self.kv_cache_manager.allocate_slots = self._manager_allocate
        self._pool._maybe_evict_cached_block = self._inner_evict
        return super().shutdown()


def __getattr__(name):
    # Only the engine needs to load vLLM. Importing this module for an
    # offline replay on a CPU-only machine must not initialize the engine.
    if name != "BlockScheduler":
        raise AttributeError(name)
    from .round3_probe import StepScheduler

    class BlockScheduler(_BlockHooks, StepScheduler):
        """StepScheduler with per-request physical block provenance."""

    BlockScheduler.__qualname__ = name
    globals()[name] = BlockScheduler
    return BlockScheduler


def _require(condition, reason):
    if not condition:
        raise ValueError("Invalid block lineage: " + reason)


@dataclass
class _Version:
    """A slot can be overwritten repeatedly. Keep the version at release."""

    slot: int
    serial: int
    writer: int
    index: int
    allocated: int
    refs: int = 0
    idle: int | None = None
    replaced: int | None = None
    by: int | None = None
    purpose: str | None = None
    evicted: bool = False


class _Ledger:
    def __init__(self, raw):
        self.calls = {r["seed"]: r for r in raw["requests"]}
        self.apc = raw["server"]["prefix_caching_enabled"]
        self.slots = {}       # Anonymous physical slot -> current version
        self.assigned = {}    # Running seed -> ordered versions
        self.finished = {}    # (trajectory, turn) -> final seed, step and versions
        self.active = self.serial = 0
        self.seen = set()
        self.losses = set()
        self.rows = []
        self.counts = Counter()

    def revisit(self, seed, step, hits):
        """Freeze evidence just BEFORE this request acquires new slots.

        Even a miss can cause an allocation that overwrites its own former
        slots. Such events are consequences of the lookup, never its cause.
        """
        call = self.calls[seed]
        tr = call["trajectory"]
        previous = self.finished.get((tr, call["turn"] - 1))
        _require(previous is not None, "missing previous turn")
        source, released, history = previous
        last = self.calls[source]
        n = call["history_tokens"]
        _require(n == last["input_tokens"] + last["output_tokens"] and n > 0,
                 "incorrect history length")
        # A final sampled token is returned without an additional forward.
        # Even if the history is aligned, its last block was not full.
        full = (n - 1) // 16
        refill = 0
        for i in range(full + 1):
            size = min(16, n - 16*i)
            src = history[i] if i < len(history) else None
            dest = self.slots[hits[i]] if i < len(hits) else None
            tail = i == full
            if dest is not None:
                reason = "hit_same" if dest is src else "hit_other"
                self.counts["history_hit_tokens"] += size
            else:
                if tail:
                    reason = "tail_miss"
                elif not self.apc:
                    reason = "apc_off_miss"
                elif src.replaced is not None:
                    reason = "replaced_miss"
                    self.losses.add(src.serial)
                else:
                    # The first missing prefix block can prevent matching the
                    # rest, even if the original physical copy still exists.
                    reason = "resident_miss"
                self.counts[reason + "_tokens"] += size
                refill += size
            writer = self.calls[src.by] if src and src.by is not None else None
            self.rows.append(dict(
                trajectory=tr, source_seed=source, seed=seed, turn=call["turn"],
                index=i, tokens=size, outcome=reason, source_full=not tail,
                source_slot=src.slot if src else None, version=src.serial if src else None,
                created_step=src.allocated if src else None,
                created_by_seed=src.writer if src else None, release_step=released,
                last_idle_step=src.idle if src else None,
                overwrite_step=src.replaced if src else None,
                overwrite_seed=src.by if src else None,
                overwrite_turn=writer["turn"] if writer else None,
                overwrite_trajectory=writer["trajectory"] if writer else None,
                overwrite_purpose=src.purpose if src else None,
                hash_evicted=src.evicted if src else False,
                revisit_step=step, gap_steps=step-released,
                hit_slot=dest.slot if dest else None, hit_version=dest.serial if dest else None))
        _require(refill == call["history_refill_tokens"], "history refill mismatch")

    def release(self, seed, step, count, *, final):
        before = self.active
        _require(seed in self.assigned, "releasing an unknown request")
        versions = self.assigned.pop(seed)
        for version in versions:
            _require(version.refs > 0, "negative references")
            version.refs -= 1
            if not version.refs:
                self.active -= 1
                version.idle = step
        _require(before - self.active == count, "release count mismatch")
        if final:
            call = self.calls[seed]
            self.finished[call["trajectory"], call["turn"]] = (seed, step, versions)

    def allocate(self, event, row, tasks, counts):
        seed, hits, fresh, evicted = event
        step = row["step"]
        _require(seed in tasks and seed in self.calls, "unknown slot recipient")
        _require(len(set(hits + fresh)) == len(hits) + len(fresh) > 0 and
                 all(type(s) is int and 0 <= s < row["usable"] for s in hits + fresh),
                 "invalid or duplicate slot")
        _require(len(set(evicted)) == len(evicted) and set(evicted) <= set(fresh),
                 "invalid eviction")
        _require(not hits or (self.apc and all(s in self.slots for s in hits)),
                 "unknown prefix source")
        call = self.calls[seed]
        if seed not in self.assigned:
            _require(len(hits)*16 == tasks[seed], "step prefix count")
            if seed not in self.seen:
                _require(call["cached_tokens"] == tasks[seed], "first prefix count")
                if call["turn"] > 1:
                    self.revisit(seed, step, hits)
                self.seen.add(seed)
            self.assigned[seed] = []
        else:
            _require(not hits, "unexpected mid-request prefix")
        blocks = self.assigned[seed]
        for slot in hits:
            version = self.slots[slot]
            _require(version.index == len(blocks), "prefix position")
            if version.refs:
                counts["hits_live"] += 1
            else:
                counts["hits_idle"] += 1
                self.active += 1
            origin = self.calls[version.writer]
            if call["group"] == origin["group"] and call["trajectory"] != origin["trajectory"]:
                self.counts["sibling_touches"] += 1
            version.refs += 1
            blocks.append(version)
        counts["evicted"] += len(evicted)
        counts["allocated"] += len(fresh)
        self.active += len(fresh)
        evicted = set(evicted)
        for slot in fresh:
            prior = self.slots.get(slot)
            if prior:
                _require(not prior.refs and prior.idle is not None, "active slot replaced")
                prior.replaced, prior.by = step, seed
                prior.purpose = "prefill" if len(blocks)*16 < call["input_tokens"] else "decode"
                prior.evicted = slot in evicted
                counts["evicted_same"] += int(prior.evicted)
            self.serial += 1
            version = _Version(slot, self.serial, seed, len(blocks), step, refs=1)
            self.slots[slot] = version
            blocks.append(version)

    def run(self, steps, done):
        completions = defaultdict(list)
        for d in done:
            completions[d["step"]].append(d)
        _require(len(self.calls) == len(done), "client/engine call count")
        for row in steps:
            _require(isinstance(row.get("blocks"), list), "missing ordered slot events")
            tasks = {seed: start for seed, start, _ in row["tasks"]}
            counts = Counter()
            preemptions = iter(row["preempted"])
            for event in row["blocks"]:
                if len(event) == 1:
                    preempt = next(preemptions, None)
                    _require(preempt is not None and preempt[0] == event[0], "preemption order")
                    self.release(event[0], row["step"], preempt[2], final=False)
                else:
                    self.allocate(event, row, tasks, counts)
            _require(next(preemptions, None) is None, "missing preemption")
            for key in ("allocated", "evicted", "evicted_same", "hits_idle", "hits_live"):
                _require(row[key] == counts[key] or (key == "evicted_same" and row[key] is None),
                         key + " count")
            for seed, start, n in row["tasks"]:
                _require(len(self.assigned.get(seed, ())) == (start + n + 15)//16,
                         "slot/position mismatch")
            _require(row["active"] == self.active, "active count")
            self.counts["idle_touches"] += counts["hits_idle"]
            self.counts["live_touches"] += counts["hits_live"]
            self.counts["window_evictions"] += counts["evicted_same"]
            for d in completions[row["step"]]:
                self.release(d["seed"], d["step"], d["released"], final=True)
        _require(not self.assigned and not self.active and len(self.finished) == len(self.calls),
                 "incomplete window")
        self.counts["unique_loss_events"] = len(self.losses)
        fields = ("history_hit_tokens", "replaced_miss_tokens", "resident_miss_tokens",
                  "tail_miss_tokens", "apc_off_miss_tokens", "unique_loss_events",
                  "sibling_touches", "idle_touches", "live_touches", "window_evictions")
        return {"block_" + k: self.counts[k] for k in fields}, self.rows


def analyze_blocks(raw, steps=None, done=None):
    """Audit a raw window and return (flat counts, per-history-segment evidence).

    Optional steps/done arguments must be the already validated read_records
    result from this same capture. No model or tokenizer is needed.
    """
    if steps is None or done is None:
        steps, done = read_records(raw["steps"].encode())
    try:
        return _Ledger(raw).run(steps, done)
    except (TypeError, KeyError, IndexError, AttributeError) as exc:
        raise ValueError(f"Malformed block lineage: {exc}") from exc
