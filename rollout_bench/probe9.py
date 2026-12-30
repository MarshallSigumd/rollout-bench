"""R9 engine observations for vLLM V1 0.12.0, synchronous full attention.

The inherited step, task, legacy slot and live records retain their layouts.
Each step or release carries ordered probe9.events on perf_counter_ns. A
receive starts at Scheduler.add_request, execute is the actual task table
before it is advanced, and complete is a cache-map insertion. These clocks
are scheduler observations, not estimates of GPU kernel boundaries.

Physical slots are local block IDs, 1..148. Logical key ordinals (group 0)
and per-slot allocation generations restart on a new salt. Generation 0
describes an unused or previous-salt slot and can never supply a hit.
"""
from __future__ import annotations

import json
import os
from bisect import bisect_right
from pathlib import Path
from time import perf_counter_ns

from .protect9 import Pending, check, read_config9
from .round3_stats import _audit


def _seed(req):
    return req.sampling_params.seed


def _ids(blocks):
    return [b.block_id for b in blocks]


def _refs(blocks):
    return [b.ref_cnt for b in blocks]


class Probe9:
    """Mixin above probe5.LiveScheduler. No extra rounds of scheduling."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        pool = self._pool
        check(self._blocks == 149 and pool.enable_caching and pool.hash_block_size == 16
              and pool.null_block.block_id == 0 and not self.num_lookahead_tokens,
              "unexpected pool, hash block size or lookahead")
        self._switch9 = Path(os.environ["ROLLOUT_LIVE_FILE"]).with_name("config9.json")
        self._salts9 = set()
        self._events9 = []
        self._original_lookup9 = self.kv_cache_manager.get_computed_blocks
        self._original_touch9 = pool.touch
        self._original_take9 = pool.get_new_blocks
        self._original_complete9 = pool.cache_full_blocks
        self.kv_cache_manager.get_computed_blocks = self._lookup9
        pool.touch = self._touch9
        pool.get_new_blocks = self._take9
        pool.cache_full_blocks = self._complete9
        # round4_probe installs self._capture_slots and self._capture_eviction.
        # The overrides here still call those original observation layers.

    def shutdown(self):
        self.kv_cache_manager.get_computed_blocks = self._original_lookup9
        self._pool.touch = self._original_touch9
        self._pool.get_new_blocks = self._original_take9
        self._pool.cache_full_blocks = self._original_complete9
        return super().shutdown()

    def _record9(self, event, **fields):
        self._events9.append(dict(event=event, ns=perf_counter_ns(), seq=self._seq9, **fields))
        self._seq9 += 1

    def _waiting9(self, omit=None):
        return [_seed(r) for r in self.waiting if _seed(r) != omit]

    def _versions9(self, slots):
        return [self._generations9[i] for i in slots]

    def _keys9(self, packed):
        return [self._logical9.setdefault(k, len(self._logical9) + 1) for k in packed]

    def _open9(self, salt, readback):
        check(salt not in self._salts9 and not self._events9 and not self._positions and
              not self.requests and not self.waiting and not self.running and
              not self._slot_events and not self._slot_evicted and not self._preempted,
              "salt reused or changed before drain")
        pool = self._pool
        free = pool.free_block_queue.get_all_free_blocks()
        check(pool.get_num_free_blocks() == len(free) == 148 and
              sorted(_ids(free)) == list(range(1, 149)) and not any(_refs(free)),
              "foreign references or incomplete initial queue")
        self._salts9.add(salt)
        self._config9, self._stamp9 = readback
        self._mode9 = self._config9["mode"]
        self._history9 = Pending()
        self._history9.blocks = pool.blocks
        self._seq9 = 0
        self._logical9 = {}
        self._generations9 = [0] * 149
        self._seen9, self._touched9, self._executed9 = set(), set(), set()
        self._record9("config", queue=_ids(free), group=0,
                      hashed=[b.block_id for b in free if b.block_hash is not None],
                      previous_step=self._iteration, active=[])

    def _verify9(self, readback):
        check(readback == (self._config9, self._stamp9) and
              self._mode9 == self._config9["mode"], "same-salt configuration drift")

    def add_request(self, request):
        start = perf_counter_ns()
        salt, seed = request.cache_salt, _seed(request)
        readback = read_config9(self._switch9, salt)
        if self._slot_salt != salt:
            self._open9(salt, readback)
        self._verify9(readback)
        check(type(seed) is int and seed >= 0 and seed not in self._seen9 and
              request.request_id not in self.requests, "duplicate or missing identity")
        self._seen9.add(seed)
        matched = self._history9.start(request)
        packed = [h + bytes(4) for h in request.block_hashes]
        check(len(packed) == request.num_prompt_tokens // 16, "request keys")
        self._record9("receive", seed=seed, start_ns=start, id=request.request_id,
                      keys=self._keys9(packed), matched=matched, pending=self._history9.owners,
                      prompt=request.num_prompt_tokens, budget=request.max_tokens)
        result = super().add_request(request)
        self._record9("enqueue", seed=seed, waiting=self._waiting9())
        return result

    def schedule(self):
        # The synchronous engine also calls schedule() for empty housekeeping.
        if self.requests:
            self._record9("before", waiting=self._waiting9(),
                          running=[_seed(r) for r in self.running])
        return super().schedule()

    def _lookup9(self, request):
        start = perf_counter_ns()
        result = self._original_lookup9(request)
        slots = _ids(result[0].blocks[0])
        check(result[1] == 16 * len(slots), "unexpected lookup length")
        # Preserve the order of the actual singleton/dict lookup map, including
        # alternative copies and resident suffixes beyond the first miss.
        pool_map = self._pool.cached_block_hash_to_block._cache
        packed = [h + bytes(4) for h in request.block_hashes[:(request.num_tokens - 1) // 16]]
        copies = []
        for key in packed:
            entry = pool_map.get(key)
            blocks = (() if entry is None else
                      entry.values() if isinstance(entry, dict) else (entry,))
            versions = []
            for b in blocks:
                g = self._generations9[b.block_id]
                check(g and b.block_hash == key, "foreign key or generation")
                versions.append([b.block_id, g])
            copies.append(versions)
        self._record9("lookup", seed=_seed(request), start_ns=start, keys=self._keys9(packed),
                      copies=copies, slots=slots, versions=self._versions9(slots))
        return result

    def _touch9(self, blocks):
        seed = self._alloc_seed9
        if not blocks[0] and seed in self._touched9:
            return self._original_touch9(blocks)
        slots, refs = _ids(blocks[0]), _refs(blocks[0])
        start = perf_counter_ns()
        result = self._original_touch9(blocks)
        self._touched9.add(seed)
        self._record9("touch", seed=seed, start_ns=start, slots=slots, refs=refs,
                      after=_refs(blocks[0]), versions=self._versions9(slots))
        return result

    def _capture_eviction(self, block):
        self._old_refs9.append(block.ref_cnt)
        result = super()._capture_eviction(block)
        if result:
            self._removed9.append(block.block_id)
        return result

    def _take9(self, num_blocks):
        seed = self._alloc_seed9
        check(seed in self._touched9, "allocation before prefix touch")
        self._removed9, self._old_refs9 = [], []
        # vLLM pops a new request from the waiting queue only AFTER allocation.
        # Omit this caller, including when it was already running.
        waiting = self._waiting9(omit=seed)
        free = self._pool.get_num_free_blocks()
        start = perf_counter_ns()
        blocks = self._original_take9(num_blocks)
        slots = _ids(blocks)
        for slot in slots:
            self._generations9[slot] += 1
        self._record9("take", seed=seed, start_ns=start, slots=slots, waiting=waiting,
                      free=free, refs=self._old_refs9, after=_refs(blocks),
                      versions=self._versions9(slots), evicted=self._removed9)
        return blocks

    def _complete9(self, request, blocks, num_cached_blocks, num_full_blocks,
                   block_size, kv_cache_group_id):
        start = perf_counter_ns()
        result = self._original_complete9(request, blocks, num_cached_blocks,
                                          num_full_blocks, block_size, kv_cache_group_id)
        added = blocks[num_cached_blocks:num_full_blocks]
        slots = _ids(added)
        packed = [b.block_hash for b in added]
        check(block_size == 16 and kv_cache_group_id == 0 and
              packed == [h + bytes(4) for h in request.block_hashes[
                         num_cached_blocks:num_full_blocks]], "cache insertion key")
        self._record9("complete", seed=_seed(request), start_ns=start, start=num_cached_blocks,
                      slots=slots, versions=self._versions9(slots), keys=self._keys9(packed))
        return result

    def _capture_slots(self, request, *args, **kwargs):
        start = perf_counter_ns()
        seed = self._alloc_seed9 = _seed(request)
        free = self._pool.get_num_free_blocks()
        result = super()._capture_slots(request, *args, **kwargs)
        computed = args[2] if len(args) > 2 else kwargs.get("new_computed_blocks")
        hits = _ids(computed.blocks[0]) if computed is not None else []
        self._record9("allocate", seed=seed, start_ns=start, hits=hits,
                      tokens=args[0] if args else kwargs["num_new_tokens"],
                      fresh=[] if result is None else _ids(result.blocks[0]),
                      success=result is not None, free_before=free,
                      free=self._pool.get_num_free_blocks())
        return result

    def _free_request(self, request):
        self._verify9(read_config9(self._switch9, request.cache_salt))
        blocks = self.kv_cache_manager.get_blocks(request.request_id).blocks[0]
        self._turn9 = self._history9.finish(request, blocks, self._iteration)
        self._release9 = list(blocks), _refs(blocks), perf_counter_ns()
        return super()._free_request(request)

    def _emit(self, event, **fields):
        if event == "done":
            blocks, refs, start = self._release9
            slots, after = _ids(blocks), _refs(blocks)
            freed = perf_counter_ns()
            guard = self._history9.reorder(self._pool.free_block_queue, self._iteration,
                                           self._mode9)
            guard_ns = perf_counter_ns() - freed
            fields["guard6"] = dict(turn=self._turn9, **guard)
            self._record9("release", seed=fields["seed"], start_ns=start, freed_ns=freed,
                          guard_ns=guard_ns, mode=self._mode9, slots=slots,
                          versions=self._versions9(slots), refs=refs, after=after,
                          zero=[b.block_id for b in reversed(blocks) if not b.ref_cnt],
                          **self._history9.order9)
        elif event == "step":
            first = [seed for seed, _, _ in fields["tasks"] if seed not in self._executed9]
            self._executed9.update(first)
            self._record9("execute", first=first, waiting=self._waiting9(),
                          running=[_seed(r) for r in self.running])
        if event in ("step", "done"):
            fields["probe9"] = dict(config=self._config9, events=self._events9,
                                    active=[_seed(r) for r in self.requests.values()])
            self._events9 = []
        return super()._emit(event, **fields)


class _Audit:
    """Reconcile physical observations with the task table and legacy ordinals.

    This check never uses token content. The independent study replay also
    identifies every logical key and history match from the frozen token paths.
    """

    def __init__(self, cfg):
        self.cfg = cfg
        self.mode = cfg["mode"]
        self.seq = self.ns = self.guard_ns = self.moves = self.waiter_takes = 0
        self.gen = [0] * 149
        self.refs = [0] * 149
        self.anon, self.copies, self.keys, self.req, self.owned = {}, {}, {}, {}, {}
        self.active, self.waiting, self.running, self.pending = [], [], [], []

    def event(self, name, seed=None):
        e = next(self.events, None)
        check(e and e["event"] == name and e["seq"] == self.seq and
              self.ns <= e["ns"] <= self.row["ns"] and
              (seed is None or e["seed"] == seed), f"event {self.seq} expected {name}")
        if name in ("receive", "touch", "lookup", "take", "complete", "allocate", "release"):
            check(0 < e["start_ns"] <= e["ns"], "hook start clock")
            if name != "allocate" and not (name == "receive" and self.seq == 1):
                check(self.ns <= e["start_ns"], "hook order")
        self.seq += 1
        self.ns = e["ns"]
        return e

    def slots(self, e, slots, delta=None):
        check(e["slots"] == slots and e["versions"] == [self.gen[s] for s in slots] and
              all(self.gen[s] > 0 for s in slots), "slot identity or generation")
        if delta is not None:
            check(e["refs"] == [self.refs[s] for s in slots], "prior references")
            for s in slots:
                self.refs[s] += delta
            check(e["after"] == [self.refs[s] for s in slots] and
                  all(self.refs[s] >= 0 for s in slots), "resulting references")

    def names(self, slots):
        return [self.anon.setdefault(s, len(self.anon)) for s in slots]

    def initial(self):
        e = self.event("config")
        self.queue = e["queue"].copy()
        self.old = set(e["hashed"])
        check(e["group"] == 0 and e["previous_step"] == self.row["step"] - 1 and
              not e["active"] and sorted(self.queue) == list(range(1, 149)) and
              len(self.old) == len(e["hashed"]) and self.old <= set(self.queue),
              "undrained or invalid initial state")

    def arrivals(self):
        while self.index < len(self.items) and self.items[self.index]["event"] == "receive":
            e = self.event("receive")
            k, matched = e["seed"], e["matched"]
            check(k not in self.req and len(e["keys"]) == e["prompt"] // 16 and
                  e["prompt"] + e["budget"] <= 2048 and
                  all(type(x) is int and x > 0 for x in e["keys"]), "arrival geometry")
            self.req[k] = e
            self.active.append(k)
            self.waiting.append(k)
            if matched is not None:
                check(any(s == matched for s, _, _ in self.pending), "unavailable history")
                self.pending = [x for x in self.pending if x[0] != matched]
            check(e["pending"] == [s for s, _, _ in self.pending], "history deletion")
            check(self.event("enqueue", k)["waiting"] == self.waiting, "enqueue order")

    @property
    def index(self):
        return self.seq - self.base

    def lookup(self, k, cursor):
        check(self.waiting and self.waiting.pop(0) == k, "unexpected FCFS handoff")
        self.running.append(k)
        a = self.req[k]
        keys = a["keys"][:(a["prompt"] - 1) // 16]
        copies = [[[s, self.gen[s]] for s in self.copies.get(key, [])] for key in keys]
        hits = []
        for group in copies:
            if not group:
                break
            hits.append(group[0][0])
        e = self.event("lookup", k)
        check(e["keys"] == keys and e["copies"] == copies and
              cursor == 16 * len(hits), "lookup keys, copies or prefix")
        self.slots(e, hits)
        self.slots(self.event("touch", k), hits, 1)
        for slot in hits:
            if self.refs[slot] == 1:
                self.queue.remove(slot)
        self.owned[k] = hits.copy()
        return hits

    def take(self, k, n):
        check(0 < n <= len(self.queue), "physical overflow")
        e = self.event("take", k)
        check(e["waiting"] == self.waiting and e["free"] == len(self.queue),
              "pre-take waiting list or capacity")
        self.waiter_takes += int(bool(self.waiting))
        fresh = self.queue[:n]
        del self.queue[:n]
        evicted = [s for s in fresh if s in self.keys or s in self.old]
        check(e["evicted"] == evicted and not any(self.refs[s] for s in fresh),
              "overwrite of foreign or referenced version")
        for slot in fresh:
            self.old.discard(slot)
            if slot in self.keys:
                self.copies[self.keys.pop(slot)].remove(slot)
            self.gen[slot] += 1
        self.slots(e, fresh, 1)
        return fresh, evicted

    def task(self, k, cursor, count):
        free = len(self.queue)
        begin = self.index + int(k not in self.owned)
        hits = self.lookup(k, cursor) if k not in self.owned else []
        owned = self.owned[k]
        n = (cursor + count + 15) // 16 - len(owned)
        fresh, evicted = self.take(k, n) if n else ([], [])
        owned.extend(fresh)
        check(len(owned) == len(set(owned)), "repeated request slot")
        end = (cursor + count) // 16
        start = cursor // 16
        if end > start:
            e = self.event("complete", k)
            self.slots(e, owned[start:end])
            check(e["start"] == start and len(e["keys"]) == end - start, "completion extent")
            for i, key in enumerate(e["keys"], start):
                slot = owned[i]
                check(slot not in self.keys and type(key) is int and key > 0 and
                      (i >= len(self.req[k]["keys"]) or self.req[k]["keys"][i] == key),
                      "completion slot or prompt key")
                self.keys[slot] = key
                self.copies.setdefault(key, []).append(slot)
        e = self.event("allocate", k)
        check(self.items[begin - 1]["ns"] <= e["start_ns"] <= self.items[begin]["start_ns"],
              "allocation callback clock")
        check(e["success"] is True and e["free_before"] == free and
              e["free"] == len(self.queue) and e["tokens"] == count and
              e["hits"] == hits and e["fresh"] == fresh, "capacity failure or retry")
        if hits or fresh:
            # R4 assigns an anonymous ID in the eviction callback before it
            # assigns names to fresh blocks without successful hash removals.
            removed = self.names(evicted)
            self.blocks.append([k, self.names(hits), self.names(fresh), removed])

    def step(self):
        if not self.seq:
            self.initial()
        self.arrivals()
        row = self.row
        e = self.event("before")
        check(e["running"] == self.running and e["waiting"] == self.waiting and
              row["usable"] == 148 and row["scheduled"] <= 2048 and
              not row["preemptions"] and not row["replay"], "pre-schedule state")
        first = [k for k, _, _ in row["tasks"] if k not in self.owned]
        self.blocks = []
        for k, cursor, count in row["tasks"]:
            self.task(k, cursor, count)
        e = self.event("execute")
        check(e["running"] == self.running and e["waiting"] == self.waiting and
              row["running"] == len(self.running) and row["waiting"] == len(self.waiting) and
              e["first"] == first and row["blocks"] == self.blocks and
              row["free"] == len(self.queue), "scheduled tasks, free slots or lineage")

    def released(self):
        row = self.row
        k, step = row["seed"], row["step"]
        e = self.event("release", k)
        self.active.remove(k)
        self.running.remove(k)
        a, slots = self.req[k], self.owned.pop(k)
        check(e["start_ns"] <= e["freed_ns"] <= e["ns"] and
              0 <= e["guard_ns"] <= e["ns"] - e["freed_ns"] and
              (a["id"], a["prompt"], a["budget"]) == (row["id"], row["prompt"], row["budget"]),
              "release clock or identity")
        self.guard_ns += e["guard_ns"]
        self.slots(e, slots, -1)
        zero = [s for s in reversed(slots) if not self.refs[s]]
        self.queue.extend(zero)
        check(e["zero"] == zero and len(zero) == row["released"] and
              self.queue == e["before"] and e["mode"] == self.mode, "release order or mode")
        turn = 1 if a["matched"] is None else 2
        if turn == 1:
            n = (row["prompt"] + row["output"] - 1) // 16
            self.pending.append((k, step, [(s, self.keys[s]) for s in slots[:n]]))
        self.pending = [x for x in self.pending if step - x[1] <= 2048]
        scores = {}
        for _, when, history in self.pending:
            for depth, (slot, key) in enumerate(history):
                if self.keys.get(slot) != key:
                    break
                scores[slot] = (scores.get(slot, (0,))[0] + 1, -depth, -when)
        eligible = [s for s in self.queue if s in scores]
        moved = [] if self.mode == "off" else eligible.copy()
        if self.mode == "original":
            moved.sort(key=scores.__getitem__)
        if self.mode == "depth":
            moved.sort(key=lambda s: scores[s][1])
        old = self.queue
        moving = set(moved)
        self.queue = [s for s in old if s not in moving] + moved
        self.moves += len(moved)
        guard = dict(mode=self.mode, enabled=self.mode != "off", turn=turn,
                     free=len(old), pending=len(self.pending), eligible=len(eligible),
                     moved=len(moved), changed_positions=sum(a != b for a, b in zip(old, self.queue)),
                     head_changed=int(old[:1] != self.queue[:1]))
        check(e["pending"] == [s for s, _, _ in self.pending] and
              e["eligible"] == eligible and e["moved"] == moved and
              e["queue"] == self.queue and row["guard6"] == guard, "release treatment")

    def run(self, rows):
        for row in rows:
            self.row = row
            probe = row["probe9"]
            self.items = probe["events"]
            self.events, self.base = iter(self.items), self.seq
            check(probe["config"] == self.cfg and type(probe["config"]["version"]) is int
                  and self.items, "missing events or configuration drift")
            if row["event"] == "step":
                self.step()
            else:
                check(row["event"] == "done", "unexpected engine event")
                self.released()
            check(self.index == len(self.items) and probe["active"] == self.active and
                  self.ns <= row["ns"], "extra event, unknown active identity or clock")
            check(sum(n > 0 for n in self.refs) == 148 - len(self.queue),
                  "unowned or over-counted occupied slots")
            self.ns = row["ns"]
        check(not self.active and not self.running and not self.waiting and not self.owned and
              not any(self.refs) and sorted(self.queue) == list(range(1, 149)), "not drained")
        return dict(config=self.cfg, events=self.seq, requests=len(self.req),
                    steps=len(rows) - len(self.req), versions=sum(self.gen),
                    waiting_takes=self.waiter_takes, moved=self.moves, guard_ns=self.guard_ns)


def _live(rows, trace):
    """Cross-check coherent samples, including the pre-dispatch cold barrier."""
    stamps = [r["ns"] for r in rows]
    samples = [trace["base"]]
    for d in trace["decisions"]:
        samples.append(d["sample"])
        if "barrier" in d:
            samples.append(d["barrier"])
    for s in samples:
        if s is None:  # A missed publication is separately flagged by the client.
            continue
        index = bisect_right(stamps, s["ns"]) - 1
        if index < 0:
            check(s["step"] == rows[0]["step"] - 1 and s["phase"] in ("idle", "released")
                  and not s["used"] and not s["progress"] and not s["preemptions"],
                  "stale prior salt")
            continue
        r = rows[index]
        active = r["probe9"]["active"]
        done = r["event"] == "done"
        used = 148 - r["guard6"]["free"] if done else r["active"]
        check(s["step"] == r["step"] and s["phase"] == ("released" if done else "scheduled")
              and s["used"] == used and not s["preemptions"] and
              sorted(map(int, s["progress"])) == sorted(active), "live occupancy provenance")


def audit9(raw, cfg):
    try:
        rows = [json.loads(line) for line in raw["steps"].splitlines()]
        _audit(rows)
        report = _Audit(cfg).run(rows)
        if "trace" in raw:
            _live(rows, raw["trace"])
        return report
    except (AttributeError, IndexError, KeyError, TypeError) as exc:
        raise ValueError(f"Malformed R9 observer record: {exc}") from exc
