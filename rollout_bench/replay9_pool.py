"""Independent event simulator for R9. Only zero-reference order is mutable."""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass

from .replay9_inputs import check

# All secondary variants keep the release hook. Only the take hook changes.
# Each is an independent simulation from the original cold state.
VARIANTS = ("off", "original", "stable", "depth", "time",
            "reprice", "hold", "mark", "hold_mark", "release_mark")
REPRICE = {"reprice", "hold", "mark", "hold_mark"}
HOLD = {"hold", "hold_mark"}
MARK = {"mark", "hold_mark", "release_mark"}


@dataclass(slots=True, eq=False)
class Version:
    slot: int
    generation: int
    seed: int
    depth: int
    born: tuple
    refs: int = 1
    key: int | None = None
    full: tuple | None = None
    death: tuple | None = None
    idle: tuple | None = None

    @property
    def ident(self):
        return (self.slot, self.generation)


@dataclass(slots=True)
class History:
    call: object
    step: int
    blocks: tuple
    reserved: int | None = None


@dataclass(slots=True)
class Query:
    call: object
    at: tuple
    hits: tuple
    copies: tuple
    refill: int


def matching(path, table):
    """Select the first extant copy at each depth, stopping on a missing parent."""
    ans = []
    for key in path:
        if not (members := table.get(key)):
            break
        ans.append(next(iter(members.values())))
    return tuple(ans)


def prioritize(queue, slots, histories, mode):
    """Original eligibility deliberately compares slot and key, *not* generation."""
    score = {}
    for h in histories:
        for depth, source in enumerate(h.blocks):
            if source.key is None or slots[source.slot].key != source.key:
                break
            count = score[source.slot][0] if source.slot in score else 0
            score[source.slot] = (count+1, -depth, -h.step)
    order = [s for s in queue if s in score]
    check(all(slots[s].refs == 0 for s in order), "live block in free list")
    if mode == "off":
        return queue, len(order)
    if mode == "depth":
        order.sort(key=lambda s: score[s][1])
    elif mode == "time":
        order.sort(key=lambda s: (score[s][0], score[s][2], score[s][1]))
    elif mode != "stable":
        order.sort(key=score.__getitem__)
    return [s for s in queue if s not in score] + order, len(order)


def waiter_partition(queue, prefixes, table):
    selected = {v.slot for path in prefixes for v in matching(path, table) if v.refs == 0}
    check(selected <= set(queue), "marked version is not idle")
    return [s for s in queue if s not in selected] + [s for s in queue if s in selected]


def _event(hooks, key, seed):
    found = hooks.get(key, ())
    check(len(found) == 1, f"expected one {key} for {seed}")
    return found[0]


def _versions(x, versions):
    check(x["slots"] == [v.slot for v in versions] and
          x["versions"] == [v.generation for v in versions],
          f"{x['event']} version mismatch for {x['seed']}")


class Replay:
    """A fresh independent execution. No mutation of raw records or sibling runs."""

    def __init__(self, trace, mode, *, verify=False, ledger=None):
        check(mode in VARIANTS, "unknown queue policy")
        self.t, self.mode, self.verify = trace, mode, verify
        self.probe = verify and not trace.legacy
        self.queue, self.slots, self.by_key = list(trace.initial), {}, {}
        self.active, self.completed, self.pending, self.waiting = {}, {}, [], {}
        self.versions, self.lookups, self.states, self.victims = {}, {}, {}, {}
        self.takes, self.events, self.handoffs = {}, {}, []
        self.counters, self.losses = Counter(), set()
        self.widths, self.free_min = [], trace.size
        self.ledger = ledger
        if ledger is not None:
            ledger.update(allocations=[], completions=[], returns=[], releases=[], lookups=[],
                          aliases=sorted(trace.alias.items()), initial=trace.initial)

    def arrive(self, seed):
        c = self.t.calls[seed]
        check(seed not in self.active and seed not in self.completed and seed not in self.waiting,
              "duplicate engine arrival")
        self.waiting[seed] = c.query
        # A return matches the *first* fully matching token string, even if it
        # came from the other identity. The owner for loss accounting is separate.
        matched = None
        for j, h in enumerate(self.pending):
            if (h.reserved is None and c.prompt >= len(h.call.ids) and
                    c.ids[:len(h.call.ids)] == h.call.ids):
                check(c.turn == 2, "first request unexpectedly resumes a history")
                matched = h.call.seed
                if self.mode in HOLD:
                    h.reserved = seed
                else:
                    self.pending.pop(j)
                break
        check((c.turn == 1) == (matched is None), f"no matching completed history for {seed}")
        if self.probe:
            x = self.t.receipt[seed]
            check(x["matched"] == matched and
                  x["pending"] == [h.call.seed for h in self.pending], "history match by content")

    def _reorder(self, step):
        self.pending = [h for h in self.pending if step-h.step <= 2048]
        old = self.queue
        self.queue, eligible = prioritize(old, self.slots, self.pending, self.mode)
        n = sum(a != b for a, b in zip(old, self.queue))
        head = int(old[:1] != self.queue[:1])
        self.counters["reorders"] += bool(n)
        self.counters["head_changes"] += head
        return dict(free=len(self.queue), eligible=eligible, pending=len(self.pending),
                    enabled=self.mode != "off", moved=0 if self.mode == "off" else eligible,
                    changed_positions=n, head_changed=head)

    def _account_return(self, q):
        c, hits = q.call, q.hits
        prior = self.completed[c.identity, 1]
        source = prior.blocks
        before = self.before[c.seed]
        lost, alt, stranded = [], [], []
        for j, v in enumerate(source):
            if j < len(hits):
                if hits[j] is not v:
                    alt.append(j)
            elif v.death is not None:
                self.losses.add(v.ident)
                lost.append(j)
            else:
                stranded.append(j)
        if len(before) > len(hits):
            victim = before[len(hits)]
            check(victim.death and victim.death[0] == q.at[0] and victim.death < q.at and
                  not q.copies[len(hits)], "unexplained same-step prefix contraction")
            self.handoffs.append(dict(seed=c.seed, step=q.at[0], pos=q.at[1],
                                      identity=c.identity, before=len(before), after=len(hits),
                                      slot_version=victim.ident, overwritten_at=victim.death,
                                      by=self.events[victim.death]["seed"],
                                      other_idle=self.events[victim.death]["free_after"]))
        self.counters["same_step_gains"] += int(len(before) < len(hits))
        self.counters["other_version_hits"] += len(alt)
        self.counters["resident_suffix_misses"] += len(stranded)
        self.counters["tail_hits"] += int(len(hits) > len(source))
        if self.ledger is not None:
            self.ledger["returns"].append(dict(seed=c.seed, owner=prior.call.seed, at=q.at,
                original=[v.ident for v in source], other_copy=alt, replaced=lost,
                stranded=stranded, refill=q.refill, tail_hit=len(hits) > len(source)))

    def _lookup(self, a, at):
        c = self.t.calls[a.seed]
        check(a.seed in self.waiting, "query before arrival")
        copies = tuple(tuple(v.ident for v in self.by_key.get(k, {}).values()) for k in c.query)
        hits = matching(c.query, self.by_key)
        q = Query(c, at, hits, copies, max(0, c.history - 16*len(hits)))
        if self.verify:
            check(tuple(v.slot for v in hits) == a.hits and
                  c.row["history_refill_tokens"] == q.refill, f"prefix mismatch at {at}")
        if self.probe:
            x = _event(a.hooks, "lookup", a.seed)
            _versions(x, hits)
            check(x["copies"] == [[list(v) for v in row] for row in copies],
                  f"alternative copies at {at}")
            touch = _event(a.hooks, "touch", a.seed)
            _versions(touch, hits)
            check(touch["refs"] == [v.refs for v in hits] and
                  touch["after"] == [v.refs+1 for v in hits], "touch reference counts")
        self.lookups[a.seed] = q
        if c.turn == 2:
            self._account_return(q)
        self.active[a.seed] = list(hits)
        for v in hits:
            if v.refs == 0:
                self.queue.remove(v.slot)
                self.count["hits_idle"] += 1
            else:
                self.count["hits_live"] += 1
            v.refs += 1
        self.waiting.pop(a.seed)
        if self.mode in HOLD:
            self.pending = [h for h in self.pending if h.reserved != a.seed]
        if self.ledger is not None:
            self.ledger["lookups"].append(dict(seed=a.seed, at=at, path=c.query, copies=copies,
                touched=[[v.slot, v.generation, v.refs-1, v.refs] for v in hits]))
        return 16*len(hits)

    def _before_take(self, a, step, n):
        if n and self.probe:
            x = _event(a.hooks, "take", a.seed)
            check(x["waiting"] == list(self.waiting) and x["free"] == len(self.queue),
                  "take waiting roster or capacity")
        if n and self.mode in REPRICE:
            self._reorder(step)
        if n and self.mode in MARK:
            before = self.queue
            self.queue = waiter_partition(before, self.waiting.values(), self.by_key)
            self.counters["marked_orders"] += int(before != self.queue)
            self.counters["marked_swaps"] += int(set(before[:n]) != set(self.queue[:n]))

    def _take(self, a, at, n, prior_free):
        owned = self.active[a.seed]
        check(0 <= n <= len(self.queue), f"infeasible allocation at {at}")
        self._before_take(a, at[0], n)
        self.states[at] = tuple(self.queue)
        fresh = tuple(self.queue[:n])
        del self.queue[:n]
        if self.verify:
            check(fresh == a.fresh, f"wrong free queue head at {at}")
        created, old = [], []
        for slot in fresh:
            prev = self.slots.get(slot)
            if prev is not None:
                check(prev.refs == 0 and prev.idle and prev.death is None, "replaced live version")
                prev.death = at
                if prev.key is not None:
                    self.count["evicted_same"] += 1
                    check(self.by_key[prev.key].pop(slot) is prev, "stale version index")
                if self.verify:
                    check((slot in a.evicted) == (prev.key is not None), "same-salt eviction")
                old.append(prev.ident)
            else:
                if self.probe:
                    check((slot in a.evicted) == (slot in self.t.cold_keys), "cold eviction")
                old.append((slot, 0))
            v = Version(slot, 1 if prev is None else prev.generation+1, a.seed, len(owned), at)
            owned.append(v)
            self.slots[slot] = self.versions[v.ident] = v
            created.append(v)
        if self.verify:
            self.count["evicted"] += len(a.evicted)
        self.count["allocated"] += n
        self.events[at] = dict(seed=a.seed, stage="take", free_after=len(self.queue))
        self.takes[at], self.victims[at] = fresh, tuple(old)
        if self.probe:
            y = _event(a.hooks, "allocate", a.seed)
            check(y["hits"] == list(a.hits) and y["fresh"] == list(fresh) and
                  y["free_before"] == prior_free and y["free"] == len(self.queue),
                  "allocation callback")
            if fresh:
                x = _event(a.hooks, "take", a.seed)
                _versions(x, created)
                check(x["evicted"] == list(a.evicted) and x["refs"] == [0]*len(created)
                      and x["after"] == [1]*len(created), "eviction callback")
        if self.ledger is not None:
            self.ledger["allocations"].append(dict(at=at, seed=a.seed, idle_before=prior_free,
                idle_hits=prior_free-len(self.queue)-n, fresh=[v.ident for v in created],
                victims=old, queue_after=self.queue.copy()))

    def _publish(self, a, mark, start):
        c, owned = self.t.calls[a.seed], self.active[a.seed]
        made = []
        for depth in range(start//16, a.end//16):
            v = owned[depth]
            check(v.key is None and v.seed == a.seed, "duplicate publish of same version")
            v.full, v.key = mark, c.path[depth]
            copies = self.by_key.setdefault(v.key, {})
            self.counters["duplicate_publications"] += int(bool(copies))
            copies[v.slot] = v
            made.append(v)
        if self.probe:
            if made:
                x = _event(a.hooks, "complete", a.seed)
                _versions(x, made)
                check(x["start"] == start//16, "publication depth")
            else:
                check(not any(x["slots"] for x in a.hooks.get("complete", ())), "extra publish")
        if made and self.ledger is not None:
            self.ledger["completions"].append(dict(at=mark, seed=a.seed,
                full=[[v.slot, v.generation, v.depth, v.key] for v in made]))

    def _release(self, step, at, row, signal):
        c = self.t.calls[row["seed"]]
        owned = self.active.pop(c.seed)
        check((c.identity, c.turn) not in self.completed, "duplicate release")
        hist = History(c, step, tuple(owned[:len(c.path)]))
        self.completed[c.identity, c.turn] = hist
        if c.turn == 1:
            self.pending.append(hist)
        zero = []
        refs = [v.refs for v in owned]
        for v in reversed(owned):
            check(v.refs > 0 and v is self.slots[v.slot], "invalid live version")
            v.refs -= 1
            if not v.refs:
                v.idle = at
                zero.append(v.slot)
        self.queue.extend(zero)
        if self.probe:
            check(signal["before"] == self.queue, "release before treatment")
        guard = dict(turn=c.turn, **self._reorder(step))
        if self.verify:
            check(row["released"] == len(zero) and
                  all(row["guard6"].get(k) == v for k, v in guard.items()),
                  f"release or protection at {at}")
        if self.probe:
            _versions(signal, owned)
            check(signal["refs"] == refs and signal["after"] == [v.refs for v in owned] and
                  signal["zero"] == zero and signal["queue"] == self.queue and
                  signal["pending"] == [h.call.seed for h in self.pending] and
                  row["guard6"]["mode"] == self.mode, f"physical release at {at}")
        self.states[at] = tuple(self.queue)
        self.events[at] = dict(seed=c.seed, stage="release", free_after=len(self.queue))
        if self.ledger is not None:
            self.ledger["releases"].append(dict(seed=c.seed, at=at, free_order=zero,
                refs=[[v.slot, v.generation, v.refs+1, v.refs] for v in owned],
                queue_after=self.queue.copy(), guard=guard))
        check(len(set(self.queue)) == len(self.queue) and
              set(self.queue) == set(self.t.initial) - {s for s,v in self.slots.items() if v.refs},
              "free-list membership")

    def frame(self, frame):
        row, i = frame.row, frame.index
        for seed in frame.arrivals:
            self.arrive(seed)
        self.before = {a.seed: matching(self.t.calls[a.seed].query, self.by_key)
                       for a in frame.actions if a.first and self.t.calls[a.seed].turn == 2}
        self.count = Counter()
        width = prefill = 0
        for k, a in enumerate(frame.actions):
            at = i, a.pos
            free = len(self.queue)
            start = self._lookup(a, at) if a.first else a.begin
            check(start < a.end, f"prefix past fixed logical end at {i}/{k}")
            width += a.end-start
            prefill += max(0, min(a.end, self.t.calls[a.seed].prompt)-start)
            need = (a.end+15)//16-len(self.active[a.seed])
            if a.pos >= 0:
                self._take(a, at, need, free)
            else:
                check(not need and not a.first, "changed allocation boundary")
            if a.end//16 > start//16 or self.probe:
                # This step may finish a block without allocating a new one.
                self._publish(a, (i, k), start)
        check(0 < width <= 2048, f"per-step budget at {i}")
        self.widths.append(width)
        self.free_min = min(self.free_min, len(self.queue))
        self.counters.update(self.count)
        self.counters["prefill"] += prefill
        if self.verify:
            check(len(self.active) == row["running"] and len(self.queue) == row["free"]
                  and len(self.waiting) == row["waiting"] and row["prefill"] == prefill
                  and row["scheduled"] == width and all(row[k] == self.count[k] for k in
                  ("evicted", "evicted_same", "allocated", "hits_live", "hits_idle")),
                  f"physical or token balance at step {i}")
        # Releases follow every scheduled task; pos indexes nonempty blocks on
        # take events, followed by releases numbered in the observed order.
        for k, pair in enumerate(frame.releases, len(frame.actions)):
            self._release(i, (i, k), *pair)

    def run(self):
        for frame in self.t.frames:
            self.frame(frame)
        check(not self.active and not self.waiting and len(self.queue) == self.t.size and
              len(self.completed) == len(self.t.calls), "window not drained")
        self.refill = sum(q.refill for q in self.lookups.values())
        return self

    def summary(self):
        return dict(refill=self.refill, peak=max(self.widths), scheduled=sum(self.widths),
                    min_free=self.free_min, lost_versions=len(self.losses),
                    same_step_loss=len(self.handoffs),
                    same_step_tokens=sum(16*(h["before"]-h["after"]) for h in self.handoffs),
                    **{k:self.counters[k] for k in
                       ("prefill", "reorders", "head_changes", "hits_idle", "hits_live", "allocated",
                        "evicted_same", "other_version_hits", "duplicate_publications", "tail_hits",
                        "resident_suffix_misses", "same_step_gains", "marked_orders", "marked_swaps")})
