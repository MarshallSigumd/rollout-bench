"""Round seven, independent controls for group width and mixed arrivals.

All choices are indices in the caller's *current* queue.  Re-evaluate after
one submission.  Only SortedNative delegates capacity entirely to the engine.
The remaining policies never credit a predicted completion against KV demand.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from math import isfinite

from .adaptive import PrefixIndex, budget, key
from .admission import Admission
from .tide import factory6


WIDTH = ("width7", "norelease7", "nomargin7", "whole7", "nosibling7")
P2 = ("sorted7", "full7", *WIDTH)
P3 = ("neutral7", "short7", "age7", "fill7")
SECONDARY7 = P2 + P3


def factory(arm, pool, apc, spec, *, pilot=False):
    if arm == "sorted7":
        return SortedNative(spec.concurrency)
    if arm in SECONDARY7:
        return Bounded(pool, apc == "on", spec.concurrency, arm)
    return factory6(arm, pool, apc, spec, pilot=pilot)


class SortedNative:
    """Sort only arrived tasks, inside the timed decision, with stable ties."""
    def __init__(self, limit):
        self.limit = limit
        self.moves = self.count = 0
        self.last = {}

    def choose_at(self, ready, active, now, sleepers=0):
        order = sorted(range(len(ready)),
                       key=lambda i: (ready[i].turn == 1, ready[i].trajectory.group_id))
        i = order[0] if order and len(active) < self.limit else None
        self.last = dict(reason="sorted_native", action7=i, order7=order,
                         shadows7={"baseline": 0 if i is not None else None})
        self.count += int(i is not None)
        self.moves += int(i is not None and i != 0)
        return i

    def stats(self):
        return dict(route="sorted7", moves=self.moves, admission_admitted=self.count)


class Bounded(Admission):
    """Use a single hard ledger for all capacity and priority comparisons."""
    def __init__(self, pool, share, limit, mode):
        super().__init__(pool, 16, share)
        if mode not in WIDTH + P3 + ("full7",) or limit < 1:
            raise ValueError("invalid bounded admission")
        self.limit, self.mode = limit, mode
        self.index = PrefixIndex(self)
        self.snapshot = None
        self.since, self.progress = {}, {}
        self.skips = Counter()
        self.reasons = Counter()
        self.preempted = False
        self.high_budget = 0
        self.filler = None
        self.last = {}

    def observe(self, snapshot, sleepers):
        self.snapshot = snapshot

    def _family(self, s):
        # Include the private end in identity checks. It never reduces cost.
        path = self.index.path(s)
        return (path[-1], tuple(s.prompt[16*len(path):])) if path else key(s)

    def _progress(self, active):
        snap = self.snapshot or {}
        seen = snap.get("progress", {})
        used, age, pre = (snap.get(k) for k in ("used", "age_ms", "preemptions"))
        self.preempted |= type(pre) is int and pre > 0
        valid = (not self.preempted and type(pre) is int and pre == 0
                 and type(used) is int and 0 <= used <= self.usable_blocks
                 and type(age) in (float, int) and isfinite(age) and 0 <= age <= 150
                 and isinstance(seen, dict) and set(seen) <= {key(s)[0] for s in active})
        if not isinstance(seen, dict):
            seen = {}
        values = [seen.get(key(s)[0]) for s in active]
        labels = []
        for s, n in zip(active, values):
            if key(s)[0] not in seen:
                state = "missing"
            elif type(n) is not int or not 0 <= n < budget(s):
                state = "invalid"
            elif n < self.progress.get(key(s), 0):
                state = "regressed"
            else:
                state = "decode" if n else "reported_zero"
                if valid:
                    self.progress[key(s)] = n
            labels.append(state)
        # Neither a missing ID nor zero confirms a decode stream.
        trusted = bool(valid and active and used and all(v == "decode" for v in labels))
        if trusted:
            # A "released" publication can lag the next scheduler pass by
            # one position. Even at that lower bound, all decode streams
            # must fit in the measured live allocation.
            low = len(self.index.refs) + sum(
                (len(s.prompt)+n+14)//16-len(self.index.path(s))
                for s,n in zip(active, values))
            trusted = used >= low
        return trusted, values, labels

    def _boundary(self, active, progress, trusted):
        if not trusted:
            used = (self.snapshot or {}).get("used")
            unexplained = (max(0, used-self.index.reserved) if active and
                           type(used) is int and 0 <= used <= self.usable_blocks else 0)
            return None, None, unexplained
        remaining = defaultdict(list)
        model = 0
        for s, p in zip(active, progress):
            remaining[self._family(s)].append(budget(s)-p)
            model += (len(s.prompt)+p+15)//16-len(self.index.path(s))
        excess = max(0, self.snapshot["used"]-model-len(self.index.refs))
        # First individual release for filling, first complete group for width.
        return (min(min(v) for v in remaining.values()),
                min(max(v) for v in remaining.values()), excess)

    def choose_at(self, ready, active, now, sleepers=0):
        if not ready:
            return None
        idx = self.index
        idx.sync(active)
        live = {key(s) for s in active}
        if self.filler not in live:
            self.filler = None
        valid, progress, states = self._progress(active)
        first, horizon, extra = self._boundary(active, progress, valid)
        paths = [idx.path(s) for s in ready]
        hits = [idx.hits(p) for p in paths]
        costs = [self._blocks(s) for s in ready]
        full = [idx.reserved+b-h for b, h in zip(costs, hits)]
        b = [budget(s) for s in ready]
        self.high_budget = max(self.high_budget, *b, *(budget(s) for s in active))
        waits = [max(0., (now-self.since.setdefault(key(s), now))*1000) for s in ready]
        room = self.limit-len(active)
        hard = [i for i,v in enumerate(full) if v+extra <= self.usable_blocks and room > 0]
        fifo = next(iter(hard), None)
        # Keep the same capacity rule while changing only queue order.
        longest = min(hard, key=lambda i: (-b[i], i), default=None)
        actions = {"full7": fifo, "longest": longest}
        fit = hard
        details = {}
        if self.mode in WIDTH:
            fit, details = self._width(ready, active, paths, costs, full, hard, room,
                                       progress, horizon, extra, actions)
        elif self.mode in P3:
            details = self._mixed(ready, active, b, waits, hard, longest, first, actions)
        i = actions[self.mode]
        why = ("hard_wait" if not hard else "width_wait" if i is None else
               "fill" if self.mode == "fill7" and i != longest else self.mode)
        self.last = dict(reason=why, route7=self.mode, reserved=idx.reserved,
                         action7=i, fit7=fit, hard7=hard, shadows7=actions,
                         candidates=list(zip(full, hits)), progress7=progress,
                         states7=states, fresh=valid, excess=extra, used=(self.snapshot or {}).get("used"),
                         release_steps=first, group_steps7=horizon, waits_ms7=waits,
                         skipped7=[self.skips[key(s)] for s in ready], **details)
        self.reasons[why] += 1
        if i is None:
            self.deferrals += 1
            return None
        if i not in hard:
            raise RuntimeError("admission outside complete live budget")
        self.last.update(full=full[i], hits=hits[i], charged7=full[i]+extra)
        self.reserved_peak = max(self.reserved_peak, full[i]+extra)
        self.shared_peak = max(self.shared_peak, sum(self._blocks(s) for s in active)
                               - idx.reserved + hits[i])
        self.admitted += 1
        self.backfills += int(i > 0)
        for s in ready[:i]:
            self.skips[key(s)] += 1
        if why == "fill":
            self.filler = key(ready[i])
        return i

    def _width(self, ready, active, paths, costs, full, hard, room, progress,
               horizon, extra, actions):
        groups = defaultdict(list)
        for i,s in enumerate(ready):
            groups[self._family(s)].append(i)
        active_groups = {self._family(s) for s in active}
        admitted = {m: [] for m in WIDTH}
        rows = [None]*len(ready)
        projected = None
        if horizon is not None:
            # Retain even members projected to finish earlier. Allow one
            # position of sampling skew. No future slot enters the ledger.
            projected = extra + len(self.index.refs) + sum(
                (len(s.prompt)+min(budget(s)-1, p+horizon+1)+15)//16
                - len(self.index.path(s)) for s,p in zip(active, progress))
        for family, members in groups.items():
            same = family in active_groups
            opening = bool(active and not same)
            # This is a hypothetical all-ready fit test only. No second
            # member is committed. Every real issue re-enters choose_at.
            first = members[0]
            group_full = full[first] + sum(costs[j]-len(paths[j]) for j in members[1:])
            partial = len(members) > room or group_full+extra > self.usable_blocks
            # One private decode block of soft headroom per waiting sibling.
            margin = len(members)-1 if partial else 0
            for i in members:
                peak = None
                if projected is not None:
                    q = min(budget(ready[i])-1, horizon+1)
                    peak = projected + (len(ready[i].prompt)+q+15)//16 - self.index.hits(paths[i])
                rows[i] = dict(sibling=same, members=len(members), whole=group_full,
                               partial=partial, margin=margin, peak=peak)
                if i not in hard:
                    continue
                for mode in WIDTH:
                    if opening:
                        if horizon is None or peak > self.usable_blocks:
                            continue
                        if mode != "norelease7" and horizon > self.block_size:
                            continue
                        if mode == "whole7" and partial:
                            continue
                        if mode != "nomargin7" and full[i]+extra+margin > self.usable_blocks:
                            continue
                    admitted[mode].append(i)
        for mode, candidates in admitted.items():
            candidates.sort()
            actions[mode] = min(candidates,
                    key=lambda i: (mode != "nosibling7" and not rows[i]["sibling"], i),
                    default=None)
        return admitted[self.mode], dict(width7=rows)

    def _mixed(self, ready, active, lengths, waits, hard, longest, first, actions):
        # No profiling or look-ahead. The highest budget is a running maximum
        # over observed calls only. Scale promotions inversely with length.
        score = [n + (int(t//50)*16*self.high_budget)//n for n,t in zip(lengths, waits)]
        actions.update(neutral7=actions["full7"],
                       short7=min(hard, key=lambda j: (lengths[j], j), default=None),
                       age7=min(hard, key=lambda j: (-score[j], j), default=None))
        # Fill only during confirmed decode. Leave a step for launch skew,
        # and enough room for the complete prefill in the 2,048-token step.
        # The predicted non-delay concerns steps, not wall-clock time.
        fills = []
        if first is not None and self.filler is None and longest is not None:
            fills = [j for j in hard if lengths[j] < lengths[longest]
                     and lengths[j]+1 <= first and len(ready[j].prompt)+len(active) <= 2048]
        actions["fill7"] = min(fills, key=lambda j: (lengths[j], j), default=longest)
        return dict(age_score7=score, fills7=fills, filler7=self.filler)

    def stats(self):
        return dict(super().stats(), route=self.mode, reasons=dict(self.reasons),
                    max_bypassed=max(self.skips.values(), default=0))
