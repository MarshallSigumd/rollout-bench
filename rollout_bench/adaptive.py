"""Pressure-aware selection over ready tasks. No future output or reward is read."""
from __future__ import annotations

from collections import Counter

from .admission import Admission


def key(s):
    return s.trajectory.id, s.turn


def budget(s):
    return s.trajectory.budgets[s.turn-1]


class PrefixIndex:
    """Intern full paths by (parent, block). Only live references give a hit."""

    def __init__(self, capacity):
        self.capacity = capacity
        self.nodes = {}
        self.paths = {}
        self.live = {}
        self.refs = Counter()
        self.reserved = 0

    def path(self, state):
        tag = key(state)
        if tag not in self.paths:
            edges = []
            parent = 0
            b = self.capacity.block_size
            if self.capacity.share_prefix:
                for end in range(b, len(state.prompt), b):
                    part = tuple(state.prompt[end-b:end])
                    parent = self.nodes.setdefault((parent, part), len(self.nodes)+1)
                    edges.append(parent)
            self.paths[tag] = tuple(edges)
        return self.paths[tag]

    def sync(self, active):
        current = {key(s): s for s in active}
        for tag in self.live.keys()-current.keys():
            path, blocks = self.live.pop(tag)
            self.reserved -= blocks-len(path)
            for node in path:
                self.refs[node] -= 1
                if not self.refs[node]:
                    self.reserved -= 1
                    del self.refs[node]
        for tag in current.keys()-self.live.keys():
            state = current[tag]
            path, blocks = self.path(state), self.capacity._blocks(state)
            self.live[tag] = path, blocks
            self.reserved += blocks-self.hits(path)
            self.refs.update(path)

    def hits(self, path):
        if not path or not self.refs:
            return 0
        if path[-1] in self.refs:
            return len(path)
        # A live node always has live ancestors.
        lo, hi = 0, len(path)
        while lo < hi:
            mid = (lo+hi)//2
            if path[mid] in self.refs:
                lo = mid+1
            else:
                hi = mid
        return lo


class Adaptive(Admission):
    """Finite bursts. A FIFO window always retains the native engine's hard limit.

    gate = pressure gate only. fair adds bounded overtaking and short-task lanes.
    adaptive also limits first-turn cohorts that can displace returning histories.
    static is a separate reference ordering by question, without live matching.
    """

    def __init__(self, pool, size, apc, concurrency, mode="adaptive", *, overlap=True):
        super().__init__(pool, size, apc)
        if mode not in ("adaptive", "fair", "gate", "static") or concurrency <= 0:
            raise ValueError("Invalid mode or concurrency")
        self.mode, self.limit = mode, concurrency
        self.overlap = overlap
        self.fair = mode in ("adaptive", "fair")
        self.index = PrefixIndex(self)
        self.skips = Counter()
        self.since = {}
        self.reasons = Counter()
        self.route = None
        self.last = {}
        self.max_skips = self.max_wait = self.native_peak = 0
        self.moves = self.gained = 0

    def _start(self, ready, paths, costs):
        self.known = {key(s)[0] for s in ready}
        self.stream = False
        self.high = max(map(budget, ready))
        self.low = min(map(budget, ready))
        self.mixed = self.high > self.low
        self.multi = any(s.observations for s in ready)
        self.history = self.mode == "adaptive" and self.multi and self.share_prefix
        if self.mode == "static":
            return "static"
        if self.multi or self.mixed or not self.share_prefix:
            return "reserve"
        # Finite burst: assess repeat locality using complete visible prompt paths.
        ends = [p[-1] if p else None for p in paths]
        if len(set(ends)) == len(ends) or not any(ends):
            return "unique"
        runs = sum(i == 0 or k != ends[i-1] for i, k in enumerate(ends))
        if runs == len(set(ends)):
            return "clustered"
        # Upper bound for any concurrency-sized subset, accounting for shared edges.
        bound = len(set().union(*paths)) + sum(sorted(
            (b-len(p) for b,p in zip(costs,paths)), reverse=True)[:self.limit])
        return "room" if bound <= self.usable_blocks else "reserve"

    def choose_at(self, ready, active, now, sleepers=0):
        if not ready:
            return None
        idx = self.index
        idx.sync(active)
        paths = [idx.path(s) for s in ready]
        blocks = [self._blocks(s) for s in ready]
        if self.route is None:
            self.route = self._start(ready, paths, blocks)
        # A new arrival invalidates the finite-burst proof. Account for every
        # already issued job before admitting more, even after native FIFO.
        new = [s for s in ready if s.turn == 1 and key(s)[0] not in self.known]
        if new and self.mode != "static":
            self.known.update(key(s)[0] for s in new)
            self.stream = True
            self.high = max(self.high, max(map(budget, new)))
            self.low = min(self.low, min(map(budget, new)))
            self.mixed = self.high != self.low
            self.multi |= any(s.observations for s in new)
            self.history = self.mode == "adaptive" and self.multi and self.share_prefix
            self.route = "reserve"
        hits = [idx.hits(path) for path in paths]
        cost = [n-h for n,h in zip(blocks,hits)]
        free = self.usable_blocks-idx.reserved
        waits = [round(1000*(now-self.since.setdefault(key(s), now)), 3) for s in ready]
        self.max_wait = max(self.max_wait, max(waits))
        feasible = [i for i,c in enumerate(cost) if c <= free]
        def rank(i):
            return (0,0,i) if ready[i].turn > 1 else (1,-budget(ready[i]),i)
        span = min(feasible, key=rank, default=None)
        live = min(feasible, key=lambda i: (0,0,0,i) if ready[i].turn > 1 else
                   (1,-hits[i],-budget(ready[i]),i), default=None)

        def forecast(i):
            # Greedy feasible count for the remaining slots if i goes first.
            if i is None:
                return None
            room = free-cost[i]
            count = 1
            if count < self.limit-len(active) and room > 0:
                extra = set(paths[i])
                for j in sorted(feasible, key=lambda j: (cost[j],j)):
                    if count == self.limit-len(active):
                        break
                    if j == i:
                        continue
                    price = cost[j]-sum(e in extra for e in paths[j][hits[j]:])
                    if price <= room:
                        extra.update(paths[j])
                        count += 1
                        room -= price
            return count
        a = forecast(span)
        b = a if live == span else forecast(live)
        chosen, why = span, "span" if span is not None else "full"
        if self.route == "static":
            chosen = min(feasible, key=lambda i: (ready[i].turn == 1,
                         ready[i].trajectory.group_id,i), default=None)
            why = "static" if chosen is not None else "full"
        elif self.route != "reserve":
            chosen, why = 0, self.route
        elif span is not None:
            if ready[span].turn > 1:
                why = "resume"
            elif live != span and b > a:
                chosen, why = live, "parallel"
            elif live != span and b == a and hits[live]-hits[span] >= 4:
                chosen, why = live, "prefill"
            elif self.fair and self.mixed:
                # Start critical jobs immediately. Fill their slack with short jobs
                # before admitting medium budgets that would delay the entire short tail.
                def lane(i):
                    length = budget(ready[i])
                    return (0,-length,i) if length*4 >= self.high*3 else (1,length,i)
                chosen = min(feasible, key=lane)
                why = "lane" if chosen != span else "critical"
            if self.fair and (self.mixed or self.stream) and ready[span].turn == 1:
                aged = [i for i,s in enumerate(ready)
                        if self.skips[key(s)] >= self.limit or waits[i] >= 1800]
                if aged:
                    head = max(aged, key=lambda i: (waits[i], self.skips[key(ready[i])], -i))
                    chosen = head if head in feasible else None
                    why = "age" if chosen is not None else "drain"
            if self.history and chosen is not None and ready[chosen].turn == 1:
                # Cap unfinished histories by their private first-turn footprint.
                # Once all sleepers are back their current KV is already in
                # idx.reserved. Admit more first turns in any remaining space.
                first = sum(s.turn == 1 for s in active)
                pending = first + sleepers
                if not self.overlap or sleepers:
                    pending += sum(s.turn > 1 for s in active)
                space = max(1, self.usable_blocks // max(1, blocks[chosen]))
                if pending >= space and (active or sleepers):
                    chosen, why = None, "history"
        self.reasons[why] += 1
        self.last = dict(reserved=idx.reserved, span=span, live=live, span_fit=a, live_fit=b,
                         span_cost=cost[span] if span is not None else None,
                         live_cost=cost[live] if live is not None else None,
                         waiting_ms=max(waits), skips=max(self.skips[key(s)] for s in ready),
                         reason=why, sleepers=sleepers)
        if chosen is None:
            self.deferrals += 1
            return None
        self.last.update(cost=cost[chosen], hits=hits[chosen],
                         selected_wait_ms=waits[chosen], bypassed=self.skips[key(ready[chosen])])
        for s in ready[:chosen]:
            self.skips[key(s)] += 1
            self.max_skips = max(self.max_skips, self.skips[key(s)])
        self.admitted += 1
        self.backfills += int(chosen > 0)
        if why in ("parallel", "prefill"):
            self.moves += 1
            self.gained += hits[chosen]-hits[span]
        total = idx.reserved+cost[chosen]
        if self.route in ("reserve","static"):
            if total > self.usable_blocks:
                raise RuntimeError("unexpected overcommit")
            self.reserved_peak = max(self.reserved_peak, total)
        else:
            self.native_peak = max(self.native_peak, total)
        self.shared_peak = max(self.shared_peak, hits[chosen] + sum(self._blocks(s)
                               for s in active) - idx.reserved)
        return chosen

    def stats(self):
        return dict(super().stats(), route=self.route, native_demand_peak=self.native_peak,
                    max_bypassed=self.max_skips, max_observed_wait_ms=self.max_wait,
                    affinity_moves=self.moves, extra_live_matches=self.gained,
                    reasons=dict(self.reasons))
