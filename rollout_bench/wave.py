"""Experimental finite-burst extension of Adaptive with an early-release estimate."""
from __future__ import annotations

from math import ceil

from .adaptive import Adaptive, budget, key


def release_plan(ready, limit, capacity, size):
    """Try two equal-duration short waves under a single-block skew allowance.

    All non-short calls start together. Estimate their largest concurrent charge
    before all short calls drain, then check their full upper bounds separately.
    The hard limit remains the engine's. No EOS or output-length prediction.
    """
    if not ready or len(ready) > limit or any(s.turn != 1 or s.observations for s in ready):
        return None
    if len({len(s.prompt) for s in ready}) != 1:
        return None
    # Prefix-local work belongs to the original policy.
    if len({tuple(s.prompt[:size]) for s in ready}) != len(ready):
        return None
    L = len(ready[0].prompt)
    if L <= size:
        return None
    lengths = [budget(s) for s in ready]
    smallest = min(lengths)
    longer = [b for b in lengths if b > smallest]
    count = len(lengths)-len(longer)
    if count < 2 or not longer or min(longer) < 2*smallest:
        return None
    def charge(length):
        return ceil((L+length-1)/size)
    full = sum(map(charge, longer))
    private = charge(smallest)
    if full > capacity or full+private*count <= capacity:
        return None
    for width in range(count, (count+1)//2-1, -1):
        waves = ceil(count/width)
        # One extra block of decode progress is allowed for each longer call.
        bound = sum(charge(min(b, waves*smallest+size)) for b in longer) + width*private
        if bound <= capacity and full+width*private > capacity:
            return dict(width=width, waves=waves, long_count=len(longer),
                        estimate=max(bound,full), full=full+width*private)
    return None


class Wave(Adaptive):
    """Reuse Adaptive verbatim on unchanged routes. Keep the successful tool gate."""

    def _start(self, ready, paths, costs):
        route = super()._start(ready, paths, costs)
        if self.history and len(ready) <= self.limit:
            demand = len(set().union(*paths)) + sum(
                c-len(p) for c,p in zip(costs,paths))
            if demand <= self.usable_blocks:
                self.history = False
        return route

    def choose_at(self, ready, active, now, sleepers=0):
        if not ready:
            return None
        if self.route is None and not active and not sleepers and self.share_prefix:
            self.plan = release_plan(ready, self.limit, self.usable_blocks, self.block_size)
            if self.plan:
                paths = [self.index.path(s) for s in ready]
                self._start(ready, paths, [self._blocks(s) for s in ready])
                self.route = "wave"
        if self.route != "wave":
            return super().choose_at(ready,active,now,sleepers)
        if sleepers or any(key(s)[0] not in self.known or s.turn != 1 for s in ready):
            self.route = "reserve"
            return super().choose_at(ready,active,now,sleepers)
        idx = self.index
        idx.sync(active)
        prices = [self._blocks(s) for s in ready]
        ranked = sorted(range(len(ready)), key=lambda i: -budget(ready[i]))
        span = next((i for i in ranked if prices[i]+idx.reserved <= self.usable_blocks), None)
        chosen = ranked[0]
        if budget(ready[chosen]) == self.low and sum(
                budget(s) == self.low for s in active) >= self.plan["width"]:
            chosen = None
        waits = [round(1000*(now-self.since.setdefault(key(s), now)),3) for s in ready]
        self.max_wait = max(self.max_wait,max(waits))
        reason = "wave_wait" if chosen is None else "wave"
        self.reasons[reason] += 1
        self.last = dict(reserved=idx.reserved, span=span, live=span,
                         span_cost=prices[span] if span is not None else None,
                         live_cost=prices[span] if span is not None else None, reason=reason,
                         waiting_ms=max(waits), skips=max(self.skips[key(s)] for s in ready),
                         sleepers=sleepers, **self.plan)
        if chosen is None:
            self.deferrals += 1
            return None
        self.last.update(cost=prices[chosen], hits=0, selected_wait_ms=waits[chosen],
                         bypassed=self.skips[key(ready[chosen])])
        for s in ready[:chosen]:
            self.skips[key(s)] += 1
            self.max_skips = max(self.max_skips,self.skips[key(s)])
        self.admitted += 1
        self.backfills += int(chosen > 0)
        self.native_peak = max(self.native_peak,idx.reserved+prices[chosen])
        return chosen
