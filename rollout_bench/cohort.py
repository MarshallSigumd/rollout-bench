"""Block-aware admission for visible rollout cohorts, with four independent switches.

All decisions are local to one window. The scheduler receives exactly the same
budgets as each comparator. A prediction affects launch order only. vLLM owns
physical allocation and may preempt an inaccurate forecast.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from math import ceil, isfinite

from .adaptive import PrefixIndex, budget, key
from .admission import Admission


class Cohort(Admission):
    """Re-evaluate live path and release costs on each completion or arrival.

    observe() is deliberately separate from choose_at(): replay can supply the
    exact physical measurement, including its age, with no clock or device I/O.
    Unobserved/stale windows use whole-budget reservation. The sole exception to
    *predicted* fit is an opt-in cold launch of two tightly bounded groups.
    """
    MODES = ("cohort", "no_group", "no_release", "no_fair", "no_history")
    MAX_AGE_MS = 150

    def __init__(self, pool, size, apc, concurrency, mode="cohort", *, pilot=False):
        super().__init__(pool, size, apc)
        if type(concurrency) is not int or concurrency < 1 or mode not in self.MODES:
            raise ValueError("invalid concurrency or cohort mode")
        self.mode, self.limit = mode, concurrency
        self.pilot = pilot
        self.group = mode != "no_group" and apc
        self.release = mode != "no_release"
        self.fair = mode != "no_fair"
        self.protect = mode != "no_history" and apc
        self.index = PrefixIndex(self)
        self.snapshot = None
        self.sleeping = ()
        self.since = {}
        self.issued = {}
        self.idle_at = None
        self.skips = Counter()
        self.reasons = Counter()
        self.known = set()
        self.route = None
        self.last = {}
        self.burst = set()
        self.preemptions = 0
        self.drain = False
        self.stream = False
        self.history = False
        self.mixed = False
        self.native_peak = self.max_skips = self.max_wait = 0
        self.moves = self.gained = self.cold = self.overlaps = self.fallbacks = 0

    def observe(self, snapshot, sleeping_states):
        """Supply used blocks, cumulative preemptions, generated counts and age."""
        self.snapshot = snapshot
        self.sleeping = tuple(sleeping_states)

    def _charge(self, s, generated):
        # Only budget-1 generated tokens are ever forwarded.
        return (len(s.prompt) + min(generated, budget(s)-1) +
                self.block_size-1) // self.block_size

    def _measure(self, active, now):
        data = self.snapshot or {}
        used, age = data.get("used"), data.get("age_ms")
        pre, seen = data.get("preemptions"), data.get("progress", {})
        # An idle server publishes no new sample until it has scheduled the
        # first request. Retain a confirmed idle reading for one short burst
        # only, never for already running, reported or older requests.
        valid = (type(used) is int and 0 <= used <= self.usable_blocks and
                 type(age) in (float, int) and isfinite(age) and age >= 0
                 and type(pre) is int and pre >= self.preemptions and isinstance(seen, dict))
        empty = valid and used == 0 and not seen
        if not empty:
            self.idle_at = None
        elif not active and age <= self.MAX_AGE_MS:
            self.idle_at = now
        confirmed = (empty and self.idle_at is not None and
                     0 <= now-self.idle_at <= self.MAX_AGE_MS/1000 and
                     all(self.issued.get(key(s), -1) >= self.idle_at for s in active))
        fresh = valid and (age <= self.MAX_AGE_MS or confirmed)
        if fresh:
            if pre > self.preemptions:
                self.burst.clear()
                self.drain = True
            self.preemptions = pre
        progress = []
        for s in active:
            done = seen.get(s.trajectory.id) if fresh else None
            if done is None and now-self.issued.get(key(s), -1) <= self.MAX_AGE_MS / 1000:
                # A call just submitted may not have reached the engine yet.
                done = 0
            if type(done) is not int or not 0 <= done <= budget(s):
                fresh = False
                done = 0
            progress.append(done)
        if not fresh:
            self.burst.clear()
            self.fallbacks += 1
        return fresh, progress

    def _open(self, ready, active, paths, blocks, cold):
        self.known = {s.trajectory.id for s in ready+active}
        self.mixed = len({budget(s) for s in ready+active}) > 1
        first = len(set().union(*paths)) + sum(c-len(p) for c,p in zip(blocks, paths))
        self.history = (self.protect and any(s.observations for s in ready+active)
                        and (first > self.usable_blocks or len(ready) > self.limit or bool(active)))
        ends = [p[-1] if p else None for p in paths]
        multi = any(s.observations or s.turn > 1 for s in ready+active)
        runs = [i for i,k in enumerate(ends) if i == 0 or ends[i-1] != k]
        clustered = (self.group and all(ends) and len(runs) == len(set(ends))
                     and len(runs) < len(ready))
        self.route = ("history" if multi else "mixed" if self.mixed else
                      "clustered" if clustered else "shared" if self.group else "reserve")
        if (not cold or not self.release or self.route != "clustered" or len(runs) < 2 or
                len({len(s.prompt) for s in ready}) != 1):
            return
        # One bounded exploration per burst. Both groups must fit through
        # prefill and the first full block of decode. Forbid spill when more
        # than one whole group already fits, or total oversubscription would
        # exceed a third. This branch is reported separately from safe fits.
        split = runs[1]
        count = runs[2] if len(runs) > 2 else len(ready)
        if min(split, count-split) < 2 or count > self.limit:
            return
        private = sum(len(p) for p in paths[:count])-len(set().union(*paths[:count]))
        full = sum(blocks[:count])-private
        start = sum(self._charge(s, self.block_size) for s in ready[:count])-private
        if (start <= self.usable_blocks < full and 3*full <= 4*self.usable_blocks
                and blocks[0]+sum(b-len(p) for b,p in zip(blocks[1:split],paths[1:split]))
                <= self.usable_blocks):
            self.burst = {key(s) for s in ready[:count]}

    def _sleep_cost(self, work, paths):
        # Only completed, reusable history blocks are protected. Do not
        # consult a sleeping request's observation or next generation budget.
        idx, size = self.index, self.block_size
        dormant = set()
        for s in work:
            stop = max(0, (s.history-1)//size)
            parent = 0
            for i in range(stop):
                edge = (parent,tuple(s.prompt[i*size:(i+1)*size]))
                parent = idx.nodes.setdefault(edge,len(idx.nodes)+1)
                dormant.add(parent)
        dormant.difference_update(idx.refs)
        return len(dormant), [sum(e in dormant for e in p) for p in paths]

    def _timeline(self, active, progress, used, cuts):
        """Upper charges at discrete release boundaries, plus observed excess.

        Assume one decode token per step for ongoing synchronous calls. Account
        for launch skew in the candidate projection. A measured occupancy above
        the path model is charged as non-reusable during the forecast.
        """
        idx = self.index
        remaining = [max(1, budget(s)-n) for s,n in zip(active,progress)]
        paths = [idx.path(s) for s in active]
        shared = sum(map(len,paths))-len(idx.refs)
        floor = sum(self._charge(s,n) for s,n in zip(active,progress))-shared
        extra = max(0, used-floor) if active else 0
        bounds = []
        for step in sorted(set(remaining) | set(cuts)):
            held = set()
            blocks = extra
            for s,n,r,p in zip(active,progress,remaining,paths):
                if r < step:
                    continue
                blocks += self._charge(s,n+step+(self.block_size if self.mixed else 0))-len(p)
                held.update(p)
            bounds.append((step,blocks+len(held),held))
        return bounds, extra

    def _estimate(self, s, path, full, bounds):
        # A full block of extra skew protects mixed lengths. When all calls
        # share the same budget, reserve a quarter block for launch jitter.
        pad = self.block_size if self.mixed else max(1,self.block_size//4)
        peak = self._blocks(s)
        for step,held,refs in bounds:
            matches = sum(e in refs for e in path)
            peak = max(peak, held+self._charge(s, step+pad)-matches)
            if step >= budget(s):
                break
        return min(full,peak)

    def choose_at(self, ready, active, now, sleepers=0):
        if not ready:
            return None
        idx = self.index
        idx.sync(active)
        paths = [idx.path(s) for s in ready]
        blocks = [self._blocks(s) for s in ready]
        hits = [idx.hits(p) for p in paths]
        costs = [b-h for b,h in zip(blocks,hits)]
        full = [idx.reserved+c for c in costs]
        fresh, progress = self._measure(active, now)
        snap = self.snapshot or {}
        pool = self.usable_blocks
        if self.route is None:
            self._open(ready, active, paths, blocks,
                       fresh and not active and not sleepers and snap["used"] == 0)
        born = [s for s in ready if s.trajectory.id not in self.known]
        if born:
            self.known.update(s.trajectory.id for s in born)
            self.mixed |= len({budget(s) for s in ready+active}) > 1
            self.history |= self.protect and any(s.observations for s in born)
            self.stream = self.drain = True
            self.burst.clear()
        if self.drain and idx.reserved <= pool and not born:
            self.drain = False
        if self.burst and not self.burst.issubset(key(s) for s in ready):
            self.burst.clear()
        allow = (fresh and self.release and not self.drain and not born and
                 not sleepers and not any(s.turn > 1 or s.observations for s in ready+active))
        # Interleaved equal-length groups already fill the best compatible
        # subset. Preserve locality until the next full group fits.
        if not self.pilot and self.route == "shared" and not self.mixed:
            allow = False
        room = self.limit-len(active)
        waits = [round(1000*(now-self.since.setdefault(key(s),now)),3) for s in ready]
        self.max_wait = max(self.max_wait,max(waits))
        spans = [i for i,v in enumerate(full) if v <= pool]
        span = min(spans, key=lambda i: (ready[i].turn == 1,
                   -budget(ready[i]) if ready[i].turn == 1 else 0,i),default=None)
        live = min(spans, key=lambda i: (ready[i].turn == 1,-hits[i],-budget(ready[i]),i),
                   default=None)

        cuts = {budget(s) for s in ready}
        bounds, excess = self._timeline(active, progress, snap["used"], cuts) if fresh else ([],0)
        peaks = [self._estimate(s,p,f,bounds) if allow and f > pool else f
                 for s,p,f in zip(ready,paths,full)]
        # Account for unmodelled live allocation even with strict fits. A
        # drained client never blocks forever on an obsolete device sample.
        safe = [v+excess <= pool or (allow and v > pool and peaks[i] <= pool)
                for i,v in enumerate(full)]
        if not active:
            safe = [True]*len(ready)

        sleeping = list(self.sleeping) + [s for s in ready if s.turn > 1]
        hidden, recycled = self._sleep_cost(sleeping,paths) if self.history else (0,[0]*len(ready))
        blocked = set()
        if self.history and (active or sleepers):
            # Estimate extra private space to revisit each pending first turn.
            # Use the visible first-turn tail only. No future budgets, answers
            # or rewards are read. Longer tails have proportionally more room
            # to amortize the fixed overhead of tool observations.
            def growth(s):
                tail = (budget(s)+self.block_size-1)//self.block_size
                return max(2, min(3*tail, tail+2*self.block_size//3))
            growth_due = sum(growth(s) for s in active if s.turn == 1)
            if not self.pilot:
                # Dormant blocks cover the old input and answer, but not new
                # observation and decode blocks on a return. Estimate this
                # cost from the first turn alone. Avoid counting the live
                # portion of a common prefix twice.
                growth_due += sum(max(2, min(3*t, t+2*self.block_size//3))
                                  for t in ((s.history-len(s.trajectory.prompt_ids)
                                             +self.block_size-1)//self.block_size
                                            for s in sleeping))
            for i,s in enumerate(ready):
                if s.turn > 1:
                    continue
                price = hidden-recycled[i]+growth_due+growth(s)
                if (full[i]+price > pool or sleepers > len(self.sleeping)):
                    blocked.add(i)

        # Group by the entire shareable token path. Identity labels are never
        # used for matches. The suffix after the last full block stays private.
        ends = [p[-1] if p else None for p in paths]
        clusters = defaultdict(list)
        for i,end in enumerate(ends):
            clusters[end if self.group and end else -1-i].append(i)
        widths = [0]*len(ready)
        prices = [0]*len(ready)
        for members in clusters.values():
            available = pool-idx.reserved-excess
            count = spent = 0
            for j in sorted(members,key=costs.__getitem__):
                charge = costs[j] if not count else blocks[j]-len(paths[j])
                if spent+charge > available or count == room:
                    break
                spent += charge
                count += 1
            for j in members:
                widths[j], prices[j] = count, spent

        # Compare affordable cohorts by lanes gained per marginal block.
        # Keep a group's runnable siblings together. Long jobs start first in
        # a finite mix and short jobs occupy the slots they can release early.
        def rank(i):
            s = ready[i]
            if s.turn > 1:
                return (0,-hits[i] if self.group else 0,0,0,i)
            locality = hits[i] if self.group else 0
            density = widths[i]/prices[i] if self.group and prices[i] and widths[i] >= 2 else 0
            return (1,-locality,-density,-budget(s),i)

        admitted = [i for i,b in enumerate(safe) if b and i not in blocked]
        chosen = min(admitted, key=rank, default=None)
        why = "history" if blocked.intersection(spans) and not admitted else "full"
        if chosen is not None:
            why = ("resume" if ready[chosen].turn > 1 else "release" if full[chosen] > pool
                   else "sibling" if self.group and hits[chosen] else
                   "cohort" if widths[chosen] > 1 else "reserve")
        # A partial opening can repeat a long prefill without saving a wave.
        # Reserve the next whole cohort only when the current live set already
        # holds at least two such groups and equally sized waves suffice.
        if (not self.pilot and chosen is not None and self.group and not self.stream
                and self.route in ("shared","clustered") and not self.mixed and active
                and ends[chosen] and not self.burst and not sleepers):
            siblings = clusters[ends[chosen]]
            n = len(siblings)
            filled = len(active)
            if (n >= 2 and filled >= 2*n and 0 < widths[chosen] < n
                    and hits[chosen] < len(paths[chosen]) and filled % n == 0
                    and all(len(v)==n for v in clusters.values())
                    and ceil(len(ready)/filled)==ceil((len(ready)-widths[chosen])/filled)):
                chosen, why = None, "whole_group"
        # Only the original finite opening may explore a bounded two-group
        # overlap. It is revoked on stale measurements, arrivals or preemption.
        if self.burst and allow and key(ready[0]) in self.burst:
            chosen = 0
            why = "cold" if full[0] > pool else "cohort"
        if self.fair and (self.stream or self.mixed) and not any(s.turn > 1 for s in ready):
            aged = [i for i,s in enumerate(ready) if self.skips[key(s)] >= self.limit or
                    (waits[i] >= 1800 and self.skips[key(s)] > 0)]
            if aged:
                head = max(aged,key=lambda i:(waits[i],self.skips[key(ready[i])],-i))
                chosen = head if head in admitted else None
                why = "age" if chosen is not None else "drain"
        if room < 1:
            chosen, why = None, "slots"
        release = min((max(1,budget(s)-p) for s,p in zip(active,progress)),default=None)
        self.last = dict(
            reason=why, reserved=idx.reserved, span=span, live=live,
            span_cost=costs[span] if span is not None else None,
            live_cost=costs[live] if live is not None else None,
            waiting_ms=max(waits), skips=max(self.skips[key(s)] for s in ready),
            sleepers=sleepers, history_blocks=hidden, used=snap.get("used"),
            age_ms=snap.get("age_ms"), preemptions=self.preemptions, fresh=fresh,
            drain=self.drain, arrival=bool(born), excess=excess,
            release_steps=release if fresh else None,
            # In caller's ready order: marginal, live hits, projected peak,
            # full demand, group width/charge, dormant hits, held for history.
            candidates=[[costs[i],hits[i],peaks[i],full[i],widths[i],prices[i],
                         recycled[i],int(i in blocked)] for i in range(len(ready))])
        self.reasons[why] += 1
        if chosen is None:
            self.deferrals += 1
            return None
        i = chosen
        selected = key(ready[i])
        self.issued[selected] = now
        self.burst.discard(selected)
        self.last.update(cost=costs[i],hits=hits[i],full=full[i],estimate=peaks[i],
                         selected_wait_ms=waits[i],bypassed=self.skips[selected])
        for s in ready[:i]:
            self.skips[key(s)] += 1
            self.max_skips = max(self.max_skips,self.skips[key(s)])
        if span is not None and hits[i] > hits[span]:
            self.moves += 1
            self.gained += hits[i]-hits[span]
        self.admitted += 1
        self.backfills += int(i > 0)
        self.cold += int(why == "cold")
        self.overlaps += int(full[i] > pool and why != "cold")
        if full[i] <= pool:
            self.reserved_peak = max(self.reserved_peak,full[i])
        else:
            self.native_peak = max(self.native_peak,full[i])
        self.shared_peak = max(self.shared_peak,hits[i]+sum(self._blocks(s)
                               for s in active)-idx.reserved)
        return i

    def stats(self):
        return dict(super().stats(), route=self.route, mode=self.mode,
                    native_demand_peak=self.native_peak, max_bypassed=self.max_skips,
                    max_observed_wait_ms=self.max_wait, affinity_moves=self.moves,
                    extra_live_matches=self.gained, reasons=dict(self.reasons),
                    history_enabled=self.history, cold_submissions=self.cold,
                    release_submissions=self.overlaps, missing_observations=self.fallbacks)
