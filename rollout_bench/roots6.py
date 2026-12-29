"""Exploratory two-turn admission. Keep all runtime code used by the main trial intact."""
from __future__ import annotations

from .adaptive import key
from .tide import Tide, factory6

DISPLACEMENT = 16


def schedule(design):
    """Counterbalance positions and immediate predecessors within each case.

    The even Williams design on six arms reverses a row when shifted by three.
    Case order, repeat IDs and complete comparison boundaries stay unchanged.
    """
    from .study6 import schedule as base_schedule
    from .round3_audit import require
    jobs = base_schedule(design)
    require(design["phase"] == "supplement" and len(design["jobs"]) == 1 and
            len(jobs) == 6, "expected the six supplementary launches")
    job = design["jobs"][0]
    block, = job["blocks"]
    names = block["arms"]
    require(job["repeats"] == len(names) == 6, "unbalanced follow-up")
    for start in jobs.values():
        for group in start["groups"]:
            repeat, case = group[0][:2]
            by_name = {r[2]:r for r in group}
            shift = (0, 1, 2, 5, 4, 3)[repeat-job["first"]] + block["cases"].index(case)
            group[:] = [by_name[names[(shift+i)%6]] for i in (0,1,5,2,4,3)]
    return jobs


def factory(arm, pool, apc, spec, *, pilot=False):
    """The separate engine controls reuse ordering. This factory changes only admission."""
    if arm not in {"affinity", "tide", "queue6", "keep_queue6", "root6", "keep_root6"}:
        raise ValueError("unknown supplementary arm "+arm)
    name = arm.removeprefix("keep_")
    if name == "root6":
        return Roots(pool, apc == "on", spec.concurrency, name)
    return factory6(name, pool, apc, spec, pilot=pilot)


class Roots(Tide):
    """Reserve reusable input paths before spending blocks on concurrent returns."""

    def _handoff(self, ready, active, now):
        # Keep Tide's opening, sample validation, completed sets and hard charges.
        previous = super()._handoff(ready, active, now)
        if not self.completed:
            return previous
        fresh = self.last["fresh"]
        cap = self.usable_blocks
        protected = set()
        for state in [s for s in ready if s.turn > 1] + list(self.sleeping):
            # Only the original input and the completed first turn are visible here.
            # A partial last prompt block can include part of a private answer.
            n = min(len(state.trajectory.prompt_ids), max(0, state.history-1)) // self.block_size
            protected.update(self.index.path(state)[:n])
        protected.difference_update(self.index.refs)
        quotes, unused, hits = [], [], []
        for s, (full, _) in zip(ready, self.last["candidates"], strict=True):
            path = self.index.path(s)
            dormant = len(protected.difference(path))
            # This allowance applies only to reclaimable, zero-reservation paths.
            # Missing progress, stale samples and preemptions revoke the discount.
            discount = min(DISPLACEMENT, dormant) if s.turn > 1 and fresh else 0
            quotes.append((full, full+dormant-discount))
            unused.append(dormant)
            hits.append(self.index.hits(path))
        fit = [i for i, (_, price) in enumerate(quotes) if price <= cap]
        aged = [i for i,s in enumerate(ready) if self.bypass[key(s)] and
                now-self.since[key(s)] >= 1.8]
        # All active charges include the full original generation budget.
        # Never wait indefinitely for cache capacity held only by dormant paths.
        draining = False
        if aged:
            j = min(aged, key=lambda i: self.since[key(ready[i])])
            chosen = j if j in fit else None
        else:
            chosen = min(fit, key=lambda i: (ready[i].turn > 1,
                         -hits[i], self.since[key(ready[i])], i), default=None)
        if chosen is None and not active:
            fallback = [i for i, (full, _) in enumerate(quotes) if full <= cap]
            if not fallback:
                raise ValueError("single call exceeds the usable KV pool")
            chosen = min(fallback, key=lambda i: self.since[key(ready[i])])
            draining = True
        reason = ("drain" if draining else "root_wait" if chosen is None else
                  "root_first" if ready[chosen].turn == 1 else "root_return")
        self.last = dict(reason=reason, candidates=quotes, fresh=fresh,
                         history_blocks=self.last["history_blocks"], root_blocks=len(protected),
                         reserved=self.index.reserved, dormant_roots=unused, drain=draining)
        if chosen is not None:
            full, price = quotes[chosen]
            self.last.update(full=full, estimate=price,
                             root_discount=full+unused[chosen]-price)
        return chosen
