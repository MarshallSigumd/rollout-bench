"""Frozen formal candidate. The development candidates live in pilot6.py."""
from __future__ import annotations

from .adaptive import budget, key
from .pilot6 import LEGACY, MODES, Opening, Tide as Pilot, factory6 as pilot_factory


def factory6(arm,pool,apc,spec,*,pilot=False):
    if arm in LEGACY:
        return pilot_factory(arm,pool,apc,spec)
    if arm not in MODES:
        raise ValueError("unknown policy "+arm)
    return Tide(pool,apc=="on",spec.concurrency,arm)


class Tide(Pilot):
    """Admission with release confirmation and bounded history displacement."""
    def _start(self,ready):
        super()._start(ready)
        if self.route=="opening" and self.variant not in (
                "no_width","reserve6","pair6","triple6","after6"):
            # No opening spill before a credible release. Cohort's timeline
            # still expands to every free lane at the following decisions.
            self.child=Opening(self.usable_blocks,self.share_prefix,self.limit,"after6")

    def _handoff(self,ready,active,now):
        if self.variant in ("nearest6","queue6"):
            return super()._handoff(ready,active,now)
        paths,hits,full=self._candidates(ready,active)
        present={key(s) for s in active}
        for sid,turn in self.previous-present:
            (self.completed if turn==1 else self.returned).add(sid)
        valid,progress=self._observed(active)
        seen=(self.snapshot or {}).get("progress",{})
        fresh=valid and all((n is None and key(s)[0] not in seen) or
                            (type(n) is int and 0<=n<=budget(s))
                            for s,n in zip(active,progress))
        paused=[s for s in ready if s.turn>1]+list(self.sleeping)
        hidden=set()
        partial=0
        for s in paused:
            hidden.update(self.index.path(s)[:max(0,(s.history-1)//16)])
            partial+=int((s.history-1)%16!=0)
        hidden.difference_update(self.index.refs)
        cap=self.usable_blocks
        tail=max(((budget(s)+15)//16 for s in ready+active if s.turn==1),default=0)
        due=2*min(3*tail,tail+10)
        started=any(s.turn>1 for s in active) or bool(self.returned)
        # A completed return buys at most the two private first-turn
        # suffixes. Never spend predicted release against active demand.
        allowance=2*tail if fresh and self.returned else 0
        estimates=[]
        eligible=[]
        for j,s in enumerate(ready):
            dormant=len(hidden.difference(paths[j]))
            price=full[j]
            if s.turn==1:
                price+=max(0,dormant-allowance)+(0 if started else due)
            estimates.append(price)
            if price<=cap or (not active and not paused):
                eligible.append(j)
        i=min(eligible,key=lambda j:(ready[j].turn==1,-hits[j],
                                     self.since[key(ready[j])],j),default=None)
        if i is None and not active and not self.sleeping:
            i=0
        self.last=dict(reason="protect" if i is None else "resume" if ready[i].turn>1
                       else "bounded" if allowance else "near",
                       reserved=self.index.reserved,history_blocks=len(hidden),fresh=fresh,
                       due=due,private_allowance=allowance,partial_blocks=partial,
                       returned=len(self.returned),candidates=list(zip(full,estimates)))
        if i is not None:
            self.last.update(estimate=estimates[i],full=full[i])
        return i

    def _arrival(self,ready,active,now):
        i=super()._arrival(ready,active,now)
        # With a long decode already in flight, use spare slots for
        # shorter arrivals that finish within that horizon.
        if i is None or not active or any(self.bypass[key(s)] and
                now-self.since[key(s)]>1.8 for s in ready):
            return i
        horizon=max(budget(s) for s in active)
        safe=[j for j,(_,peak) in enumerate(self.last["candidates"])
              if peak<=self.usable_blocks and 2*budget(ready[j])<=horizon]
        if safe and budget(ready[i])<=horizon:
            i=min(safe,key=lambda j:(budget(ready[j]),j))
            full,peak=self.last["candidates"][i]
            self.last.update(full=full,estimate=peak,reason="short")
        return i
