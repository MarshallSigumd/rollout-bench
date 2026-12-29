"""Window-local sixth-round policies. All branches use only arrived prompts and live events."""
from __future__ import annotations

from collections import Counter
from math import ceil

from .adaptive import budget, key, PrefixIndex
from .admission import Admission
from .cohort import Cohort
from .dispatch5 import make_policy

LEGACY=("baseline","kv","span","affinity","adaptive","wave","cohort","static","balanced")
MODES=("tide","reserve6","pair6","triple6","after6","full6","nearest6","queue6",
       "no_width","no_handoff","no_arrival","no_route")


def factory6(arm,pool,apc,spec,*,pilot=False):
    if arm in LEGACY:
        return make_policy(arm,pool,apc,spec)
    if arm not in MODES:
        raise ValueError("unknown policy "+arm)
    return Tide(pool,apc=="on",spec.concurrency,arm)


class Opening(Cohort):
    """Share fifth-round admission machinery. Change only the opening allowance."""
    def __init__(self,pool,share,limit,mode):
        super().__init__(pool,16,share,limit,"no_release" if mode=="reserve6" else "cohort")
        self.variant=mode
        self.width=0

    def _open(self,ready,active,paths,blocks,cold):
        super()._open(ready,active,paths,blocks,cold)
        if not self.burst or self.variant=="no_width":
            return
        first=next(i for i,p in enumerate(paths) if p[-1]!=paths[0][-1])
        count=len(self.burst)
        # Bound the opening using the second group's marginal path and two
        # full decode blocks of slack per sibling. All later decisions see
        # physical feedback and remain subject to Cohort's drain rules.
        width=0
        for i in range(first+1,count+1):
            distinct=len(set().union(*paths[:i]))
            cost=distinct+sum(self._charge(s,2*self.block_size)-len(p)
                              for s,p in zip(ready[:i],paths[:i]))
            if cost<=self.usable_blocks:
                width=i-first
        cap={"after6":0,"pair6":2,"triple6":3}.get(self.variant,width)
        self.width=min(count-first,cap)
        self.burst={key(s) for s in ready[:first+self.width]} if self.width else set()

    def stats(self):
        return dict(super().stats(),opening_width=self.width)


class Tide(Admission):
    def __init__(self,pool,share,limit,mode):
        super().__init__(pool,16,share)
        self.limit=limit
        self.variant=mode
        self.route=None
        self.child=None
        self.index=PrefixIndex(self)
        self.since={}
        self.bypass=Counter()
        self.reasons=Counter()
        self.peak=0
        self.preempted=False
        self.last={}
        self.snapshot=None
        self.sleeping=()
        self.known=set()
        self.completed=set()
        self.returned=set()
        self.previous=set()
        self.initial=0

    def observe(self,snapshot,sleepers):
        self.snapshot=snapshot
        self.sleeping=tuple(sleepers)

    def _classify(self,ready):
        self.known={key(s)[0] for s in ready}
        self.initial=len(ready)
        paths=[self.index.path(s) for s in ready]
        cost=[self._blocks(s) for s in ready]
        ends=[p[-1] if p else None for p in paths]
        sizes=Counter(ends)
        whole=len(set().union(*paths))+sum(b-len(p) for b,p in zip(cost,paths))
        tool=any(s.observations or s.turn>1 for s in ready)
        mixed=len({budget(s) for s in ready})>1
        if tool:
            if self.variant in ("no_handoff","full6") or not self.share_prefix:
                return "cohort"
            if whole<=self.usable_blocks and len(ready)<=self.limit:
                return "affinity"
            if all(ends) and max(sizes.values())<=2 and len(ready)<=self.limit:
                return "return"
            return "cohort"
        if len(ready)<self.limit and self.variant!="no_arrival":
            return "arrivals"
        if mixed:
            return "cohort"
        if self.variant=="no_route":
            return "opening"
        if not self.share_prefix:
            return "span"
        if whole<=self.usable_blocks:
            return "native"
        if len(sizes)==len(ends):
            return "native"
        if not all(ends):
            return "cohort"
        runs=[i for i,e in enumerate(ends) if not i or ends[i-1]!=e]
        if len(runs)!=len(sizes):
            # Full-reservation affinity has the same order at high pressure.
            # Preserve the whole-group rule when more than two groups could fit.
            first=sizes[ends[0]]
            if first*2<=self.limit and first>=2:
                sample=sorted(range(len(ready)),key=lambda i:ends[i])[:2*first]
                need=len(set().union(*(paths[i] for i in sample)))+sum(
                    cost[i]-len(paths[i]) for i in sample)
                if need>self.usable_blocks:
                    return "affinity"
            return "cohort"
        if len(runs)>1:
            n=runs[2] if len(runs)>2 else len(ready)
            if n<=self.limit:
                same=len(set().union(*paths[:n]))
                both=same+sum(b-len(p) for b,p in zip(cost[:n],paths[:n]))
                if 3*both>4*self.usable_blocks and same+n<=self.usable_blocks:
                    return "wave"
        return "opening"

    def _start(self,ready):
        self.route=self._classify(ready)
        if self.route in ("opening","cohort"):
            self.child=Opening(self.usable_blocks,self.share_prefix,self.limit,
                               self.variant if self.route=="opening" else "no_width")
        elif self.route not in ("native","return","arrivals"):
            from types import SimpleNamespace
            self.child=make_policy(self.route,self.usable_blocks,
                             "on" if self.share_prefix else "off",SimpleNamespace(concurrency=self.limit))

    def _candidates(self,ready,active):
        self.index.sync(active)
        paths=[self.index.path(s) for s in ready]
        hits=[self.index.hits(p) for p in paths]
        full=[self.index.reserved+self._blocks(s)-h for s,h in zip(ready,hits)]
        return paths,hits,full

    def _observed(self,active):
        snap=self.snapshot or {}
        self.preempted |= bool(snap.get("preemptions",0))
        valid=(not self.preempted and 0<=snap.get("age_ms",1e9)<=150
               and 0<=snap.get("used",-1)<=self.usable_blocks)
        progress=[snap.get("progress",{}).get(key(s)[0]) for s in active]
        return valid,progress

    def _arrival(self,ready,active,now):
        paths,hits,full=self._candidates(ready,active)
        valid,progress=self._observed(active)
        cap=self.usable_blocks
        peaks=full.copy()
        hot=(active and valid and all(type(n) is int and 0<n<budget(s)
               for s,n in zip(active,progress)) and not any(hits))
        if hot:
            # Each running decode has already emitted a token. No chunked
            # prefill is outstanding, and there is no speculative decoding.
            # Charge one position of skew and keep a block if progress differs.
            rem=[budget(s)-n for s,n in zip(active,progress)]
            pos=[len(s.prompt)+n for s,n in zip(active,progress)]
            extra=max(0,self.snapshot["used"]-sum(ceil(p/16) for p in pos))
            for i,s in enumerate(ready):
                if full[i]<=cap:
                    continue
                bound=0
                for step in sorted(set(rem+[budget(s)])):
                    old=sum(ceil((p+min(step+1,r-1))/16) for p,r in zip(pos,rem) if r>=step)
                    new=ceil((len(s.prompt)+min(step+1,budget(s)-1))/16)
                    bound=max(bound,extra+old+new)
                    if step>=budget(s):
                        break
                peaks[i]=min(full[i],bound)
        safe=[i for i,v in enumerate(peaks) if v<=cap or not active]
        aged=[i for i,s in enumerate(ready) if self.bypass[key(s)] and now-self.since[key(s)]>1.8]
        if aged:
            oldest=min(aged,key=lambda i:self.since[key(ready[i])])
            i=oldest if oldest in safe else None
        else:
            i=min(safe,key=lambda j:(-budget(ready[j]),j),default=None)
        self.last=dict(reason="wait" if i is None else "aligned" if full[i]>cap else "fit",
                       candidates=list(zip(full,peaks)),fresh=bool(hot),reserved=self.index.reserved)
        if i is not None:
            self.last.update(estimate=peaks[i],full=full[i])
        return i

    def _handoff(self,ready,active,now):
        paths,hits,full=self._candidates(ready,active)
        present={key(s) for s in active}
        for sid,turn in self.previous-present:
            (self.completed if turn==1 else self.returned).add(sid)
        valid,progress=self._observed(active)
        waiting=[s for s in ready if s.turn>1]+list(self.sleeping)
        hidden=set()
        for s in waiting:
            p=self.index.path(s)
            hidden.update(p[:(s.history-1)//16])
        hidden.difference_update(self.index.refs)
        cap=self.usable_blocks
        # Cover the closest returning pair's growth. Other histories may
        # temporarily give up their suffix when the first-turn queue is old.
        tails=[ceil(budget(s)/16) for s in ready+active if s.turn==1]
        tail=max(tails,default=0)
        due=2*min(3*tail,tail+10)
        release=any(s.turn>1 for s in active)
        grace=(self.variant=="queue6" or (self.variant!="nearest6" and bool(self.returned)))
        eligible=[]
        estimates=[]
        for i,s in enumerate(ready):
            cost=full[i]+len(hidden.difference(paths[i]))
            if s.turn==1:
                if not release and not self.returned:
                    cost+=due
                if grace and valid and self.completed:
                    cost=full[i]
            else:
                cost=full[i]
            estimates.append(cost)
            if (full[i]<=cap and cost<=cap) or (not active and not waiting):
                eligible.append(i)
        i=min(eligible,key=lambda j:(ready[j].turn==1,-hits[j],j),default=None)
        if i is None and not active and not self.sleeping:
            i=0
        self.last=dict(reason="protect" if i is None else "resume" if ready[i].turn>1
                       else "oldest" if grace and self.completed else "near",
                       reserved=self.index.reserved,history_blocks=len(hidden),fresh=valid,
                       due=due,returned=len(self.returned),candidates=list(zip(full,estimates)))
        if i is not None:
            self.last.update(estimate=estimates[i],full=full[i])
        return i

    def choose_at(self,ready,active,now,sleepers=0):
        if not ready:
            return None
        if self.route is None:
            self._start(ready)
        for s in ready:
            self.since.setdefault(key(s),now)
        if self.child is not None:
            if hasattr(self.child,"observe"):
                self.child.observe(self.snapshot,self.sleeping)
            if hasattr(self.child,"choose_at"):
                i=self.child.choose_at(ready,active,now,sleepers)
            else:
                i=self.child.choose(ready,active)
            self.last=dict(getattr(self.child,"last",{}) or {})
            self.last.setdefault("reason",self.route if i is not None else "wait")
        elif self.route=="arrivals":
            i=self._arrival(ready,active,now)
        elif self.route=="return":
            i=self._handoff(ready,active,now)
        else:
            i=0
            self.last=dict(reason="fifo")
        self.last.update(route6=self.route,mode6=self.variant)
        self.reasons[self.last["reason"]]+=1
        self.previous={key(s) for s in active}
        if i is not None:
            self.admitted+=1
            self.previous.add(key(ready[i]))
            self.last.update(wait_ms=round(1000*(now-self.since[key(ready[i])]),3))
            for s in ready[:i]:
                self.bypass[key(s)]+=1
        else:
            self.deferrals+=1
        return i

    def stats(self):
        return dict(super().stats(),route=self.route,mode=self.variant,reasons=dict(self.reasons),
                    max_bypassed=max(self.bypass.values(),default=0),
                    delegate=self.child.stats() if self.child is not None else {})
