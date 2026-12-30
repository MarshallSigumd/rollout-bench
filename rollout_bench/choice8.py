"""One assignment at the first legal second return, with local fourth-call protection."""
from .adaptive import key
from .branches7 import group, validate, choose, factory as legacy
from .dispatch5 import seed, decide as basic
from .tide import Tide

ARMS = ("S16","D16","S18","D18","V","V18","hard","affinity")
LOCAL = ARMS[:4]


def credit(arm, valid, assigned, committed):
    if not valid:
        return 0
    local = arm in ("S18","D18") and assigned and committed == 3
    return 18 if arm == "V18" or local else 16


def quote(full, dormant, b, turn, extra=0):
    return full + extra + max(0, dormant - (b if turn == 2 else 0))


def observe8(raw, live, previous, sent, cap, reserved, latched):
    """The snapshot has already passed the reader's CRC and duplicate-slot checks."""
    extra = 0
    if raw is not None:
        used = raw.get("used")
        if type(used) is int:
            extra = max(0, used-reserved)
        else:
            extra = cap
        try:
            keys = [int(k) for k in raw["progress"]]
            if (len(set(keys)) != len(keys) or len(set(map(seed,live))) != len(live)
                    or raw["phase"] not in ("idle","scheduled","released")
                    or any(type(raw[k]) is not int or raw[k]<0 for k in
                           ("used","ns","step","preemptions"))
                    or raw["age_ms"] is None):
                raise ValueError
            if (raw["ns"]==previous.get("ns") and raw["step"]!=previous["step"]):
                raise ValueError
        except (ValueError, KeyError, TypeError):
            return ["invalid"]*len(live), ["invalid"], extra
    flags,_,bad = validate(raw,live,previous,sent,cap,latched)
    if extra:
        bad.append("occupancy")
    return flags,bad,extra


class Choice(Tide):
    def __init__(self,pool,limit,arm):
        super().__init__(pool,True,limit,arm)
        self.sent,self.prior,self.raw = {},{},None
        self.returns = []
        self.assigned = False
        self.used_chance = False

    def _start(self,ready):
        # The same full-reservation policy applies even for the four-client boundary.
        self.known = {key(s)[0] for s in ready}
        self.route = "return"

    def commit(self,s):
        """Called only after submit succeeds. No new observation precedes it."""
        info = self.last["v8"]
        if self.raw and "age_ms" in self.raw and "ns" in self.raw:
            self.sent[seed(s)] = self.raw["ns"]+round(self.raw["age_ms"]*1e6)
        if s.turn==2:
            if len(self.returns)==1 and info["hit"] and self.variant in LOCAL:
                self.assigned = key(s)[0] == info["selected"]
            self.returns.append((key(s)[0],group(s)))
        info["commit"] = list(key(s))
        info["assigned"] = self.assigned

    def _handoff(self,ready,active,now):
        # Tide updates the active index, first completions and return completions.
        # Before the first release keep its original conservative opening charge.
        super()._handoff(ready,active,now)
        cap = self.usable_blocks
        idx = self.index
        flags,bad,extra = observe8(self.raw,active,self.prior,self.sent,cap,idx.reserved,self.preempted)
        paths = [idx.path(s) for s in ready]
        full = [p[0] for p in self.last["candidates"]]
        hard = [f+extra for f in full]
        roots = set()
        for s in [s for s in ready if s.turn>1]+list(self.sleeping):
            n = min(len(s.trajectory.prompt_ids),max(0,s.history-1))
            roots.update(idx.path(s)[:n//16])
        roots.difference_update(idx.refs)
        debt = [len(roots.difference(p)) for p in paths]
        hits = [idx.hits(p) for p in paths]
        since = [self.since[key(s)] for s in ready]
        bypass = [self.bypass[key(s)] for s in ready]
        rank = sorted(range(len(ready)),key=lambda j:(ready[j].turn>1,-hits[j],since[j],j))
        aged = min((j for j,a in enumerate(since) if bypass[j] and now-a>=1.8),
                   key=since.__getitem__,default=None)
        drain = None if active else min((j for j,f in enumerate(hard) if f<=cap),
                                         key=since.__getitem__,default=None)
        def prices(b):
            if not self.completed:
                return [p[1]+extra for p in self.last["candidates"]]
            return [quote(f,d,b if not bad else 0,s.turn,extra)
                    for s,f,d in zip(ready,full,debt)]
        n = len(self.returns)
        arm = self.variant
        b = credit(arm,not bad,self.assigned,n)
        soft16,soft18 = prices(16),prices(18)
        vfit,v = choose(soft16,cap,rank,aged,drain)
        q = hard if arm=="hard" and self.completed else soft18 if b==18 else soft16
        fit,i = choose(q,cap,rank,aged,drain)
        chance = (n==1 and not self.used_chance and v is not None and ready[v].turn==2)
        misses,selected,same,diff = [],None,None,None
        if chance:
            self.used_chance = True
            first,g = self.returns[0]
            siblings = [j for j,s in enumerate(ready) if s.turn==2 and group(s)==g]
            # The dispatcher maintains stable time order within the return queue.
            diff = next((j for j,s in enumerate(ready) if s.turn==2 and group(s)!=g),None)
            same = siblings[0] if len(siblings)==1 else None
            misses = [code for code,issue in (
                ("first_live",first not in self.returned),("busy",bool(active)),
                ("tool",bool(self.sleeping)),("queue",len(ready)!=7 or any(s.turn!=2 for s in ready)),
                ("price",len(vfit)!=len(ready)),("age",aged is not None),("snapshot",bool(bad)),
                ("candidate",same is None or diff is None)) if issue]
            if not misses and arm in LOCAL:
                i = same if arm.startswith("S") else diff
                selected = key(ready[i])[0]
        hit = chance and not misses
        info = dict(n=n,valid=not bad,states=flags,faults=bad,extra=extra,b=b,
                    hard=hard,p16=soft16,p18=soft18,prices=q,rank=rank,since=since,
                    bypass=bypass,aged=aged,v=v,vfit=vfit,fit=fit,drain=drain,
                    chance=chance,hit=hit,misses=misses,same=same,diff=diff,
                    selected=selected,commit=None,assigned=self.assigned)
        self.last = dict(v8=info,reserved=idx.reserved,dormant_roots=debt,
                         candidates=list(zip(full,q)),fresh=not bad,
                         reason="wait8" if i is None else "first8" if ready[i].turn==1 else "return8",
                         drain=i is not None and i not in fit)
        if i is not None:
            if hard[i]>cap:
                raise RuntimeError("hard budget exceeded")
            self.last.update(full=full[i],estimate=q[i])
        return i


def factory(arm,pool,apc,spec,*,pilot=False):
    if arm in ARMS[:-1]:
        if apc!="on" or spec.turns!=2:
            raise ValueError("Choice requires two turns with APC")
        return Choice(pool,spec.concurrency,arm)
    if arm in ("blind_A","blind_B","affinity"):
        return legacy("affinity",pool,apc,spec)
    raise ValueError(arm)


def decide(policy,ready,active,now,sleeping,sample):
    if isinstance(policy,Choice):
        policy.raw = sample
    return basic(policy,ready,active,now,sleeping,sample)


def replay(policy,ready,active,now,sleeping,sample):
    i = decide(policy,ready,active,now,sleeping,sample)
    if i is not None and isinstance(policy,Choice):
        policy.commit(ready[i])
    return i
