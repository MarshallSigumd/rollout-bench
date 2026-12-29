"""R7. Full-budget admission on the synchronous single-cache-group APC engine.
Only chosen requests enter the live index. Shadows never reserve a sibling.
"""
from collections import Counter
from .adaptive import key, budget
from .dispatch5 import seed, decide as base_decide
from .roots6 import Roots, factory as roots_factory
from .pilot6 import LEGACY, MODES
from .tide import factory6

EARLY = ("E","EH","EC","ER","third","fourth","tool16","all20","strictE")
LATE = ("H","L","S","T","M")
OPTIONS = ("V","G","Z","strict","flat","patched","growth","history","hard",
           "pair","marginal","cap1","cap2","cap3","if_first")+EARLY+LATE


def margins(lengths, limits, counts):
    h = min(b-p for b,p in zip(limits,counts))
    left = [b-1-min(b-1,p+h+1) for b,p in zip(limits,counts)]
    t = sum(left)//16
    m = sum((a+b+14)//16-(a+b+14-r)//16 for a,b,r in zip(lengths,limits,left))
    return h,t,m


def validate(sample, active, previous, issued, cap, latched=False):
    """issued contains a *lower* bound on client submission in the engine clock."""
    counts, kinds, faults = [], [], []
    if not sample:
        return ["missing"]*len(active),[0]*len(active),["missing"]
    values = {int(k):v for k,v in sample["progress"].items()}
    ns = sample["ns"]
    if (not 0 <= sample["age_ms"] <= 150 or not 0 <= sample["used"] <= cap
            or ns <= 0 or sample["step"] < previous.get("step",-1)
            or ns < previous.get("ns",0)):
        faults.append("snapshot")
    if latched or sample["preemptions"]:
        faults.append("preemption")
    if set(values)-{seed(s) for s in active}:
        faults.append("identity")
    for s in active:
        k = seed(s)
        p = values.get(k,0)
        if k not in values:
            flag = "new" if ns <= issued.get(k,-1) and k not in previous else "old"
        elif type(p) is not int or not 0 <= p <= budget(s):
            flag,p = "range",0
        elif p < previous.get(k,0):
            flag = "rewind"
        elif ns < issued.get(k,0):
            flag = "clock"
        else:
            flag = "decode" if p else "zero"
            previous[k] = p
        if flag not in ("new","zero","decode"):
            faults.append(flag)
        kinds.append(flag)
        counts.append(p)
    previous.update(step=max(previous.get("step",-1),sample["step"]),ns=max(previous.get("ns",0),ns))
    return kinds,counts,faults


def decide(policy,ready,active,now,sleeping,sample):
    if isinstance(policy, Branch):
        policy.raw = sample
    i = base_decide(policy,ready,active,now,sleeping,sample)
    if isinstance(policy, Branch) and i is not None and sample:
        policy.sent[seed(ready[i])] = sample["ns"]+round(sample["age_ms"]*1e6)
    return i


def group(s):
    return s.trajectory.group_id


def choose(prices, cap, order, aged, drain):
    fit = [j for j,p in enumerate(prices) if p <= cap]
    if aged is not None:
        result = aged if aged in fit else None
    else:
        result = next((j for j in order if j in fit),None)
    return fit, drain if result is None else result


class Branch(Roots):
    def __init__(self,pool,share,limit,variant):
        super().__init__(pool,share,limit,variant)
        self.sent,self.prior,self.raw = {},{},None

    def _handoff(self,ready,active,now):
        old = super()._handoff(ready,active,now)
        cap = self.usable_blocks
        kinds,counts,bad = validate(self.raw,active,self.prior,self.sent,cap,self.preempted)
        if not self.completed:
            return old
        idx = self.index
        paths = [idx.path(s) for s in ready]
        hits = [idx.hits(path) for path in paths]
        full = [pair[0] for pair in self.last["candidates"]]
        orig = [pair[1] for pair in self.last["candidates"]]
        debt = self.last["dormant_roots"]
        waits = [s for s in ready if s.turn>1]
        tools = list(self.sleeping)

        def cover(items,all_history=False):
            u = set()
            for x in items:
                n = x.history-1
                if not all_history:
                    n = min(n,len(x.trajectory.prompt_ids))
                u.update(idx.path(x)[:max(0,n)//16])
            return u.difference(idx.refs)

        r,t = cover(waits),cover(tools)
        hist = cover(waits+tools,True)
        if any(d != len((r|t).difference(p)) for p,d in zip(paths,debt)):
            raise ValueError("incorrect root accounting")
        if self.raw and self.raw["used"] > idx.reserved:
            bad.append("physical")
        good = bool(self.last["fresh"] and not bad)
        positive = good and any(counts)
        reported = "new" not in kinds
        since = [self.since[key(s)] for s in ready]
        skipped = [self.bypass[key(s)] for s in ready]
        keys = [(s.turn>1,-hits[j],since[j],j) for j,s in enumerate(ready)]
        order = sorted(range(len(ready)),key=keys.__getitem__)
        aged = min((j for j,a in enumerate(since) if skipped[j] and now-a>=1.8),
                   key=since.__getitem__,default=None)
        drain = None if active else min((j for j,f in enumerate(full) if f<=cap),
                                        key=since.__getitem__,default=None)
        old_fit,check = choose(orig,cap,order,aged,drain)
        if old != check:
            raise ValueError("old order drift")
        quotes = [f+max(0,d-(16 if good and s.turn==2 else 0))
                  for s,f,d in zip(ready,full,debt)]
        vfit,v = choose(quotes,cap,order,aged,drain)
        blocked = (positive and not old_fit and not vfit and active and len(active)<self.limit
                   and len(self.completed)==len(self.known)
                   and all(s.turn==2 for s in active+ready))
        dist = Counter(map(group,active))
        early = bool(blocked and not self.returned)
        late = bool(blocked and not tools and len(active)==3)
        third = early and sorted(dist.values())==[2]
        fourth = early and sorted(dist.values())==[1,2]
        candidate_rows = []
        costs = {name:quotes.copy() for name in OPTIONS}
        fresh_first = any(s.turn==1 and f<=cap for s,f in zip(ready,full))
        pending = set(map(group,waits+tools))
        limits = [budget(s) for s in active]
        ret = sum(s.turn==2 for s in active)
        for j,s in enumerate(ready):
            path,f,d = paths[j],full[j],debt[j]
            rd,td = len(r.difference(path)),len(t.difference(path))
            delta = 16 if good and s.turn==2 else 0
            z = f + d
            costs["Z"][j] = z
            costs["G"][j] = f+max(0,d-(20 if positive and s.turn==2 else delta))
            if not reported:
                costs["strict"][j] = costs["strictE"][j] = z
            served = active+[s]
            flat = 31*len(pending-set(map(group,served)))
            partial = pending.intersection(group(x) for x in served if x.turn==1)
            partial.difference_update(group(x) for x in served if x.turn==2)
            for name,soft in (("flat",flat),("patched",flat+len(partial)),
                              ("history",len(hist.difference(path))),("hard",0)):
                costs[name][j] = f+max(0,soft-delta)
            if s.turn==1:
                if not ret and not self.returned:
                    costs["growth"][j] = costs["history"][j]+24
                mate = next((x for x in ready if group(x)==group(s) and x is not s and x.turn==1),None)
                if mate:
                    extra = self._blocks(mate)-len(set(idx.path(mate)).intersection(set(idx.refs)|set(path)))
                    costs["pair"][j] = costs["marginal"][j] = quotes[j]+extra
            elif active:
                for name,width in (("cap1",1),("cap2",2),("cap3",3),("if_first",int(not fresh_first)*self.limit)):
                    if ret >= width:
                        costs[name][j] = cap+1
            # Only an exact full input path, not a shared demonstration block.
            def matches(x):
                a,b = x.trajectory.prompt_ids,s.trajectory.prompt_ids
                n = next((k for k,(u,vv) in enumerate(zip(a,b)) if u!=vv),min(len(a),len(b)))//16
                return (x is not s and group(x)==group(s) and n>=2 and x.turn==s.turn==2
                        and len(path)>=n and path[:n]==idx.path(x)[:n])
            trial = None
            if f<=cap and f+max(0,d-16)>cap and (aged is None or aged==j):
                if third and not dist[group(s)] and any(map(matches,ready)):
                    trial = 3
                elif fourth and dist[group(s)]==1 and any(map(matches,active)):
                    trial = 4
                if trial:
                    for name,cost in (("E",max(0,td-20)),("EH",0),("ER",max(0,rd-20)),
                                      ("EC",max(0,d-51)),("all20",max(0,d-20)),
                                      ("tool16",max(0,td-16))):
                        costs[name][j] = f+cost
                    costs["third" if trial==3 else "fourth"][j] = costs["E"][j]
                    if reported:
                        costs["strictE"][j] = costs["E"][j]
                if late and any(map(matches,active)):
                    h,a,b = margins([len(x.prompt) for x in served],limits+[budget(s)],counts+[0])
                    trial = [h,a,b,max(counts)]
                    cost = f+max(0,d-20)
                    costs["H"][j],costs["L"][j] = f,cost
                    for name,ok in (("S",max(counts)>=32),("T",a>=quotes[j]-cap),("M",b>=quotes[j]-cap)):
                        if ok:
                            costs[name][j] = cost
            candidate_rows.append([rd,td,rd+td-d,trial])
        actions = {k:choose(q,cap,order,aged,drain) for k,q in costs.items()}
        arm = self.variant
        fit,i = actions[arm]
        if i is not None and full[i]>cap:
            raise ValueError("unsafe new release")
        self.last.update(v7=dict(old=old,old_fit=old_fit,validated=v,valid_fit=vfit,
            faults=bad,state=kinds,counts=counts,aged=aged,rank=keys,bypass=skipped,
            debt=candidate_rows,fit=fit,prices=costs[arm],shadow={n:x for n,(_,x) in actions.items()},
            gross=[sum(self._blocks(x) for x in active)+self._blocks(s) for s in ready]),
            reason="r7_wait" if i is None else "r7_first" if ready[i].turn==1 else "r7_return",
            drain=bool(i is not None and i not in fit))
        for k in ("full","estimate","root_discount"):
            self.last.pop(k,None)
        if i is not None:
            self.last.update(full=full[i],estimate=costs[arm][i],root_discount=full[i]+debt[i]-costs[arm][i])
        return i


def factory(arm,pool,apc,spec,*,pilot=False):
    if arm in ("keep_queue6","keep_root6","root6"):
        return roots_factory(arm,pool,apc,spec)
    if arm in LEGACY+MODES:
        return factory6(arm,pool,apc,spec)
    if arm.removesuffix("_plain") in OPTIONS:
        return Branch(pool,apc=="on",spec.concurrency,arm.removesuffix("_plain"))
    from .secondary7 import factory as other
    return other(arm,pool,apc,spec,pilot=pilot)


def guarded(arm):
    return arm.startswith("keep_") or arm in OPTIONS
