"""Deterministic arrival replay before the GPU run, never a throughput estimate."""
from collections import defaultdict
from .dispatch5 import decide, make_policy, ident, advance
from .plans5 import spec5
from .study3 import states_for, digest


def event_replay(case, plan, arm, pool=148):
    spec=spec5(case)
    policy=make_policy(arm,pool,"on",spec)
    states=states_for(plan,1)
    visible,live=[],{}
    due={p["id"]:p["arrival_ms"] for p in plan}
    by_id={p["id"]:p for p in plan}
    ms=0
    issued=[]
    log=[]
    while len(issued)<len(plan)*spec.turns:
        arrivals=sorted([s for s in states if due.get(s.trajectory.id,float("inf"))<=ms],
                        key=lambda s:due[s.trajectory.id])
        for s in arrivals:
            s.ready=due.pop(s.trajectory.id)
            visible.append(s)
        visible.sort(key=lambda s:(s.turn==1,s.ready))
        sleepers=[s for s in states if s.turn==2 and s.trajectory.id in due]
        while visible and len(live)<spec.concurrency:
            # No engine in deterministic replay. Exercise the safe fallback.
            i=decide(policy,visible,[s for s,_ in live.values()],ms/1000,sleepers,None)
            log.append([ms,list(map(ident,visible)),list(live),i])
            if i is None:
                break
            s=visible.pop(i)
            key=s.trajectory.id
            if ms<s.ready or key in live:
                raise AssertionError("unreleased task")
            issued.append(ident(s))
            live[key]=(s,ms+4*s.trajectory.budgets[s.turn-1])
        if not (live or due):
            raise AssertionError("queue stalled")
        ms=min([t for _,t in live.values()]+list(due.values()))
        for k,(s,t) in list(live.items()):
            if t!=ms:
                continue
            del live[k]
            if s.turn<spec.turns:
                advance(s,[1]*s.trajectory.budgets[s.turn-1],s.observations[0],True)
                due[k]=ms+by_id[k]["wait_ms"]
    if len(set(map(tuple,issued)))!=len(plan)*spec.turns:
        raise AssertionError("duplicate or missing")
    return dict(decisions=len(log),calls=len(issued),trace=digest(log))
