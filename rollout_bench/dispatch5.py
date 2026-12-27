"""Single-owner, event-driven admission. Only arrived tasks are visible to a policy."""
from __future__ import annotations

import heapq
import time
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait

from .runner import _request
from .study3 import states_for
from .study4 import policy4

NEW = ("cohort","no_group","no_release","no_fair","no_history")


def make_policy(arm, pool, apc, spec, *, pilot=False):
    if arm in NEW:
        from .cohort import Cohort
        return Cohort(pool,16,apc=="on",spec.concurrency,arm,pilot=pilot)
    return policy4(arm,pool,apc,spec)


def ident(s):
    return [s.trajectory.id,s.turn]


def seed(s):
    return (s.trajectory.seed+1_000_003*(s.turn-1)) % 2**31


def observe(sample, active):
    if sample is None:
        return None
    counts = {int(k):v for k,v in sample["progress"].items()}
    return dict(used=sample["used"], preemptions=sample["preemptions"],
                progress={s.trajectory.id:counts[seed(s)] for s in active if seed(s) in counts},
                age_ms=0. if not active and sample["used"]==0 else sample["age_ms"])


def decide(policy, ready, active, now, sleeping, sample):
    if policy is None:
        return 0
    if hasattr(policy,"observe"):
        policy.observe(observe(sample,active),sleeping)
    if hasattr(policy,"choose_at"):
        return policy.choose_at(ready,active,now,len(sleeping))
    return policy.choose(ready,active)


def advance(s, ids, observation, chat):
    s.prompt.extend(ids)
    s.history = len(s.prompt)
    if chat and observation and ids[-1]==observation[0]:
        observation = observation[1:]
    s.prompt.extend(observation)
    s.turn += 1


def dispatch5(spec, plan, repeat, fixed, client, salt, policy, reader, chat=False, react=None):
    states = states_for(plan,repeat)
    waits = {p["id"]:p["wait_ms"]/1000 for p in plan}
    index = {s.trajectory.id:i for i,s in enumerate(states)}
    ready, events, active = [],[],{}
    rows, outputs, decisions = [],[],[]
    opened = False
    base = reader.read_by_seed()
    if not base or base["used"]:
        raise RuntimeError("Live observer missing or previous window not drained")
    with ThreadPoolExecutor(max_workers=spec.concurrency) as workers:
        zero = time.perf_counter()
        for i,s in enumerate(states):
            s.ready = zero+plan[i]["arrival_ms"]/1000
            heapq.heappush(events,(s.ready,i,s))
        while ready or events or active:
            while len(active)<spec.concurrency:
                stamp=time.perf_counter()
                changed=False
                while events and events[0][0]<=stamp:
                    ready.append(heapq.heappop(events)[2])
                    changed=True
                if changed:
                    ready.sort(key=lambda s:(s.turn==1,s.ready))
                if not ready:
                    break
                live=list(active.values())
                # Never expose queued initial arrivals before their timestamp.
                sleeping=[s for _,_,s in sorted(events) if s.turn>1]
                before=time.perf_counter_ns()
                sample=reader.read_by_seed()
                if sample:
                    sample["preemptions"]-=base["preemptions"]
                observed=time.perf_counter_ns()
                i=decide(policy,ready,live,stamp-zero,sleeping,sample)
                end=time.perf_counter_ns()
                decisions.append(dict(at=stamp-zero,ns=end,read_ns=observed-before,
                                 cost_ns=end-observed,ready=list(map(ident,ready)),
                                 active=list(map(ident,live)),sleeping=list(map(ident,sleeping)),
                                 sample=sample,index=i,detail=getattr(policy,"last",{})))
                if i is None:
                    if not active and not sleeping:
                        raise RuntimeError("Policy stalled on empty engine")
                    break
                s=ready.pop(i)
                # A just-issued group can still be in the HTTP workers. Avoid
                # interleaving two large prefills by waiting at most 12 ms for
                # the first group's real allocation before the one cold spill.
                # This cost is inside the window and the chosen request is
                # never cancelled. New arrivals revoke the policy's burst.
                if not opened and decisions[-1]["detail"].get("reason")=="cold":
                    opened=True
                    bound=time.perf_counter()+.012
                    ids={seed(item) for item in live}
                    barrier=None
                    while time.perf_counter()<bound:
                        barrier=reader.read_by_seed()
                        if barrier and ids<=barrier["progress"].keys() and barrier["used"]:
                            break
                        time.sleep(.0005)
                    if barrier:
                        barrier["preemptions"]-=base["preemptions"]
                    decisions[-1].update(barrier=barrier,
                                         gate_ns=time.perf_counter_ns()-end)
                active[workers.submit(_request,s,client,salt,fixed,zero)]=s
            timeout=None
            if events and len(active)<spec.concurrency:
                timeout=max(0,events[0][0]-time.perf_counter())
            if not active:
                if events:
                    time.sleep(timeout)
                continue
            done,_=wait(active,timeout=timeout,return_when=FIRST_COMPLETED)
            for fut in sorted(done,key=lambda f:f.result()[-1]):
                s=active.pop(fut)
                row,ids,finished=fut.result()
                row.update(ready_s=max(s.ready-zero,0.), issued_budget=row["budget"],
                           rejected=bool(row["error"]),retries=0,
                           full=len(ids)==row["budget"])
                rows.append(row)
                item=dict(trajectory=row["trajectory"],turn=s.turn,output_ids=ids)
                outputs.append(item)
                if not row["error"] and s.turn<spec.turns:
                    obs=react(row,ids) if react else s.observations[s.turn-1]
                    item["observation"]=obs
                    advance(s,ids,obs,chat)
                    s.ready=finished+waits[row["trajectory"]]
                    heapq.heappush(events,(s.ready,index[row["trajectory"]],s))
    rows.sort(key=lambda r:r["start_s"])
    return dict(duration=max(r["end_s"] for r in rows),requests=rows,tokens=outputs,
                trace=dict(zero=zero,base=base,decisions=decisions),
                policy=policy.stats() if policy else {})
