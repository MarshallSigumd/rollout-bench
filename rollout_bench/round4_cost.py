"""Offline opportunity cost of reserving sleeping prefixes at real guard decisions."""
from __future__ import annotations

from itertools import combinations

from .round3_audit import require
from .study3 import load


def path(ids, nodes):
    """Full leading blocks only. Reserve the last prompt position for logits."""
    parent = 0
    result = set()
    for end in range(16,len(ids),16):
        parent = nodes.setdefault((parent, tuple(ids[end-16:end])), len(nodes)+1)
        result.add((end,parent))
    return result


def frontier(free, active, waiting, protected, slots):
    """Maximum additional first turns after each successive logical block hold.

    A shared edge is charged once across active, held and newly admitted paths.
    First-turn candidates are known and bounded (at most eight). Enumerate all
    subsets at each occupancy, without projecting how long they would serve.
    """
    edges = sorted(protected-active)
    choices = []
    for n in range(min(len(waiting),slots)+1):
        for subset in combinations(waiting,n):
            new = set().union(*(p for p,_ in subset))-active
            private = sum(k-len(p) for p,k in subset)
            choices.append((n,private+len(new),new))
    curve = []
    held = set()
    for k in range(len(edges)+1):
        curve.append(max((n for n,c,path in choices if c+len(held-path)<=free),default=None))
        if k<len(edges):
            held.add(edges[k])
    return curve


def opportunity(source, rows):
    """All history stops in the two main Qwen tool workloads, even without sleepers."""
    folder = source/"main-qwen"
    plans = load(folder/"plans.json.gz")
    for row in rows:
        if (row["job"]!="main-qwen" or row["scenario"] not in ("tool_wait","multi_eos")
                or row["strategy"]!="adaptive"):
            continue
        plan = plans[row["scenario"]]
        raw = load(folder/"raw"/(row["window"]+".json.gz"))
        nodes, charges, paths, histories = {}, {}, {}, {}
        end = {(c["trajectory"],c["turn"]):c["end_s"] for c in raw["requests"]}
        outputs = {c["trajectory"]:c["output_ids"] for c in raw["tokens"] if c["turn"]==1}
        for p in plan:
            name = p["id"]
            ids = p["prompt_ids"]
            hist = ids+outputs[name]
            obs = p["observations"][0]
            prompts = [ids,hist+obs[int(hist[-1]==obs[0]):]]
            for turn,(prompt,budget) in enumerate(zip(prompts,p["budgets"]),1):
                paths[name,turn] = path(prompt,nodes)
                charges[name,turn] = (len(prompt)+budget+14)//16
            histories[name] = path(hist,nodes)
        issued = {}
        for i,d in enumerate(raw["trace"]["decisions"],1):
            detail = d["detail"]
            if d["chosen"] is not None:
                issued[d["chosen"]] = d["turn"]
                continue
            if detail["reason"]!="history":
                continue
            active = [(n,issued[n]) for n in d["active"]]
            ready = [(p["id"],1) for p in plan if p["id"] not in issued]
            # Woken responses precede untouched tasks, sorted by completion time.
            done = sorted((end[n,1],n) for n,t in issued.items() if t==1 and n not in d["active"])
            woken = d["waiting"]-len(ready)
            sleeping = done[woken:]
            require(woken>=0 and len(sleeping)==detail["sleepers"], "sleep queue")
            live = set().union(*(paths[p] for p in active))
            charge = len(live)+sum(charges[p]-len(paths[p]) for p in active)
            require(charge==detail["reserved"],"live occupancy")
            held = set().union(*(histories[n] for _,n in sleeping))
            capacity = row["pool"]-charge
            curve = frontier(capacity,live,[(paths[p],charges[p]) for p in ready],
                             held,row["concurrency"]-len(active))
            require(curve[0] and all(a is not None and a>=b for a,b in zip(curve,curve[1:])
                                      if b is not None),"admissible unprotected task")
            yield dict(window=row["window"],scenario=row["scenario"],repeat=row["repeat"],
                       decision=i,at_ms=d["at_s"]*1000,active=len(active),untouched=len(ready),
                       sleeping=len(sleeping),awake=woken,reserved=charge,free=capacity,
                       distinct_sleep_blocks=len(held-live),fits_without=curve[0],
                       fits_with_all=curve[-1],
                       displaced=curve[0]-curve[-1] if curve[-1] is not None else None,
                       first_loss=next((j for j,v in enumerate(curve) if v is None or v<curve[0]),None),
                       fits_per_block=curve)
