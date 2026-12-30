"""Same-state opportunity checks. These rows are not additional GPU experiments."""
from collections import defaultdict
from itertools import combinations
from .offline8 import ROOT8, blocks, subset_stats, rankings, first_steps
from .study7 import digest, load, read, write, require
from .study3 import states_for
from .dispatch5 import advance
from .branches7 import choose
from .round3_stats import read_records
from .archive5 import table
from .audit8 import OUT
from .contrasts8 import family


def rebuild(raw,plan,cap):
    seq = raw["trace"]["decisions"]
    trials = [(i,e,e["detail"]["v8"]) for i,e in enumerate(seq) if "v8" in e["detail"]]
    calls = {(r["trajectory"],r["turn"]):r for r in raw["requests"]}
    replies = {(r["trajectory"],r["turn"]):r for r in raw["tokens"]}
    steps,_ = read_records(raw["steps"].encode())
    by_id = {s.trajectory.id:s for s in states_for(plan,raw["repeat"])}
    snap = {}
    for tid,s in by_id.items():
        item = replies[tid,1]
        advance(s,item["output_ids"],item["observation"],True)
        require(len(s.prompt)==calls[tid,2]["input_tokens"],"seam")
        snap[tid] = digest(s.prompt)
    actions = []
    for i,e,z in trials:
        if z["commit"] and z["commit"][1]==2:
            actions.append((i,z["commit"][0]))
    require(len(actions)==8,"missing return")
    idx = [(i,e,z) for i,e,z in trials if z["chance"]]
    require(len(idx)<=1,"repeated intervention")
    info = dict(job=raw["job"],case=raw["case"],arm=raw["strategy"],window=raw["window"],
                valid_checks=sum(z["valid"] for _,_,z in trials),
                invalid_checks=sum(not z["valid"] for _,_,z in trials),
                missing=sum("old" in z["states"] for _,_,z in trials),
                new=sum("new" in z["states"] for _,_,z in trials),
                states=len(trials),chance=None,hit=False)
    first,second = actions[0][1],actions[1][1]
    info.update(first=first,second=second)
    if idx:
        i,e,z = idx[0]
        info.update(chance=i,hit=z["hit"],reason=z["misses"])
        if z["hit"]:
            ids = [q[0] for q in e["ready"]]
            actual = [calls[k,2]["ready_s"] for k in ids]
            require(actual==sorted(actual) and z["valid"] and not e["sleeping"] and
                    not e["active"] and len(ids)==7,"not a common opportunity")
            same, = [k for k in ids if by_id[k].trajectory.group_id==by_id[first].trajectory.group_id]
            diff = next(k for k in ids if k!=same)
            require(ids[z["same"]]==same and ids[z["diff"]]==diff,"wrong alternative")
            nodes = [blocks(by_id[k],True) for k in ids]
            work = [blocks(by_id[k]) for k in ids]
            extra = any(len(work[j]&work[k])!=len(nodes[j]&nodes[k]) for j,k in combinations(range(7),2))
            info.update(S=same,D=diff,V=ids[z["v"]],extra_path=extra,
                        fingerprint=digest([first,ids,[snap[k] for k in ids],z["vfit"],z["bypass"],
                                            z["aged"],[e["at"]-t for t in z["since"]]]))
            if raw["strategy"] in ("S16","D16","S18","D18"):
                require(actions[1][0]==i and second==info[raw["strategy"][0]] and z["assigned"],
                        "assignment was not implemented")
            if cap==148 and not extra:
                costs = [(len(by_id[k].prompt)+calls[k,2]["budget"]+14)//16-32 for k in ids]
                stats = subset_stats(nodes,costs)
                ranks = {k:ids[j] for k,j in rankings(stats).items()}
                info.update(rules=ranks,all_same=all(k==same for k in ranks.values()))
                if second in ids:
                    remaining = [k for _,k in actions[2:]]
                    seeds = {calls[k,2]["seed"] for k in remaining}
                    observed = [len(seeds.intersection(t[0] for t in s["tasks"])) for s in steps]
                    begin = next(n for n,x in enumerate(observed) if x)
                    # Stop the first execution wave on the first completed request.
                    release = min(d["step"]-steps[0]["step"] for d in read_records(raw["steps"].encode())[1]
                                  if d["seed"] in seeds)
                    info.update(prediction16=stats[ids.index(second)]["W"],
                                actual_wave=max(observed[begin:release+1]),price_rows=stats)
    checks = []
    for i,e,z in trials:
        if z["n"]!=3:
            continue
        a16,a18 = [choose(z[n],cap,z["rank"],z["aged"],z["drain"])[1] for n in ("p16","p18")]
        checks.append(dict(index=i,first=not checks,valid=z["valid"],states=z["states"],aged=z["aged"],
                       n=z["n"],assigned=z["assigned"],turn_price=z["b"],extra=z["extra"],
                       min16=min(z["p16"]),min18=min(z["p18"]),hard=min(z["hard"]),
                       queue=e["ready"],v16=a16,v18=a18,actual=e["index"]))
    require(checks and checks[0]["index"]==actions[2][0]+1,"missed first check")
    info.update(checks=checks,first_new=checks[0]["states"]==["new"],
                threshold_flip=checks[0]["v16"]!=checks[0]["v18"])
    return info


def run(p,plans,stage,dest=OUT/"summary"):
    data = []
    for job in p["jobs"].values():
        if job["series"]!=stage:
            continue
        folder, = [x.parent for x in (ROOT8/job["id"]).glob("attempt-*/finished.json")]
        for g in job["groups"]:
            for _,c,arm,label,_ in g:
                if arm=="affinity":
                    continue
                raw = load(folder/"raw"/(label+".json.gz"))
                data.append(rebuild(raw,plans[c],job["pool"]))
    write(dest/(stage+"-common.json"),data)
    rows = []
    for c in sorted({family(r["case"]) for r in data}):
        for a in sorted({r["arm"] for r in data if family(r["case"])==c}):
            v = [r for r in data if family(r["case"])==c and r["arm"]==a]
            rows.append(dict(condition=c,arm=a,n=len(v),
                **{k:sum(bool(x.get(k)) for x in v) for k in ("hit","extra_path","all_same","first_new","threshold_flip")},
                predicted=sum("prediction16" in r for r in v),
                matched=sum("prediction16" in r and r["prediction16"]==r["actual_wave"] for r in v),
                assigned_same_v=sum("V" in r and r["V"]==r["second"] for r in v),
                cases=[r["window"] for r in v]))
    table(dest/(stage+"-common.csv"),rows)
    return rows
