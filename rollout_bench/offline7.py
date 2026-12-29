"""Rebuild frozen traces from prompt tokens and client events before any R7 timing."""
from collections import Counter
from itertools import combinations,product
from random import Random
from statistics import median
import json
from . import branches7 as b
from .archive5 import table,add
from .audit5 import analyze5
from .dispatch5 import advance,observe,seed
from .roots6 import factory
from .round3_audit import require
from .round3_stats import read_records
from .runner import percentile
from .study3 import ROOT,load,states_for
from .study5 import sha

BASE = ROOT/"experiments"/"round6-supplement"
DEST = ROOT/"experiments"/"round7"


def ci(data):
    n = len(data)
    if not n:
        return [None]*3
    rng = Random(71021)
    draws = (product(data,repeat=n) if n<=6 else (rng.choices(data,k=n) for _ in range(20000)))
    ordered = sorted(median(v) for v in draws)
    return [median(data),percentile(ordered,.025),percentile(ordered,.975)]


def reconstruct(raw,plan,cap=148,variant="V",common=None):
    """Re-evaluate original client events. Alternative releases never feed the next event."""
    calls = {(r["trajectory"],r["turn"]):r for r in raw["requests"]}
    answers = {(r["trajectory"],r["turn"]):r for r in raw["tokens"]}
    states,paths,private,roots = {},{},{},{}
    model = b.Branch(cap,True,len(plan),variant)
    model.known = {p["id"] for p in plan}
    model.route = "return"
    for turn in (1,2):
        for s in states_for(plan,raw["repeat"]):
            name = s.trajectory.id
            if turn==2:
                fst = answers[name,1]
                advance(s,common[name] if common else fst["output_ids"],fst["observation"],True)
            k = name,turn
            states[k] = s
            paths[k] = {tuple(s.prompt[:j]) for j in range(16,len(s.prompt),16)}
            roots[k] = {p for p in paths[k] if len(p)<=min(len(s.trajectory.prompt_ids),s.history-1)}
            private[k] = (len(s.prompt)+b.budget(s)+14)//16-len(paths[k])
    def union(tags,blocks=paths):
        return set().union(*(blocks[t] for t in tags))
    def hard(tags):
        return sum(private[t] for t in tags)+len(union(tags))
    def group(t):
        return calls[t]["group"]
    issued,skips,since = set(),Counter(),{}
    for j,e in enumerate(raw["trace"]["decisions"]):
        live,queue,sleep = [[tuple(t) for t in e[k]] for k in ("active","ready","sleeping")]
        a,r,u = [[states[t] for t in seq] for seq in (live,queue,sleep)]
        sample,now,actual = e["sample"],e["at"],e["index"]
        for tag in queue:
            since.setdefault(tag,now)
        closed = issued.difference(live)
        if any(k[1]==1 for k in closed):
            model.since = since.copy()
            model.bypass = skips.copy()
            model.completed = {t[0] for t in closed if t[1]==1}
            model.returned = {t[0] for t in closed if t[1]==2}
            model.raw = sample
            model.observe(observe(sample,a),u)
            model._handoff(r,a,now)
            v = model.last["v7"]
            current = union(live)
            root = union([k for k in queue+sleep if k[1]>1],roots)-current
            hits = [len(current & paths[k]) for k in queue]
            rank = [(t[1]>1,-hits[i],since[t],i) for i,t in enumerate(queue)]
            hard_cost = [hard(live+[k]) for k in queue]
            debt = [len(root-paths[k]) for k in queue]
            valid = bool(sample and 0<=sample["used"]<=cap and not sample["preemptions"]
                         and (0<=sample["age_ms"]<=150 or (not a and sample["used"]==0))
                         and all(0<=sample["progress"].get(str(seed(s)),0)<=b.budget(s) for s in a))
            price = [f+max(0,d-(16 if valid and s.turn==2 else 0))
                     for s,f,d in zip(r,hard_cost,debt)]
            fit = {i for i,p in enumerate(price) if p<=cap}
            ages = [i for i,t in enumerate(queue) if skips[t] and now-since[t]>=1.8]
            oldest = min(ages,key=lambda i:since[queue[i]],default=None)
            chosen = (min(fit,key=rank.__getitem__,default=None) if not ages else
                      oldest if oldest in fit else None)
            draining = not live and chosen is None
            if draining:
                chosen = min((i for i,x in enumerate(hard_cost) if x<=cap),key=lambda i:since[queue[i]])
            if common is None:
                detail = e["detail"]
                require(list(map(list,zip(hard_cost,price)))==detail["candidates"]
                        and valid==detail["fresh"] and debt==detail["dormant_roots"]
                        and chosen==actual==v["old"] and sorted(fit)==v["old_fit"]
                        and draining==detail["drain"] and rank==v["rank"] and oldest==v["aged"],
                        "root replay "+raw["window"]+" #"+str(j))
            row = dict(window=raw["window"],decision=j,at=now,ready=queue,live=live,sleep=sleep,
                       first_seen=[since[k] for k in queue],ready_at=[calls[k]["ready_s"] for k in queue],
                       aged=oldest,skips=[skips[k] for k in queue],rank=rank,drain=int(draining),
                       gross=v["gross"],hard=hard_cost,D=debt,prices=price,eligible=sorted(fit),
                       choice=actual,validated=v["validated"],valid_fit=v["valid_fit"],state=v["state"],
                       faults=v["faults"],progress=v["counts"],parts=v["debt"],shadow=v["shadow"])
            for code in ("E","L"):
                i = v["shadow"][code]
                if i is None or i==v["validated"] or not v["debt"][i][3]:
                    continue
                t = queue[i]
                opp = dict(window=raw["window"],when="early" if code=="E" else "late",
                           decision=j,position=i,third=t[0],F=hard_cost[i],D=debt[i],quote=price[i],
                           ready_debt=v["debt"][i][0],tool_debt=v["debt"][i][1],
                           missing=v["state"].count("new"),max_progress=max(v["counts"]),
                           M=int(v["shadow"]["M"]==i),S=int(v["shadow"]["S"]==i),T=int(v["shadow"]["T"]==i))
                if code=="E":
                    x = next(q for q in queue if group(q)==group(t) and q!=t)
                    opp.update(mate=x[0],hypothetical_F4=hard(live+[t,x]))
                if raw["case"]=="long_tool":
                    steps,_ = read_records(raw["steps"].encode())
                    spent = sample["step"]-steps[0]["step"]+1
                    active_seeds = {k for s in steps[:spent] for k,_,n in s["tasks"] if n}
                    rem = live+queue+sleep
                    pending = {group(k) for k in rem if calls[k]["seed"] not in active_seeds}
                    least = min(hard(t3) for t3 in combinations(rem,3) if len(set(map(group,t3)))==3)
                    require(len(pending)>=3 and least>cap and not any(s["preemptions"] for s in steps)
                            and all(k[1]==2 and calls[k]["output_tokens"]==192 for k in rem),"bound")
                    opp.update(prefix_steps=spent,topics_with_unstarted_return=len(pending),
                               min_three_topics=least,step_floor=spent+384,observed=len(steps),
                               possible_saving_at_most=len(steps)-spent-384)
                row["opportunity"] = opp
            yield row
        if actual is not None:
            k = queue[actual]
            issued.add(k)
            skips.update(queue[:actual])
            if sample:
                model.sent[seed(states[k])] = sample["ns"]+round(sample["age_ms"]*1e6)


def selftest():
    n = [622,622,609,609]
    require(b.margins(n,[160,224]*2,[10,0,0,0])==(150,9,8),"asymmetric rounding")
    require(b.margins(n,[192]*4,[24,0,0,0])==(168,4,3),"equal rounding")
    require(ci([1,3])==[2,1.075,2.925] and ci([3])==[3]*3,"resampling")
    s = states_for(load(BASE/"frozen/qwen.json.gz")["long_tool"],166)[0]
    k = seed(s)
    def probe(report=None,prior=None,issued=100,**override):
        v = dict(ns=100,age_ms=150,used=32,step=20,preemptions=0,
                 progress={} if report is None else {k:report})
        return b.validate(dict(v,**override),[s],prior or {},{k:issued},148)
    require(probe()==(["new"],[0],[]) and probe(0,issued=99)==(["zero"],[0],[]),"new vs zero")
    require(all(x[2] for x in (probe(issued=99),probe(65),probe(3,{k:4}),probe(age_ms=151),
                              probe(preemptions=1),probe(used=149),probe(progress={k+1:0}),
                              probe(prior={"step":21}),b.validate(None,[s],{},{},148))),"invalid state")
    require(b.choose([148,149],148,[0,1],1,None)==([0],None)
            and b.choose([149],148,[0],None,0)==([],0),"aging or drain")
    return True


def main(out=DEST/"offline"):
    selftest()
    cases = json.loads((BASE/"frozen/protocol.json").read_bytes())["cases"]
    plans = load(BASE/"frozen/qwen.json.gz")
    rows,opps,firsts,inputs,global20 = [],[],[],[],[]
    for path in sorted(BASE.glob("roots-*/attempt-000/raw/*-*_root6.json.gz"))+sorted(
            BASE.glob("roots-*/attempt-000/raw/*-root6.json.gz")):
        raw = load(path)
        name = raw["window"]
        plan = plans[raw["case"]]
        meta = json.loads((path.parents[1]/"manifest.json").read_bytes())
        data = analyze5(meta,cases[raw["case"]],plan,raw,factory)
        require(len(raw["requests"])==16 and data["budget_tokens"]==2048,"load")
        inputs.append(dict(window=name,sha256=sha(path),steps=data["steps"],calls=16,
                           output=sum(v["output_tokens"] for v in raw["requests"])))
        first = dict(window=name)
        raw20 = None
        for r in reconstruct(raw,plan):
            opp = r.pop("opportunity",None)
            if not raw20:
                q = [f+max(0,d-(20 if tag[1]==2 else 0)) for f,d,tag in zip(r["hard"],r["D"],r["ready"])]
                fit = [j for j,p in enumerate(q) if p<=148]
                h = r["aged"]
                alt = (min(fit,key=r["rank"].__getitem__,default=None) if h is None else
                       h if h in fit else None)
                if alt!=r["choice"] and r["live"]:
                    raw20 = dict(legacy20=r["decision"],status=r["state"],reason=r["faults"])
            if opp and not any(x["window"]==name and x["when"]==opp["when"] for x in opps):
                if raw["case"]=="long_tool":
                    aff = load(path.with_name(f"{raw['repeat']}-long_tool-affinity.json.gz"))
                    opp["affinity_steps"] = len(read_records(aff["steps"].encode())[0])
                opps.append(opp)
            for arm,i in r["shadow"].items():
                if i!=r["choice"]:
                    first.setdefault(arm,r["decision"])
                if i!=r["validated"]:
                    first.setdefault(arm+"_vs_V",r["decision"])
            rows.append(r)
        firsts.append(first)
        global20.append(dict(window=name,**(raw20 or {}),validated20=first.get("G"),late=first.get("L")))
    early = [v for v in opps if v["when"]=="early" and "prefix_steps" in v]
    late = [v for v in opps if v["when"]=="late"]
    print(len(inputs),len(rows),len(early),len(late),Counter((r["M"],r["S"],r["T"]) for r in late))
    require(len(inputs)==24 and len(rows)==513 and len(early)==12 and len(late)==22,
            "opportunity count")
    require(all(o["hypothetical_F4"] in (135,137) and o["F"] in (117,118,119)
                and o["D"]==62 and 514<=o["step_floor"]<=515 for o in early),"early shape")
    require(sum(x["M"] for x in late)==19 and all(x["M"]==x["T"]==x["S"] for x in late),"prediction")
    require(all(o["F"] in (135,137) and o["D"]==31 and o["missing"]==2 for o in late),"late shape")
    require(sum(r["shadow"]["flat"]!=r["choice"] for r in rows)==1 and
            not any(r["shadow"]["patched"]!=r["choice"] for r in rows),"approximation")
    counts = {arm:sum(arm in r for r in firsts) for arm in b.OPTIONS}
    print(counts)
    require(sum(x["legacy20"]<x["late"] for x in global20 if x["late"])==20,"legacy G")
    table(out/"global.csv",global20)
    for name,records in (("states",rows),("opportunities",opps),("first",firsts),("inputs",inputs)):
        table(out/(name+".csv"),records)
    add(out/"pass.json",json.dumps(dict(states=len(rows),windows=len(inputs),early=len(early),
        late=len(late),changed_windows=counts,unit=True,
        reachable={a:sum(a in r and r[a]==r.get(a+"_vs_V") for r in firsts)
                   for a in ("E","L")}),sort_keys=True,indent=2).encode())


if __name__=="__main__":
    main()
