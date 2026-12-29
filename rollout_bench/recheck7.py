"""Additional independent accounting checks. No model, scheduler or write to old sources."""
from collections import Counter,defaultdict
from itertools import combinations
from .archive5 import table
from .study7 import DEST,FROZEN,read,load,verify,require,digest,sha,study6
from .branches7 import OPTIONS,guarded
from .round3_stats import read_records
from .round4_probe import analyze_blocks
from .metrics7 import _tokens
from .adaptive import key
from .campaign7 import GATES
from .audit7 import OUT
from .pilot6 import Tide
from .study3 import states_for
import argparse


def charge(raw,plan,cap):
    calls = {c["seed"]:c for c in raw["requests"]}
    prompts,paths,_ = _tokens(raw,plan,calls)
    seed = {(v["trajectory"],v["turn"]):k for k,v in calls.items()}
    shared = {k:set(v[:(len(prompts[k])-1)//16]) for k,v in paths.items()}
    private = {k:(len(prompts[k])+v["budget"]+14)//16-len(shared[k]) for k,v in calls.items()}
    roots = {k:set(v[:min((calls[k]["history_tokens"]-1)//16,
                 len(prompts[seed[calls[k]["trajectory"],1]])//16)]) if calls[k]["turn"]>1 else set()
             for k,v in paths.items()}
    def together(arr):
        union = set().union(*(shared[k] for k in arr))
        return sum(private[k] for k in arr)+len(union),union
    def topic(k):
        return calls[k]["group"]
    steps,done = read_records(raw["steps"].encode())
    reported = Counter()
    previous,since,skipped = {},{},Counter()
    snapshots,interventions = [],[]
    cap_peak = 0
    salt = raw["cache_salt"]
    for j,e in enumerate(raw["trace"]["decisions"]):
        live,ready,sleep = [[seed[tuple(t)] for t in e[cl]] for cl in ("active","ready","sleeping")]
        v,ix = e["detail"].get("v7"),e["index"]
        for k in ready:
            since.setdefault(k,e["at"])
        if ix is not None:
            f,_ = together(live+[ready[ix]])
            require(f<=cap,"hard overflow")
            cap_peak = max(cap_peak,f)
        if v is not None:
            s = e["sample"]
            if s:
                for k,label in zip(live,v["state"]):
                    if label=="new":
                        require(s["ns"]<=previous[k] and str(k) not in s["progress"],"unsupported new ID")
                    if label=="decode":
                        require(0<s["progress"][str(k)]<=calls[k]["budget"],"unconfirmed progress")
                    reported[label]+=1
            base = together(live)[1]
            price,hard,ranks,flat,patched = [],[],[],[],[]
            groups = {topic(k) for k in ready+sleep if calls[k]["turn"]==2}
            dv = 16 if e["detail"]["fresh"] else 0
            for n,k in enumerate(ready):
                served = live+[k]
                f,u = together(served)
                d = len(set().union(*(roots[z] for z in ready+sleep))-u)
                eligible = int(calls[k]["turn"]==2)
                ranks.append((eligible,-len(shared[k]&base),since[k],n))
                price.append(f+max(0,d-eligible*dv))
                hard.append(f)
                a = 31*len(groups-set(map(topic,served)))
                partial = groups & {topic(z) for z in served if calls[z]["turn"]==1}
                partial -= {topic(z) for z in served if calls[z]["turn"]==2}
                flat.append(f+max(0,a-eligible*dv))
                patched.append(f+max(0,a+len(partial)-eligible*dv))
                require(e["detail"]["candidates"][n]==[f,price[-1]] and
                        e["detail"]["dormant_roots"][n]==d and skipped[k]==v["bypass"][n],
                        "independent price mismatch")
            age = min((n for n,k in enumerate(ready) if skipped[k]>0 and e["at"]-since[k]>=1.8),
                      key=lambda n:since[ready[n]],default=None)
            def pick(prices):
                avail = [n for n,p in enumerate(prices) if p<=cap]
                best = (min(avail,key=ranks.__getitem__,default=None) if age is None else
                        age if age in avail else None)
                if best is None and not live:
                    best = min((n for n,p in enumerate(hard) if p<=cap),key=lambda n:since[ready[n]])
                return avail,best
            require(pick(price)==(v["old_fit"],v["old"]) and pick(v["prices"])==(v["fit"],ix)
                    and age==v["aged"],"ordering")
            for code,vec in (("flat",flat),("patched",patched)):
                fit,chosen = pick(vec)
                snapshots.append(dict(window=raw["window"],decision=j,rule=code,
                      price=int(price!=vec),feasible=int(fit!=v["old_fit"]),action=int(chosen!=v["old"]),
                      wait=int((chosen is None)!=(v["old"] is None)),max_error=max(abs(x-y) for x,y in zip(vec,price))))
            if ix is not None and v["debt"][ix][3] and ix!=v["validated"]:
                trial = v["debt"][ix][3]
                require(v["old"] is None and not v["old_fit"] and not v["valid_fit"] and
                        "decode" in v["state"] and not v["faults"] and price[ix]>cap and hard[ix]<=cap,
                        "extra admission without trigger")
                elapsed = s["step"]-steps[0]["step"]+1
                row = dict(window=raw["window"],decision=j,trigger=trial if type(trial)==int else "L",
                    submitted=ready[ix],elapsed=elapsed,active=len(live),in_queue=len(ready),
                    waiting=len(sleep),F=hard[ix],old=price[ix],price=v["prices"][ix],age_ms=s["age_ms"],
                    ready_debt=v["debt"][ix][0],tool_debt=v["debt"][ix][1],intersection=v["debt"][ix][2],
                    gross=v["gross"][ix],snapshot_used=s["used"],new=v["state"].count("new"))
                if raw["case"]=="long_tool":
                    rem = live+ready+sleep
                    triples = [t for t in combinations(rem,3) if len(set(map(topic,t)))==3]
                    served = {k for st in steps[:elapsed] for k,_,n in st["tasks"] if n}
                    unstarted = {topic(k) for k in rem if k not in served}
                    least = min((together(t)[0] for t in triples),default=None)
                    bound = 384 if least and least>cap and len(unstarted)>=3 else None
                    row.update(min_triple=least,unstarted=len(unstarted),remaining=len(steps)-elapsed,
                               lower_remaining=bound,slack=len(steps)-elapsed-bound if bound else None)
                    if bound:
                        require(len(steps)-elapsed>=bound,"invalid lower bound")
                interventions.append(row)
        if ix is not None:
            previous[ready[ix]]=e["ns"]
            skipped.update(ready[:ix])
    require(all(bool(r["guard6"]["enabled"])==guarded(raw["strategy"]) for r in done),"guard mismatch")
    return dict(window=raw["window"],peak_charge=cap_peak,observations=dict(reported),
                interventions=len(interventions)),snapshots,interventions


def check(stage):
    plans = load(FROZEN/"qwen.json.gz")
    sums,flat,actions = [],[],[]
    for folder in sorted(DEST.glob(stage+"-*/attempt-*")):
        if not (folder/"checked.json").exists():
            continue
        meta = read(folder/"manifest.json")
        for _,case,arm,label,role in meta["order"]:
            if role!="test" or arm.removesuffix("_plain") not in OPTIONS:
                continue
            raw = load(folder/"raw"/(label+".json.gz"))
            if raw["policy"]["route"]!="return":
                continue
            summary,rows,interventions = charge(raw,plans[case],meta["pool"])
            sums.append(summary)
            flat.extend(rows)
            actions.extend(interventions)
    for name,rows in (("ledger",sums),("approx",flat),("interventions",actions)):
        if rows:
            table(OUT/stage/(name+".csv"),rows)
    print("LEDGER",stage,len(sums),len(flat)//2,len(actions))


def large(p):
    q = load(FROZEN/"qwen3b.json.gz")
    out = []
    for case,plan in q.items():
        x = p["cases"][case]
        policy = Tide(1536,True,x["concurrency"],"tide")
        ready = [s for s,v in zip(states_for(plan,470),plan) if v["arrival_ms"]==0]
        route = policy._classify(ready)
        # The only code added to Roots is reached on the return route.
        out.append(dict(case=case,route=route,initial=len(ready),concurrency=x["concurrency"],
                        branches_reachable=route=="return",**p["loads"]["qwen3b"][case]))
    table(OUT/"large-routes.csv",out)
    print("3B",[(r["case"],r["route"]) for r in out])


if __name__=="__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("stages",nargs="*")
    args = cli.parse_args()
    large(verify())
    for name in args.stages:
        check(name)
