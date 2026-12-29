"""Check whether a simple route reproduces the order and actual scheduled work."""
from collections import Counter,defaultdict
import json
from .archive5 import table
from .audit7 import OUT
from .study7 import DEST,load,read,digest,require
from .round3_stats import read_records


def record(raw):
    decisions = raw["trace"]["decisions"]
    order,changes,first = [],Counter(),{}
    tags = {(r["trajectory"],r["turn"]):r for r in raw["requests"]}
    calls = {r["seed"]:r for r in tags.values()}
    for i,e in enumerate(decisions):
        n = e["index"]
        if n is not None:
            order.append(tuple(e["ready"][n]))
        for arm,j in e["detail"].get("shadows7",{}).items():
            if n!=j:
                changes[arm]+=1
                first.setdefault(arm,dict(decision=i,actual=n,other=j,
                   time_ms=1000*e["at"],ready=e["ready"],active=e["active"]))
    steps,done = read_records(raw["steps"].encode())
    engine = [(s["tasks"],s["preemptions"],s["prefill"],s["replay"]) for s in steps]
    initial = list(dict.fromkeys(k for s in steps for k,x,n in s["tasks"] if n))
    d = [e["detail"] for e in decisions]
    family = raw["strategy"]
    charged = [item["charged7"] for item in d if "charged7" in item]
    if charged:
        require(max(charged)<=steps[0]["usable"],"hard overflow")
    return dict(job=raw["job"],case=raw["case"],window=raw["window"],arm=family,
              route=raw["policy"].get("route"),changes=dict(changes),first=first,
              service_order=digest(initial),order=digest(order),work=digest(engine),
              decision_ms=sum(e["cost_ns"] for e in decisions)/1e6,
              preemptions=sum(v["preemptions"] for v in done),replay=sum(v["replay"] for v in done),
              charged_max=max(charged,default=None),duration_s=raw["duration"],
              new_fill=sum(x.get("reason")=="fill" for x in d),
              positive=sum(x.get("fresh",False) is True for x in d),
              active_nonfull=sum(e["index"] is not None and bool(e["active"]) for e in decisions),
              prompts=digest([calls[k]["input_tokens"] for k in initial]))


def fill_events(raw):
    requests = {(r["trajectory"],r["turn"]):r for r in raw["requests"]}
    for i,e in enumerate(raw["trace"]["decisions"]):
        d = e["detail"]
        caps = sorted(requests[tuple(e["ready"][j])]["budget"] for j in d["hard7"])
        if len(caps)<2:
            cause = "fewer than two admissible"
        elif caps[0]==caps[-1]:
            cause = "same length"
        elif not d["fresh"]:
            cause = "no reliable progress"
        elif caps[0]+1>d["release_steps"]:
            cause = "release too soon"
        elif d["filler7"] is not None:
            cause = "filler in flight"
        elif not d["fills7"]:
            cause = "insufficient step space"
        else:
            cause = "insert"
        require((cause=="insert")==bool(d["fills7"])==(d["reason"]=="fill"),"fill accounting")
        yield dict(job=raw["job"],case=raw["case"],window=raw["window"],decision=i,
                   at_ms=1000*e["at"],active=len(e["active"]),hard_budgets=caps,
                   progress=d["progress7"],states=d["states7"],until_release=d["release_steps"],
                   selected=e["index"],longest=d["shadows7"]["longest"],outcome=cause)


def analyze(stage):
    results = []
    fill = []
    grouped = defaultdict(dict)
    for folder in sorted(DEST.glob(stage+"-*/attempt-*")):
        if not (folder/"checked.json").exists():
            continue
        for _,case,arm,label,role in read(folder/"manifest.json")["order"]:
            if role=="test":
                raw = load(folder/"raw"/(label+".json.gz"))
                if arm=="fill7":
                    fill.extend(fill_events(raw))
                r = record(raw)
                grouped[r["job"],case][arm]=r
                results.append(r)
    pairs = []
    for (job,case),data in grouped.items():
        for a,r in data.items():
            for b,c in data.items():
                if b==a:
                    continue
                pairs.append(dict(job=job,case=case,arm=a,control=b,same_submissions=int(r["order"]==c["order"]),
                  same_first_schedule=int(r["service_order"]==c["service_order"]),
                  identical_engine_work=int(r["work"]==c["work"]),decision_ms=r["decision_ms"]-c["decision_ms"],
                  makespan_ms=1000*(r["duration_s"]-c["duration_s"]),new_preemptions=r["preemptions"]-c["preemptions"],
                  new_replay=r["replay"]-c["replay"],shadow_changes=r["changes"].get(b)))
    table(OUT/stage/"route.csv",results)
    table(OUT/stage/"route_pairs.csv",pairs)
    if fill:
        table(OUT/stage/"fill.csv",fill)
    print("ROUTES",stage,len(results))


if __name__=="__main__":
    import sys
    for stage in sys.argv[1:]:
        analyze(stage)
