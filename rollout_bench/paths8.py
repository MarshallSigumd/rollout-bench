"""Separate absolute clocks, queue equality, branch actions and execution."""
from collections import defaultdict
from statistics import median
from .contrasts8 import read_csv, family
from .study7 import read, require, load
from .round3_stats import read_records
from .audit8 import OUT, ROOT8
from .archive5 import table


def segments(t,steps):
    intervals = [t[0],t[1]-t[0],t[2]-t[1],t[3]-t[2],t[7]-t[3],steps-t[7]]
    require(sum(intervals)==steps,"step partition")
    return intervals


def trace(raw,cap):
    events = raw["trace"]["decisions"]
    z = [e["detail"].get("v8",{}) for e in events]
    actions = [(i,e["ready"][e["index"]][0]) for i,e in enumerate(events)
               if e["index"] is not None and e["ready"][e["index"]][1]==2]
    first = actions[2][0]+1
    starts = {}
    rows,done = read_records(raw["steps"].encode())
    for i,s in enumerate(rows):
        for k,_,_ in s["tasks"]:
            starts.setdefault(k,i)
    by = {c["trajectory"]:c for c in raw["requests"] if c["turn"]==2}
    calls = [by[k] for i,k in actions]
    steps = [starts[c["seed"]] for c in calls]
    t = sorted(steps)
    submitted_turn = [i for i,x in enumerate(z) if x and x["b"]==18 and any(t==2 for _,t in events[i]["ready"])]
    p = z[first]
    prices = [i for i in submitted_turn if z[i]["p16"]!=z[i]["p18"]]
    moves = [i for i,x in enumerate(z) if x and x["v"]!=events[i]["index"]]
    admits = [i for i in prices if i in moves and events[i]["index"] is not None]
    if raw["strategy"] in ("S16","D16","S18","D18"):
        require(not any(z[i]["n"]!=3 or not z[i]["assigned"] or not z[i]["valid"]
                        for i in submitted_turn),"out of phase")
    # An immediate fourth with tied starts still contributes a zero interval.
    names = ("to_first","first_to_second","second_to_third","G","fourth_to_last","after_last")
    s = dict(job=raw["job"],case=raw["case"],window=raw["window"],arm=raw["strategy"],
            condition=family(raw["case"]),**dict(zip(names,segments(t,len(rows)))),steps=len(rows),
            first=actions[0][1],second=actions[1][1],commit_order=steps,execution_order=t,
            exact_order=steps[:2]==t[:2],identity_ran=len(set(steps))>0 and len(calls)==8,
            first_aged=p.get("aged") is not None,first_state=p.get("states"),
            without_age=bool(p and p["valid"] and not p["fit"] and min(p["hard"])<=cap and
                             events[first]["index"] is None),
            eligible18=len(submitted_turn),different_price=len(prices),admissions_by18=len(admits),
            movement=len(moves),earliest=moves[0] if moves else None,
            split_after_n=z[moves[0]]["n"] if moves else None,
            split_first=next((i for i in admits),None),
            wait_without_hard=sum(x["valid"] and min(x["hard"])<=cap and not x["fit"]
                                 and e["index"] is None for e,x in zip(events,z) if x),
            same_first_four=steps[:4]==t[:4])
    return s


def main(p,stage,dest=OUT/"summary"):
    rows,shared,criteria = [],[],[]
    cases = defaultdict(dict)
    details = {v["window"]:v for v in read(OUT/stage/"snapshots.json")}
    primary = {(x["job"],x["case"]):x for x in read_csv(OUT/stage/"comparison.csv")}
    for job in p["jobs"].values():
        if job["series"]!=stage:
            continue
        folder, = [x.parent for x in (ROOT8/job["id"]).glob("attempt-*/finished.json")]
        for g in job["groups"]:
            for _,c,arm,label,_ in g:
                raw = load(folder/"raw"/(label+".json.gz"))
                r = trace(raw,job["pool"])
                rows.append(r)
                cases[job["id"],c][arm] = r
    for (j,c),arms in cases.items():
        s,d = arms["S16"],arms["D16"]
        l,r = (details[t["window"]]["common"] for t in (s,d))
        gate = primary[j,c]
        require(int(gate["delta"])==d["G"]-s["G"] and
                int(gate["saved"])==d["steps"]-s["steps"],"primary accounting")
        matches = {name:l is not None and r is not None and l[name]==r[name]
                   for name in ("first","inputs","ready","age","bypass","fit","aged","active","sleeping")}
        structural = all(v for k,v in matches.items() if k!="age")
        other = all(gate[k]=="True" for k in ("assigned","different","gap","steps","safe"))
        relaxed = (other and s["identity_ran"] and d["identity_ran"] and
                   s["first_aged"] is False and d["without_age"] and
                   ("fourth" in details[s["window"]]) and
                   details[s["window"]]["fourth"]["event"]["index"] is not None and
                   details[s["window"]]["fourth"]["event"]["detail"]["v8"]["valid"])
        def admitted_ids(x):
            return sorted(tuple(x["ready"][i]) for i in x["fit"])
        first_check = details[s["window"]]["fourth"]["event"]
        quote = first_check["detail"]["v8"]
        offer = quote["valid"] and first_check["index"] in quote["fit"]
        relaxed_order = (other and s["identity_ran"] and d["identity_ran"] and
                         offer and d["without_age"])
        criteria.append(dict(job=j,case=c,official=gate["success"]=="True",
                 allow_execution_ties_or_reordering=relaxed_order,
                 named_fit=l is not None and r is not None and admitted_ids(l)==admitted_ids(r),
                 s_priority=s["first_aged"],d_priority=d["first_aged"],
                 neither_priority=relaxed_order and not (s["first_aged"] or d["first_aged"])))
        shared.append(dict(job=j,case=c,**matches,structure=structural,all_age=all(matches.values()),
                      both_in_order=s["exact_order"] and d["exact_order"],
                      d_aged=d["first_aged"],official=gate["success"]=="True",relaxed=relaxed,
                      **{k:d[k]-s[k] for k in ("to_first","first_to_second","second_to_third","G",
                                              "fourth_to_last","after_last","steps")}))
    table(dest/(stage+"-paths.csv"),rows)
    table(dest/(stage+"-common-state.csv"),shared)
    table(dest/(stage+"-checks.csv"),criteria)
    return shared
