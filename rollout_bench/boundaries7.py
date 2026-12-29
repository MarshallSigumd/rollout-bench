"""Classify early return opportunities by realised ordering, before interpreting timing."""
from collections import Counter
import json
from .archive5 import table
from .audit7 import OUT
from .study7 import DEST,load,read
from .comparisons7 import read_csv


def summarize(stages):
    rows = []
    for stage in stages:
        for folder in sorted(DEST.glob(stage+"-*/attempt-*")):
            if not (folder/"checked.json").exists():
                continue
            for _,case,arm,label,role in read(folder/"manifest.json")["order"]:
                if role!="test" or arm not in ("E","EH","EC","ER","V","L"):
                    continue
                raw = load(folder/"raw"/(label+".json.gz"))
                req = raw["requests"]
                tags = {(c["trajectory"],c["turn"]):c for c in req}
                if not any(c["turn"]==2 for c in req):
                    continue
                end = max(c["end_s"] for c in req if c["turn"]==1)
                back = min(c["end_s"] for c in req if c["turn"]==2)
                counts = Counter()
                evidence = {}
                for j,e in enumerate(raw["trace"]["decisions"]):
                    a,q,t = [list(map(tuple,e[k])) for k in ("active","ready","sleeping")]
                    d = e["detail"]
                    v = d.get("v7")
                    if not v:
                        continue
                    if v["aged"] is not None and v["old_fit"] and v["old"] is None:
                        counts["age_blocks_other_fit"]+=1
                    if any(s[1]!=2 for s in a+q+t) or 2*len(a+q+t)!=len(tags):
                        continue
                    counts["all_pending"]+=1
                    kinds = Counter(tags[k]["group"] for k in a)
                    if len(a)==1 and e["index"] is None:
                        counts["single_wait"]+=1
                        slot = min(range(len(q)),key=lambda i:d["candidates"][i][1])
                        if "single_decision" not in evidence:
                            evidence.update(single_decision=j,single_price=d["candidates"][slot],
                                            single_debt=d["dormant_roots"][slot])
                    if sorted(kinds.values())!=[2]:
                        continue
                    counts["pair"]+=1
                    if v["old_fit"]:
                        reason = "old_fit"
                    elif v["faults"] or "decode" not in v["state"]:
                        reason = "uncertain"
                    elif min(f for f,p in d["candidates"])>148:
                        reason = "hard"
                    elif v["shadow"]["EH"] is not None:
                        reason = "extra_possible"
                    else:
                        reason = "age_or_no_peer"
                    counts[reason]+=1
                    if "pair_decision" not in evidence:
                        evidence.update(pair_decision=j,pair_reason=reason,states=v["state"],
                                        pair_debt=v["debt"],pair_prices=d["candidates"],
                                        pair_choices={n:v["shadow"][n] for n in ("E","EH","EC","ER")})
                rows.append(dict(stage=stage,case=case,window=label,job=raw["job"],arm=arm,
                       first_end_ms=1000*end,return_first_end_ms=1000*back,early_interval_ms=1000*(back-end),
                       initial_route=raw["policy"]["route"],counts=dict(counts),**evidence))
    table(OUT/"boundaries.csv",rows)
    return rows


def role_costs():
    calls = read_csv(OUT/"early"/"calls.csv")
    accounting = []
    for case in ("long_tool","multi_eos"):
        for arm in ("E","EH","EC","ER","L"):
            for j in range(4):
                k = f"early-{j:02d}"
                matching = [x for x in calls if x["case"]==case and x["job"]==k]
                for r in matching:
                    if r["strategy"]!=arm or r["turn"]!="2":
                        continue
                    for baseline in ("affinity","keep_root6"):
                        other, = [x for x in matching if x["strategy"]==baseline and
                            x["trajectory"]==r["trajectory"] and x["turn"]==r["turn"]]
                        rec = dict(case=case,job=k,arm=arm,baseline=baseline,id=r["trajectory"],
                                   bucket=r["role7"],same_input=int(r["input_hash"]==other["input_hash"]),
                                   same_answer=int(r["output_hash"]==other["output_hash"]),
                                   reason=r["finish_reason"],baseline_reason=other["finish_reason"])
                        for field in ("hit_same","hit_other","replaced_miss","resident_miss",
                                      "tail_miss","history_refill_tokens","output_tokens"):
                            rec[field]=int(r[field])
                            rec[field+"_delta"] = int(r[field])-int(other[field])
                        accounting.append(rec)
    table(OUT/"role_costs.csv",accounting)


def after_pair():
    rows = []
    for stage in ("base","early"):
        calls = read_csv(OUT/stage/"calls.csv")
        for event in read_csv(OUT/stage/"interventions.csv"):
            if event["trigger"] not in ("4","L"):
                continue
            label = event["window"]
            subset = [r for r in calls if r["window"]==label and r["turn"]=="2"]
            cut = int(event["decision"])
            started = {r["group"] for r in subset if int(r["decision"])<=cut}
            rest = [r for r in subset if r["group"] not in started]
            if not rest:
                continue
            raw = load(next((DEST/subset[0]["job"]).glob("attempt-*/raw/"+label+".json.gz")))
            ds = raw["trace"]["decisions"]
            next_call = min(rest,key=lambda c:int(c["decision"]))
            for c in rest:
                fits = [j for j in json.loads(c["hard_fit_decisions"]) if j>cut]
                first = min(fits,default=None)
                rows.append(dict(window=label,trigger=cut,request=c["trajectory"],
                         next_issued=int(c is next_call),ready_ms=c["ready_ms"],fit=first,
                         fit_ms=ds[first]["at"]*1000 if first is not None else None,
                         actual=c["decision"],issue_ms=c["issue_ms"],end_ms=c["end_ms"],
                         engine_step=c["first_step"],release_step=c["release_step"],
                         budget=c["budget"],output=c["output_tokens"]))
    table(OUT/"after_pair.csv",rows)


if __name__=="__main__":
    summarize(["early","observation","scope","first","width","cross","unequal","wait"])
    role_costs()
    after_pair()
