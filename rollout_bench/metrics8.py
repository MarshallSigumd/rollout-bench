"""Stage statistics computed from step.tasks and audited physical versions."""
from statistics import median
from itertools import groupby
from unittest.mock import patch
from . import choice8, audit5, audit7
from .study7 import require, read, study6, digest, load, references
from .metrics7 import extract
from .round3_stats import read_records
from .runner import percentile


def validate(meta,plan,case,raw):
    with patch.object(audit5,"decide",choice8.replay):
        w = audit5.analyze5(meta,case,plan,raw,choice8.factory)
    extra,calls,steps = extract(raw,plan,meta)
    w.update(extra)
    ours = raw["strategy"] in choice8.ARMS[:-1]
    rows,done = read_records(raw["steps"].encode())
    cap = meta["pool"]
    require(w["physical_peak"]<=cap and all(x["usable"]==cap for x in rows)
            and raw["server"]["kv_blocks_per_engine"]==cap+1
            and meta["kv_budget_bytes"]==raw["server"]["kv_budget_bytes"]==(cap+1)*196608
            and all(r["guard6"]["enabled"]==ours for r in done),"geometry or free-list mode")
    decisions = raw["trace"]["decisions"]
    for c in calls:
        if ours:
            event = decisions[c["decision"]]
            j = event["index"]
            z = event["detail"]["v8"]
            require(z["hard"][j]==c["full_blocks"]+z["extra"]<=cap and
                    z["commit"]==[c["trajectory"],c["turn"]],"hard budget/receipt")
    if case["fixed"]:
        require(w["output_tokens"]==w["budget_tokens"],"short work")
    w.update(hard_excess=sum(c["full_blocks"]>cap for c in calls),
             safe=not (w["scheduler_preemptions"] or w["rescheduled_tokens"] or
                       (ours and w["shared_duplicate_peak"]) or w["failed_requests"] or w["skipped_requests"]))
    return w,calls,steps,rows


def order_stats(calls):
    t = sorted(c["first_step"] for c in calls)
    return t,t[3]-t[2],t[7]-t[0]


def observe_window(raw,w,calls,steps,rows):
    arm = w["strategy"]
    a = sorted([c for c in calls if c["turn"]==2],key=lambda c:c["decision"])
    first = sorted((c for c in calls if c["turn"]==1),key=lambda c:c["trajectory"])
    require(len(a)==len(first)==8 and w["output_tokens"]==2048 and len(calls)==16 and
            all(c["budget"]==c["output_tokens"]==(64 if c["turn"]==1 else 192) for c in calls)
            and all(c["input_tokens"]==512 for c in first),"P1 work changed")
    t,g,span = order_stats(a)
    events = raw["trace"]["decisions"]
    j = a[1]["decision"]
    z = events[j]["detail"].get("v8",{})
    f = a[2]["decision"]+1
    fourth = events[f]
    u = fourth["detail"].get("v8",{})
    if u:
        require(u["n"]==3 and z["n"]==1,"commit counter")
    valid = bool(u.get("valid"))
    v = [e["detail"].get("v8",{}) for e in events]
    fourth_sent = (a[3]["decision"]==f)
    same = a[0]["group"]==a[1]["group"]
    k,l = a[2]["seed"],a[3]["seed"]
    actual = [{x[0] for x in row["tasks"]} for row in rows]
    lengths = {c["seed"]:c["input_tokens"] for c in calls}
    dec = [{x[0] for x in row["tasks"] if x[1]>=lengths[x[0]]} for row in rows]
    def overlap(sets):
        return sum(k in h and l in h for h in sets)
    def earliest(pred):
        return next((i for i,x in enumerate(v) if x and pred(x,i)),None)
    chance = earliest(lambda x,i:x["chance"])
    diff = earliest(lambda x,i:x["v"]!=events[i]["index"])
    changed = earliest(lambda x,i:x["b"]==18 and x["p16"]!=x["p18"])
    def summary(y):
        return min(u[y]) if u else None
    real = [c["first_step"] for c in a]
    state = None
    if chance is not None:
        e = events[chance]
        state = dict(first=a[0]["trajectory"],inputs=sorted((c["trajectory"],c["input_hash"]) for c in a),
                     ready=e["ready"],age=[e["at"]-b for b in v[chance]["since"]],
                     bypass=v[chance]["bypass"],fit=v[chance]["vfit"],aged=v[chance]["aged"],
                     sample=e["sample"],active=e["active"],sleeping=e["sleeping"])
    s = dict(job=w["job"],window=w["window"],case=w["case"],arm=arm,
             safe=w["safe"],pos=w["pos"],total=len(rows),duration=raw["duration"],
             G=g,t=t,span=span,submit_steps=real,submit_gap=real[3]-real[2],
             third=a[2]["trajectory"],fourth=a[3]["trajectory"],
             actual_overlap=overlap(actual),decode_overlap=overlap(dec),
             output_overlap=overlap([s["output_seeds"] for s in steps]),
             output_starts=[c["first_output_step"] for c in a],
             first=a[0]["trajectory"],second=a[1]["trajectory"],same=same,
             executed=real[:2]==t[:2] and same==arm.startswith("S"),
             opportunity=chance,hit=z.get("hit",False),assigned=z.get("assigned",False),
             miss=v[chance]["misses"] if chance is not None else [],
             deviation=z.get("v")!=events[j]["index"] if z else None,
             first_change=diff,first_credit_change=changed,
             change_number=v[diff]["n"]+1 if diff is not None else None,
             fourth_check=f,valid=valid,state=u.get("states"),aged=u.get("aged"),
             sent=fourth_sent,p16=summary("p16"),p18=summary("p18"),hard=summary("hard"),
             offer=bool(valid and fourth_sent and fourth["index"] in u["fit"]),
             deny=bool(valid and not fourth_sent and not u["fit"] and min(u["hard"])<=w["pool"]
                       and u["aged"] is None),
             triggers=sum(x.get("b")==18 for x in v),
             faults=sum(not x["valid"] for x in v if x),
             ready_queue_p95=percentile([c["client_queue_ms"] for c in a],.95),
             ready_end_p95=percentile([c["ready_latency_ms"] for c in a],.95),
             first_hashes={c["trajectory"]:c["output_hash"] for c in first},
             return_hashes={c["trajectory"]:c["input_hash"] for c in a},
             state_hash=digest(state),order=[c["trajectory"] for c in a],
             group_finish={g:max(c["end_ms"] for c in a if c["group"]==g)
                           for g in sorted(set(c["group"] for c in a))},
             refill=w["history_refill_tokens"],replaced=w["block_replaced_miss_tokens"],
             resident=w["block_resident_miss_tokens"],tail=w["block_tail_miss_tokens"],
             hit_tokens=w["block_history_hit_tokens"],evictions=w["block_window_evictions"],
             first_p95=w["first_p95"],moved=sum(c["moved"] for c in calls))
    details = {}
    for name,i in (("chance",chance),("fourth",f),("split",diff)):
        if i is not None:
            details[name] = dict(i=i,event=events[i])
    details.update(common=state,first=s["first_hashes"],window=raw["window"])
    return s,details


def contrast(records):
    a = {x["arm"]:x for x in records}
    s,d = a["S16"],a["D16"]
    delta = d["G"]-s["G"]
    saving = d["total"]-s["total"]
    checks = dict(assigned=all(x["hit"] and x["assigned"] for x in (s,d)),
                  different=s["second"]!=d["second"],execution=s["executed"] and d["executed"],
                  immediate=s["valid"] and d["valid"] and s["offer"] and d["deny"],
                  gap=delta>=96,steps=saving>0,safe=all(x["safe"] for x in records))
    out = dict(job=s["job"],case=s["case"],success=all(checks.values()),**checks,
               order="SD" if s["pos"]<d["pos"] else "DS",delta=delta,saved=saving,
               same_first=s["first"]==d["first"],same_state=s["state_hash"]==d["state_hash"],
               same_answers=s["first_hashes"]==d["first_hashes"],
               same_inputs=s["return_hashes"]==d["return_hashes"])
    if "D18" in a:
        out.update(delta18=a["D18"]["G"]-a["S18"]["G"],
                   interaction=delta-(a["D18"]["G"]-a["S18"]["G"]),
                   d18_minus_d16=a["D18"]["G"]-d["G"],s18_minus_s16=a["S18"]["G"]-s["G"])
    return out


def stage_result(stage,launches,windows,comp):
    tests = [w for w in windows if w["role"]=="test"]
    safe = all(w["safe"] for w in windows)
    out = dict(stage=stage,starts=len(launches),tests=len(tests),safe=safe,
               clean=sum(not l["flags"] for l in launches),elapsed=sum(l["duration"] for l in launches),
               calls=sum(w["requests"] for w in tests),output=sum(w["output_tokens"] for w in tests))
    if stage=="cal":
        ok = [abs(l["drift"])<=.1 for l in launches]
        out.update(drift=[l["drift"] for l in launches],passed=len(ok)==3 and sum(ok)>=2 and safe)
    elif stage=="aa":
        ratios = {}
        for c in ("long_tool","partial7"):
            pairs = [{w["strategy"]:w["output_tokens_s"] for w in tests if w["job"]==l["job"]
                     and w["case"]==c} for l in launches]
            ratios[c] = [p["blind_A"]/p["blind_B"] for p in pairs]
        out.update(ratios=ratios,passed=len(tests)==16 and out["clean"]>=3 and safe
                   and all(.98<=median(v)<=1.02 for v in ratios.values()))
    elif stage in ("dev","confirm"):
        primary = [x for x in comp if not x["case"].startswith("rotate")]
        need,n = (3,4) if stage=="dev" else (10,12)
        success = sum(x["success"] for x in primary)
        direction = {}
        for k in ("SD","DS"):
            v = [x for x in primary if x["order"]==k]
            if v:
                direction[k] = [len(v),median(x["delta"] for x in v),median(x["saved"] for x in v)]
        sign = len(direction)==2 and all(min(v[1:])>0 for v in direction.values())
        independent = (len({l["job"] for l in launches})==n and
                       len({x["case"] for x in primary})==n and len(primary)==n)
        out.update(success=success,direction=direction,primary=primary,distinct=independent,
                   passed=independent and safe and success>=need and (stage=="dev" or sign))
    else:
        out.update(passed=safe)
    return out
