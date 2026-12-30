"""R9 client contract and single-state counterfactuals. Never imported by the engine."""
from collections import Counter
from unittest.mock import patch

from . import audit5, choice8, metrics7, study8
from .study7 import ROOT, load, read, write, require, digest
from .archive5 import table
from .round3_stats import read_records

BASE = ROOT/"experiments"/"round9"
CELLS = {"A0":("affinity","off"), "A1":("affinity","original"),
         "H0":("hard","off"), "H1":("hard","original"),
         "AS":("affinity","stable"), "AD":("affinity","depth")}
LABELS = {"blind_A":"A0","blind_B":"A0","affinity":"A0"}


def cell(label):
    return LABELS.get(label,label)


def factory(label,*args,**kw):
    return choice8.factory(CELLS[cell(label)][0],*args,**kw)


def validate(raw,meta,case,plan,old=False):
    # Actual selections (including all waits) and observer matched to step + release logs.
    with patch.object(audit5,"decide",choice8.replay):
        w = audit5.analyze5(meta,case,plan,raw,choice8.factory if old else factory)
    ext,calls,steps = metrics7.extract(raw,plan,meta)
    w.update(ext)
    rows,done = read_records(raw["steps"].encode())
    cap = meta["pool"]
    require(cap==148 and w["physical_peak"]<=cap and all(x["usable"]==cap for x in rows)
            and raw["server"]["kv_blocks_per_engine"]==cap+1
            and meta["kv_budget_bytes"]==raw["server"]["kv_budget_bytes"]==(cap+1)*196608
            and max(c["full_blocks"] for c in calls)<=cap,"geometry or reservation")
    require(not any(w[k] for k in ("scheduler_preemptions","rescheduled_tokens","failed_requests",
                                   "skipped_requests")),"unsafe work")
    if case["fixed"]:
        require(w["output_tokens"]==w["budget_tokens"]==2048,"short output")
    return w,calls,steps,rows


def owners(sample,live,reserved,cap=148):
    # audit_live has already checked each observed seed and count against the
    # independently reconstructed schedule. A scalar capacity check alone is insufficient.
    require(sample and 0<=sample["used"]<=reserved<=cap and not sample["preemptions"]
            and set(map(int,sample["progress"]))<=set(live),"unattributed occupancy or missing sample")


def audit(raw,plan,calls,policy):
    lookup = {r["seed"]:r for r in raw["requests"]}
    actual,_,_ = metrics7._tokens(raw,plan,lookup)
    names = {(x["trajectory"],x["turn"]):k for k,x in lookup.items()}
    def keys(e,k):
        return [names[tuple(pair)] for pair in e[k]]
    nodes = {k:{tuple(ids[:i]) for i in range(16,len(ids),16)} for k,ids in actual.items()}
    total = {k:(len(ids)+lookup[k]["budget"]+14)//16 for k,ids in actual.items()}
    submitted,seen,sent,last = [],{},{},{}
    skipped = Counter()
    out = []
    for number,e in enumerate(raw["trace"]["decisions"]):
        now,ix,s = e["at"],e["index"],e["sample"]
        live,q = keys(e,"active"),keys(e,"ready")
        active = set().union(*(nodes[k] for k in live))
        reserved = len(active)+sum(total[k]-len(nodes[k]) for k in live)
        if s is not None:
            owners(s,live,reserved)
        state = {}
        for k in live:
            if s is None:
                value = "missing"
            elif str(k) not in s["progress"]:
                value = "new" if s["ns"]<=sent[k] and k not in last else "old"
            else:
                p = s["progress"][str(k)]
                require(type(p) is int and last.get(k,0)<=p<=lookup[k]["budget"],"progress fault")
                last[k] = p
                value = "zero" if p==0 else "decode"
            state[k] = value
        jlist = range(len(q))
        turns = [lookup[k]["turn"] for k in q]
        hits = [len(active & nodes[k]) for k in q]
        price = [reserved+total[k]-hits[j] for j,k in enumerate(q)]
        feasible = [j for j in jlist if price[j]<=148]
        rank_a = sorted(jlist,key=lambda j:(turns[j]==1,-hits[j] if turns[j]==1 else 0,
                                            -lookup[q[j]]["budget"] if turns[j]==1 else 0,j))
        a = next((j for j in rank_a if j in feasible),None)
        since = [seen.setdefault(k,now) for k in q]
        bypass = [skipped[k] for k in q]
        aged = min((j for j in jlist if bypass[j] and now-since[j]>=1.8),
                   key=since.__getitem__,default=None)
        drain = None if live else min(feasible,key=since.__getitem__,default=None)
        opening = not any(k not in live and lookup[k]["turn"]==1 for k in submitted)
        hprice = [p+24*opening for p in price]
        hfit = [j for j in jlist if hprice[j]<=148]
        def pick(marginal=False,reverse=False):
            order = sorted(jlist,key=lambda j:((turns[j]==1) if reverse else (turns[j]>1),
                              price[j] if marginal else 0,-hits[j],since[j],j))
            pick = next((j for j in ([aged] if aged is not None else order) if j in hfit),drain)
            return pick,order
        h,rank_h = pick()
        alt,morder = pick(True)
        reverse,_ = pick(False,True)
        if policy=="affinity":
            require(a==ix,"independent affinity")
        elif policy=="hard":
            v = e["detail"]["v8"]
            require(h==ix and rank_h==v["rank"] and hprice==v["prices"] and v["hard"]==price and
                    aged==v["aged"] and since==v["since"] and bypass==v["bypass"] and
                    hfit==v["fit"] and drain==v["drain"],"independent hard")
        require(ix is None or ix in feasible,"unsafe submission")
        if ix is not None:
            submitted.append(q[ix])
            sent[q[ix]]=e["ns"]
            skipped.update(q[:ix])
        reason = ("same" if a==h else "opening" if opening and a not in hfit else "age" if aged is not None
                  else "class" if reverse!=h else "within")
        out.append(dict(index=number,at=now,ns=e["ns"],q=q,active=live,tool=keys(e,"sleeping"),
                       released=[k for k in submitted if k not in live and (ix is None or k!=q[ix])],
                       full=price,hit=hits,reserved=reserved,hard=feasible,opening=opening,quotes=hprice,
                       fit=hfit,rank_a=rank_a,rank_h=rank_h,rank_m=morder,aged=aged,drain=drain,
                       since=since,skips=bypass,A=a,H=h,class_reverse=reverse,marginal=alt,
                       observed=ix,reason=reason,states=state,stale=not s or s["age_ms"]>150,
                       step=s and s["step"],used=s and s["used"]))
    require(len(submitted)==len(lookup),"missing submissions")
    return out


def r8():
    p,plans = study8.verify()
    dest = BASE/"offline"/"client"
    wins,details = [],{}
    for job in p["jobs"].values():
        if job["series"] not in ("aa","dev"):
            continue
        folder = study8.ROOT8/job["id"]/"attempt-000"
        meta = read(folder/"manifest.json")
        require(meta["protocol"]==digest(p),"old lock")
        for g in job["groups"]:
            for rep,c,arm,label,_ in g:
                raw = load(folder/"raw"/(label+".json.gz"))
                require(raw["strategy"]==arm and raw["window"]==label and raw["repeat"]==rep,"old treatment")
                w,calls,_,rs = validate(raw,meta,p["cases"][c],plans[c],True)
                policy = "affinity" if arm.startswith("blind") else arm
                d = audit(raw,plans[c],calls,policy)
                details[label] = d
                seeds = {r["seed"]:[r["trajectory"],r["turn"]] for r in calls}
                submit = [seeds[x["q"][x["observed"]]] for x in d if x["observed"] is not None]
                wins.append(dict(job=job["id"],window=label,arm=arm,case=c,policy=policy,
                    initial=raw["trace"]["decisions"][0]["ready"],issue=submit,
                    engine_accept=None,first=[[i,seeds[k]] for i,r in enumerate(rs)
                       for k,_,_ in r["tasks"] if any(z["seed"]==k and z["first_step"]==i for z in calls)],
                    decisions=len(d),a_h=sum(x["A"]!=x["H"] for x in d),
                    reverse=sum(x["H"]!=x["class_reverse"] for x in d),
                    marginal=sum(x["H"]!=x["marginal"] for x in d),
                    cap=max(x["full_blocks"] for x in calls),peak=w["physical_peak"],
                    refill=w["history_refill_tokens"],skips=w["max_bypass"]))
    proof = {}
    for name,expected in (("fixed",[210,0,0,5]),("rotate",[226,9,7,3])):
        rows = [u for u in wins if u["case"].startswith(name) and u["arm"] in ("hard","affinity")]
        totals = [sum(r[f] for r in rows) for f in ("decisions","a_h","reverse","marginal")]
        require(totals==expected,str(totals))
        proof[name] = totals
        for i in range(4):
            a,h = [next(w for w in rows if w["case"]==name+str(i) and w["arm"]==k)
                   for k in ("affinity","hard")]
            for key in ("issue","first"):
                pos = next((j for j,(x,y) in enumerate(zip(a[key],h[key])) if x!=y),None)
                a["first_diff_"+key] = h["first_diff_"+key] = pos
    require(len(details)==80,"R8 window count")
    from .study7 import save
    dest.mkdir(exist_ok=True,parents=True)
    table(dest/"windows.csv",wins)
    if (dest/"states.json.gz").exists():
        require(digest(load(dest/"states.json.gz"))==digest(details),"changed prior states")
    else:
        save(dest/"states.json.gz",details)
    write(dest/"checks.json",dict(windows=len(wins),checks=proof,version=digest(p),states=digest(details)))
    print(len(wins),proof)


if __name__=="__main__":
    r8()
