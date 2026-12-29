"""CPU-only independent post-processing, no simulated timing is counted as a GPU result."""
from collections import Counter,defaultdict
import argparse
import csv
from datetime import datetime,timedelta
import gzip
import io
import json
from pathlib import Path
from statistics import median
from .archive5 import add,table
from .feedback7 import rows as feedback,identities
from .study7 import DEST,FROZEN,read,write,load,verify,digest,require,sha,study6,validate
from .campaign7 import GATES,seconds
from .offline7 import BASE
from .branches7 import Branch
from .study3 import states_for
from .dispatch5 import advance,observe,seed
from .round3_stats import read_records

OUT = DEST/"analysis"


def stamp(z):
    return datetime.fromisoformat(z).timestamp()


def emit(path,rows):
    if not rows:
        return
    f = io.StringIO(newline="")
    w = csv.DictWriter(f,list(dict.fromkeys(k for r in rows for k in r)),lineterminator="\n")
    w.writeheader()
    for r in rows:
        w.writerow({k:json.dumps(v,ensure_ascii=False,separators=(",",":")) if isinstance(v,(dict,list,tuple))
                   else v for k,v in r.items()})
    add(path,gzip.compress(f.getvalue().encode("utf-8-sig"),compresslevel=5,mtime=0))


def predict(raw,op,steps,calls):
    """Forecast validation uses only actual committed targets; shadows cannot create a release."""
    i,e,selected = op
    pairs = {tuple((c["trajectory"],c["turn"])):c for c in calls}
    submitted = [pairs[tuple(t)] for t in e["active"]]
    s = e["sample"]
    tagged = e["detail"]["v7"]
    index = selected if selected is not None else next(
        (j for j,p in enumerate(tagged["debt"]) if p[-1]),None)
    if index is None:
        return {}
    target = pairs[tuple(e["ready"][index])]
    trial = tagged["debt"][index][-1]
    point = s["step"]-steps[0]["engine_step"]
    pool = [*submitted,target] if selected is not None else submitted
    until = min(x["release_step"] for x in pool)
    region = steps[max(0,point):until+1]
    out = dict(window=raw["window"],decision=i,trial=trial,submitted=selected is not None,
               target=target["trajectory"],decision_ms=1000*e["at"],active=len(submitted),
               snapshot_step=point,release_step=until,remaining_steps=len(steps)-point-1,
               until_release=until-point,release_ms=min(x["release_ms"] for x in pool),
               actual_peak=max((v["peak"] for v in region),default=None),sample_used=s["used"],
               delay_ms=s["age_ms"],prompt_steps=sum(v["prefill"]>0 for v in region),
               natural_stops=sum(v["finish_reason"]=="stop" for v in pool),
               new=tagged["state"].count("new"),actual_first_step=target["first_step"],
               F=e["detail"]["candidates"][index][0],D=e["detail"]["dormant_roots"][index],
               price=tagged["prices"][index],gross=tagged["gross"][index])
    if selected is not None and isinstance(trial,list) and region:
        # Concurrent newcomers and chunking can change the whole-pool peak.
        out.update(predicted_h=trial[0],steps_error=until-point-trial[0],T=trial[1],M=trial[2],
                   whole_pool_minus_F_M=out["actual_peak"]-(out["F"]-trial[2]))
    return out


def common_choices(raw,plan,variant,frozen):
    """Condition on recorded dispatches; a fourth may have its mate in flight."""
    arms = Branch(148,True,8,variant)
    snapshots = {}
    for turn in (1,2):
        for s in states_for(plan,raw["repeat"]):
            k = s.trajectory.id
            if turn==2:
                advance(s,frozen[k],s.observations[0],True)
            snapshots[k,turn] = s
            arms.known.add(k)
    sent = set()
    for i,e in enumerate(raw["trace"]["decisions"]):
        active,ready,sleep = [[tuple(t) for t in e[z]] for z in ("active","ready","sleeping")]
        a,q,t = [[snapshots[k] for k in tags] for tags in (active,ready,sleep)]
        sample,now,actual = e["sample"],e["at"],e["index"]
        closed = sent-set(active)
        arms.completed = {k for k,n in closed if n==1}
        arms.returned = {k for k,n in closed if n==2}
        for s in ready:
            arms.since.setdefault(s,now)
        if arms.completed:
            arms.raw=sample
            arms.observe(observe(sample,a),t)
            arms._handoff(q,a,now)
            detail=arms.last["v7"]
            yield dict(decision=i,choice=actual,shadow=detail["shadow"],
                       prices=[p for _,p in arms.last["candidates"]])
        if actual is not None:
            sent.add(ready[actual])
            arms.bypass.update(ready[:actual])
            if sample:
                arms.sent[seed(q[actual])] = sample["ns"]+round(sample["age_ms"]*1e6)


def diagnose(raw,w,calls,steps,tables,plan):
    ds = raw["trace"]["decisions"]
    tag = dict(job=raw["job"],window=raw["window"],case=raw["case"],strategy=raw["strategy"])
    first = None
    decisions = 0
    changes = Counter()
    for i,e in enumerate(ds):
        dt = e["detail"]
        v = dt.get("v7")
        ix = e["index"]
        if v is not None:
            decisions += 1
            different = ix!=v["validated"]
            if different and first is None:
                first = (i,e,ix)
            positions = [k for k,p in enumerate(v["debt"]) if p[-1]]
            if positions:
                item = predict(raw,(i,e,ix if ix in positions else None),steps,calls)
                if item:
                    tables["predictions"].append(dict(tag,**item))
            tables["decisions"].append(dict(tag,decision=i,at_s=e["at"],chosen=ix,
                 ready=e["ready"],active=e["active"],sleeping=e["sleeping"],
                 ns=e["ns"],snapshot=(e["sample"] or {}).get("ns"),base=dt["candidates"],
                 D=dt["dormant_roots"],drain=dt["drain"],**v))
            actions = v["shadow"]
        else:
            actions = dt.get("shadows7",{})
        for a,idx in actions.items():
            if idx!=ix:
                if not changes[a]:
                    tables["differences"].append(dict(tag,comparator=a,decision=i,at_s=e["at"],
                          actual=ix,shadow=idx,actual_tag=e["ready"][ix] if ix is not None else None,
                          alternative=e["ready"][idx] if idx is not None else None))
                changes[a] += 1
    w.update(repriced=decisions,action_counts=dict(changes),first_change=first[0] if first else None,
             changed_head=sum(c["head_changed"] for c in calls),moved=sum(c["moved"] for c in calls))
    if first:
        i,e,ix = first
        live = set(map(tuple,e["active"]))
        k = tuple(e["ready"][ix]) if ix is not None else None
        started = {c["group"] for c in calls if c["turn"]==2 and c["decision"]<=i}
        new = [c for c in calls if c["turn"]==2 and c["group"] not in started]
        fits = [(v,c) for c in new for v in c["hard_fit_decisions"] if v>=i]
        following = min(new,key=lambda c:c["decision"],default=None)
        pos = min((j for j,_ in fits),default=None)
        if following:
            separate = min((v for v in following["hard_fit_decisions"] if v>=i),default=None)
            out = dict(tag,first=i,first_ms=1000*e["at"],active=e["active"],
                       trigger=k,remaining_steps=steps[-1]["engine_step"]-e["sample"]["step"],
                       earliest_any=pos,earliest_ms=1000*ds[pos]["at"] if pos is not None else None,
                       actual=following["decision"],next_topic=following["group"],
                       first_fit_next=separate,actual_ms=following["issue_ms"],
                       engine_start=following["first_step"],end_ms=following["end_ms"],
                       remaining_at_start=len(steps)-following["first_step"])
            tables["next"].append(out)
        for c in calls:
            t = c["trajectory"],c["turn"]
            role = ("target" if t==k else "other_active" if t in live else
                    "prior" if c["decision"]<i else "other_queued")
            c.update(role7=role)
    for c in calls:
        c.setdefault("role7","no_change")
    # Same recorded queues, inputs recomputed from an independent, already archived first answer.
    if decisions and raw["case"] in ("long_tool","multi_eos"):
        src = load(next(BASE.glob("roots-00/attempt-000/raw/166-"+raw["case"]+"-affinity.json.gz")))
        frozen = {v["trajectory"]:v["output_ids"] for v in src["tokens"] if v["turn"]==1}
        variant = raw["strategy"].removesuffix("_plain")
        for r in common_choices(raw,plan,variant,frozen):
            tables["common"].append(dict(tag,decision=r["decision"],original=r["choice"],
                         replay=r["shadow"][variant],prices=r["prices"],source=src["window"],
                         first_hash=digest(frozen),shadow=r["shadow"]))
    if raw["case"] in ("feedback7","plain7"):
        tr,groups = feedback(raw,plan)
        tables["feedback"].extend(tr)
        tables["feedback_groups"].extend(groups)


def device(folder,windows):
    trial = read(folder/"manifest.json")
    receipt = read(folder/"finished.json")
    before,mid,after = [next(x for x in windows if x["role"]==role) for role in ("before","middle","after")]
    def interp(t,x,y):
        return x["output_tokens_s"]+(y["output_tokens_s"]-x["output_tokens_s"])*(t-x["stamp"])/(y["stamp"]-x["stamp"])
    drift = receipt["drift"]
    deviation = mid["output_tokens_s"]/interp(mid["stamp"],before,after)-1
    tags = []
    if abs(drift)>.1:
        tags.append("end")
    if max(w["memory_stall"] for w in windows)>.01:
        tags.append("PSI")
    if abs(deviation)>.1:
        tags.append("mid")
    if max(w["max_gap_ms"] for w in windows)>400:
        tags.append("gap")
    overlap = folder.parent/("overlap-"+folder.name.split("-")[-1]+".json")
    records = read(overlap) if overlap.exists() else []
    readings = [r for r in records if before["left"]<=stamp(r[0])<=after["right"]]
    if any(r[2] for r in readings):
        tags.append("overlap")
    for w in windows:
        a,b = (before,mid) if w["stamp"]<mid["stamp"] else (mid,after)
        w.update(corrected=w["output_tokens_s"]*before["output_tokens_s"]/interp(w["stamp"],a,b),
                 drift=drift,middle=deviation,flags="|".join(tags),clean=not tags,day=(
                 datetime.fromisoformat(trial["created_utc"])+timedelta(hours=8)).date().isoformat())
    return dict(job=trial["job"],attempt=folder.name,utc=trial["created_utc"],end=receipt["end"],
            duration=seconds(read(folder/"preflight.json")["utc"],receipt["end"]),
            tests=len(windows)-3,drift=drift,mid=deviation,flags="|".join(tags),
            ref=[x["output_tokens_s"] for x in (before,mid,after)],wall=sum(x["makespan_s"] for x in windows),
            max_gap_ms=max(w["max_gap_ms"] for w in windows),psi_max=max(w["memory_stall"] for w in windows),
            external=sum(bool(r[2]) for r in readings),unknown=sum(bool(r[3]) or r[1] is None for r in readings),
            checks=len(readings),missing_proc=sum(w["process_mib"] is None for w in windows))


def audit(p,stage,decode=False):
    dest = OUT/stage
    jobs = dict(p["jobs"],**read(GATES/"mechanisms.json")["jobs"])
    launches = [j for j in jobs.values() if j["series"]==stage]
    require(launches,"unknown stage")
    model = launches[0]["model"]
    plans = load(FROZEN/(model+".json.gz"))
    if decode:
        from tokenizers import Tokenizer
        from .engine6 import HOME
        tokenizer = Tokenizer.from_file(str(HOME/"models"/p["models"][model]["name"]/"tokenizer.json"))
    t = defaultdict(list)
    for job in launches:
        key = job["id"]
        for folder in sorted((DEST/key).glob("attempt-*")):
            if not (folder/"finished.json").exists():
                continue
            rec = study6.record(folder)
            meta = read(folder/"manifest.json")
            require(meta["protocol"]==digest(p) and meta["job"]==key and meta["model"]==model,
                    "launch mismatch")
            expected = [x for g in job["groups"] for x in g]
            tests = [x for x in meta["order"] if x[-1]=="test"]
            require(tests==expected,"not a whole launch; separate interrupted groups before use")
            rows,step_rows = [],[]
            for pos,(rep,case,arm,label,role) in enumerate(meta["order"]):
                raw = load(folder/"raw"/(label+".json.gz"))
                c = p["cases"][case]
                plan = plans[case]
                require(raw["plan_hash"]==p["plans"][model][case] and raw["strategy"]==arm and
                        raw["repeat"]==rep and raw["role"]==role,"work mismatch")
                if decode:
                    for v in raw["tokens"]:
                        if "text" in v:
                            require(tokenizer.decode(v["output_ids"],skip_special_tokens=True)==v["text"],
                                    "decode mismatch")
                w,calls,steps = validate(meta,plan,c,raw)
                l,r = stamp(raw["start_utc"]),stamp(raw["end_utc"])
                points = [s["elapsed_s"] for s in raw["samples"]]
                w.update(stage=stage,case=case,role=role,pos=pos,reverse=job["reverse"],
                         process_mib=raw["process_mib"],stamp=(l+r)/2,left=l,right=r,
                         max_gap_ms=1000*max(b-a for a,b in zip(points,points[1:])),
                         pgmajfault=raw["pressure"]["pgmajfault"],psi_us=raw["pressure"]["memory_full_us"])
                rows.append(w)
                if role=="test":
                    diagnose(raw,w,calls,steps,t,plan)
                    t["calls"].extend(calls)
                    step_rows.extend(steps)
            t["launches"].append(device(folder,rows))
            t["windows"].extend(rows)
            emit(dest/(key+"-steps.csv.gz"),step_rows)
    require(len(t["launches"])==len(launches),"missing launches")
    if t["feedback"]:
        identity,group = identities(t["feedback"])
        t["feedback_identity"],t["feedback_consensus"] = identity,group
    by_id = defaultdict(list)
    for c in t["calls"]:
        by_id[c["job"],c["case"],c["trajectory"],c["turn"]].append(c)
    for (job,case,tid,turn),values in by_id.items():
        def unique(k):
            return len({x[k] for x in values})
        require(all(unique(k)==1 for k in ("seed","group","sample","budget")),"identity drift")
        if turn==1:
            require(unique("input_hash")==1,"prompt drift")
        t["identity"].append(dict(job=job,case=case,trajectory=tid,turn=turn,arms=len(values),
                    seed=values[0]["seed"],input_variants=unique("input_hash"),output_variants=unique("output_hash"),
                    lengths=unique("input_tokens"),reasons=unique("finish_reason"),
                    stop_at_cap=sum(c["finish_reason"]=="stop" and c["full"] for c in values),
                    outputs=[c["output_tokens"] for c in values]))
    for name,rows in t.items():
        if not rows:
            continue
        if name in ("common","decisions"):
            emit(dest/(name+".csv.gz"),rows)
        else:
            table(dest/(name+".csv"),rows)
    verified = dict(windows=len(t["windows"]),tests=sum(w["role"]=="test" for w in t["windows"]),
                    calls=len(t["calls"]),launches=len(t["launches"]),
                    outputs=sum(c["output_tokens"] for c in t["calls"]),stage=stage)
    write(dest/"audit.json",verified)
    if decode:
        write(dest/"decoded.json",dict(verified,model=model,tokenizer=p["models"][model]["files"]["tokenizer.json"]))
    print("AUDIT",verified,flush=True)


if __name__=="__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("stages",nargs="+")
    cli.add_argument("--decode",action="store_true")
    args = cli.parse_args()
    p = verify()
    for stage in args.stages:
        audit(p,stage,args.decode)
