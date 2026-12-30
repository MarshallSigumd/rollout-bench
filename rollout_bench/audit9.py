"""Recover R9 tables from the frozen schedules, raw windows and device receipts."""
from collections import defaultdict
from statistics import median
from types import SimpleNamespace
import json

from . import audit7, audit8, client9, engine9, protect9, server9, stats9, study6
from .client9 import BASE, CELLS, cell
from .study7 import require, write, read, load, references, digest, sha
from .archive5 import table, add
from .study3 import packed

GATES = BASE/"gates"
OUT = BASE/"analysis"


def difference(x,y):
    return next((i for i,(j,k) in enumerate(zip(x,y)) if j!=k),min(len(x),len(y)) if len(x)!=len(y) else None)


def timeline(raw,rows,calls):
    t0 = raw["trace"]["zero"]
    data = {c["seed"]:c for c in calls}
    receive = []
    for row in rows:
        for r in row["probe9"]["events"]:
            if r["event"]=="execute":
                for seed in r["first"]:
                    data[seed]["execution_ms"] = (r["ns"]/1e9-t0)*1000
            if r["event"] in ("receive","enqueue","lookup","allocate","touch","take"):
                if r["event"]=="receive":
                    receive.append(r["seed"])
                c = data[r["seed"]]
                if r.get("success",True):
                    c.setdefault(r["event"]+"_ms",(r["ns"]/1e9-t0)*1000)
                else:
                    c["failed_allocations"] = c.get("failed_allocations",0)+1
    for c in calls:
        require(c["issue_ms"]<=c["receive_ms"]<=c["enqueue_ms"]<=c["lookup_ms"]<=
                c["touch_ms"]<=c["allocate_ms"]<=c["execution_ms"]<=c["first_step_ms"]<=
                c["release_ms"]<=c["end_ms"]+.001,"engine clock discontinuity")
    return receive


def endpoints(w,raw,calls,rows,plan,shadow):
    from .replay9 import audit_window
    before = raw["trace"]["base"]
    require(not before["used"] and not before["progress"],"stale salt")
    cfg = protect9.config9(raw["cache_salt"],cell(raw["strategy"]))
    policy,mode = CELLS[cfg["arm"]]
    require(mode==cfg["mode"] and cfg["client"]=={"hard":"H","affinity":"A"}[policy],"treatment mismatch")
    observed = protect9.assert_config9(raw,cfg["arm"])
    receive = timeline(raw,rows,calls)
    phys = audit_window(raw,plan,mode,shadow=shadow)
    turns = [r for r in calls if r["turn"]==2]
    total = sum(c["history_tokens"]-min(c["cached_tokens"],c["history_tokens"]) for c in turns)
    require(total==(w["history_refill_tokens"] or 0)==phys["actual_refill"],"refill")
    w.update(client=policy,mode=mode,refill=total,safe=True,engine_queue=receive,
             guard_ms=observed["guard_ns"]/1e6)
    details = dict(window=w["window"],physical=phys,observed=observed)
    if not turns:
        return details
    last = max(c["first_step"] for c in turns)
    people = [c for c in turns if c["first_step"]==last]
    ends = {g:max(c["end_ms"] for c in calls if c["group"]==g) for g in sorted({c["group"] for c in calls})}
    w.update(last=last,last_ms=people[0]["first_step_ms"],last_people=[c["trajectory"] for c in people],
             topic_end=ends,end_ms=max(ends.values()),slowest=max(ends,key=ends.get),
             peak_person=max(c["history_refill_tokens"] for c in turns))
    if not shadow:
        return details
    decisions = client9.audit(raw,plan,calls,policy)
    require(len(turns)==8 and len(calls)==16 and all(
            c["output_tokens"]==c["budget"]==(64 if c["turn"]==1 else 192) for c in calls) and
            all(c["history_tokens"]==576 for c in turns) and
            all(c["input_tokens"]==512 for c in calls if c["turn"]==1),"workload")
    idx = {r["id"]:r for r in plan}
    for c in turns:
        k = c["trajectory"]
        p = idx[k]
        obs = len(p["observations"][0])
        full = (576+obs+192+14)//16
        c.update(observation_len=obs,eos_dedup=576+obs-c["input_tokens"],full_price=full,wait_ms=p["wait_ms"])
        require(c["eos_dedup"] in (0,1) and full in (50,51) and full==(c["input_tokens"]+192+14)//16,
                "seam or declared geometry")
    w.update(direct=phys["direct"],shadow_ok=phys["shadow_ok"],net_saved=phys["net_saved"],
             lost=phys["lost_versions"],floor=phys["floor"],
             full_max=max(x["full_blocks"] for x in calls),
             ready=decisions[0]["q"],sent=[x["q"][x["observed"]] for x in decisions if x["observed"]!=None],
             execution=[[j,k] for j,row in enumerate(rows) for k,_,_ in row["tasks"]
                        if any(x["first_step"]==j and x["seed"]==k for x in calls)],
             different_client=sum(x["A"]!=x["H"] for x in decisions),
             marginal=sum(x["marginal"]!=x["H"] for x in decisions))
    details.update(states=decisions)
    return details


def content(windows,raws):
    differences = []
    for c in sorted({x["case"] for x in windows if x["role"]=="test"}):
        selected = [r for r in raws if r["case"]==c and r["role"]=="test"]
        baseline = next((r for r in selected if r["strategy"] in ("A0","blind_B")),None)
        if not baseline or len(selected)<2:
            continue
        def index(r,key):
            return {(t["trajectory"],t["turn"]):t for t in r[key]}
        ref = index(baseline,"tokens")
        calls = index(baseline,"requests")
        for r in selected:
            if r is baseline:
                continue
            other = index(r,"requests")
            for tag,x in index(r,"tokens").items():
                y = ref[tag]
                require(all(other[tag][k]==calls[tag][k] for k in ("seed","budget","issued_budget","turn",
                               "sample","group","finish_reason","history_tokens")) and
                        x.get("observation")==y.get("observation"),"sampling or tool change")
                first = difference(y["output_ids"],x["output_ids"])
                differences.append(dict(job=r["job"],case=c,base=baseline["strategy"],arm=r["strategy"],
                             trajectory=tag[0],turn=tag[1],first_difference=first,
                             previous=digest(y["output_ids"]),actual=digest(x["output_ids"])))
    return differences


def check(p,plans,job,folder,tok=None):
    receipt = study6.record(folder)
    require(receipt is not None,"incomplete launch")
    m = read(folder/"manifest.json")
    expected = references("qwen",[x for g in job["groups"] for x in g])
    require(m["job"]==job["id"] and m["protocol"]==digest(p) and m["order"]==expected
            and m["model"]=="qwen" and m["packages"]==p["packages"] and m["pool"]==job["pool"]==148
            and m["apc"]=="on" and m["warmups"]==4 and m["max_context"]==2048
            and m["flags"]==server9.flags9(SimpleNamespace(pool=148,kv_bytes=149*196608),"on"),
            "engine settings or order changed")
    records = read(folder/"published.json")
    server = read(folder/"server9.json")
    samples = read(folder/"owners.json")
    root = server["pid"]
    require(len(records)==4+len(expected) and len({x["config"]["salt"] for x in records})==len(records)
            and samples and all(server["ready_ns"]<=r["ns"]<=r["until"]<=server["exit_ns"] for r in samples)
            and len({tuple(engine9.check_tree(r,root)) for r in samples})==1,"tree or salt")
    warmups = load(folder/"warmups.json.gz")
    require(len(warmups)==4,"warmup count")
    for i,x in enumerate(warmups):
        protect9.assert_config9(x,"A0")
        require(records[i]["config"]==protect9.config9(x["cache_salt"],"A0"),"warmup mode")
    windows,calls,steps,raws,proofs = [],[],[],[],[]
    stage = job["series"]
    for pos,(rep,c,label,window,role) in enumerate(expected):
        r = load(folder/"raw"/(window+".json.gz"))
        require([r[k] for k in ("repeat","case","strategy","window","role")]==expected[pos] and
                r["job"]==job["id"] and records[4+pos]["config"]==protect9.config9(r["cache_salt"],cell(label))
                and r["plan_hash"]==p["plans"]["qwen"][c]==digest(plans[c]),"label or input contract")
        if tok:
            for a in r["tokens"]:
                if "text" in a:
                    require(tok.decode(a["output_ids"],skip_special_tokens=True)==a["text"],"decoder mismatch")
        w,cc,ss,rs = client9.validate(r,m,p["cases"][c],plans[c])
        left,right = [audit7.stamp(r[k]) for k in ("start_utc","end_utc")]
        points = [s["elapsed_s"] for s in r["samples"]]
        readings = [s for s in samples if left<=audit7.stamp(s["utc"])<=right]
        prior = [s for s in samples if s["ns"]>=records[4+pos]["ns"] and s["until"]/1e9<=r["trace"]["zero"]]
        require(prior and any(s["mib"]==r["process_mib"] for s in prior) and
                records[4+pos]["ns"]/1e9<=r["trace"]["zero"],"monitor coverage")
        w.update(stage=stage,case=c,role=role,pos=pos,stamp=(left+right)/2,left=left,right=right,
                 process_mib=r["process_mib"] if all(x["mib"] is not None for x in readings) else None,
                 salt=digest(r["cache_salt"]),pgmajfault=r["pressure"]["pgmajfault"],
                 psi_us=r["pressure"]["memory_full_us"],
                 monitor_missing=len(points)<2 or any(s.get(k) is None for s in r["samples"] for k in audit8.CRITICAL),
                 max_gap_ms=1000*max((b-a for a,b in zip(points,points[1:])),default=0))
        evidence = endpoints(w,r,cc,rs,plans[c],role=="test" and stage!="p4")
        windows.append(w)
        if role=="test":
            calls.extend(cc)
            steps.extend(ss)
            raws.append(r)
            proofs.append(evidence)
    info = audit8.device(folder,windows)
    tests = [w for w in windows if w["role"]=="test"]
    info.update(safe=all(x["safe"] for x in windows),calls=sum(x["requests"] for x in tests),
                output=sum(x["output_tokens"] for x in tests),pool=m["pool"])
    require(info["external"]==info["unknown"]==0 and info["checks"],"unable to verify exclusive use")
    pairs,interactions = stats9.comparisons(windows)
    parts = dict(services=[info],windows=windows,calls=calls,steps=steps,proofs=proofs,pairs=pairs,
                 content=content(windows,raws),interaction=interactions)
    return parts


def validated(p,plans,job,folder,tok=None,commit=False):
    parts = check(p,plans,job,folder,tok)
    rec = dict(summary=parts["services"][0],decoded=p["models"]["qwen"]["files"]["tokenizer.json"],
            audit={k:digest(v) for k,v in parts.items()},
            verified=[dict(window=w["window"],tokens=w["output_tokens"],steps=w["steps"],
                        calls=w["requests"],replay=w["rescheduled_tokens"],
                        preemptions=w["scheduler_preemptions"],safe=w["safe"]) for w in parts["windows"]])
    if commit:
        write(folder/"checked.json",rec)
    else:
        require(rec==read(folder/"checked.json"),"checked receipt")
    return parts


def artifacts(stage,parts):
    import gzip
    for name,rows in parts.items():
        if rows:
            if name in ("proofs","steps"):
                add(OUT/stage/(name+".json.gz"),gzip.compress(packed(rows),compresslevel=6,mtime=0))
            else:
                table(OUT/stage/(name+".csv"),rows)


def summarize(stage,parts,save=False):
    rows = defaultdict(list)
    for part in parts:
        for k,v in part.items():
            rows[k].extend(v)
    require(len({x["salt"] for x in rows["windows"]})==len(rows["windows"]),"salt collision")
    noise = median(read(GATES/"aa.json")["noise"]) if stage=="dev" else None
    result = stats9.result(stage,rows["services"],rows["windows"],rows["pairs"],noise)
    if rows["pairs"]:
        rows["sensitivity"] = stats9.sensitivity(rows["pairs"])
    if rows["interaction"]:
        paired = []
        for x in rows["interaction"]:
            r = next(r for r in rows["pairs"] if r["job"]==x["job"] and r["case"]==x["case"])
            paired.append(dict(r,interaction=x["interaction"]))
        rows["sensitivity"].extend(stats9.sensitivity(paired))
    if "success" in result:
        result["conditional_iid_interval"] = stats9.exact(result["success"],len(parts))
    result["hashes"] = {k:digest(v) for k,v in rows.items()}
    if save:
        artifacts(stage,rows)
    return result,rows
