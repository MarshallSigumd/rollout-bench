"""Independently replay finite/arriving plans, physical block events and live decisions."""
from __future__ import annotations

from collections import Counter, defaultdict
from statistics import fmean
import argparse
import csv
import json
from pathlib import Path

from .bench import json_file
from .dispatch5 import advance, decide, ident, make_policy, seed
from .feedback import judge
from .live_audit5 import audit_live
from .plans5 import spec5
from .round3_audit import require, validate_engine, prefix_costs
from .round3_stats import read_records
from .round4_probe import analyze_blocks
from .runner import summarize, percentile
from .study3 import digest, load, states_for
from .study5 import sha, windows


def p95(values):
    return percentile(list(values),.95)


def index(records,expected):
    data={(r["trajectory"],r["turn"]):r for r in records}
    require(len(data)==len(records) and data.keys()==expected,"duplicate, skipped or unknown call")
    return data


def replay5(plan, case, raw, meta, done, policy_factory=make_policy):
    states=states_for(plan,raw["repeat"])
    spec=spec5(case)
    n=spec.groups*spec.samples_per_prompt
    tags={(s.trajectory.id,t) for s in states for t in range(1,spec.turns+1)}
    calls,outputs=(index(raw[key],tags) for key in ("requests","tokens"))
    require(len(tags)==n*spec.turns and len(done)==len(tags),"sample cardinality")
    completed={d["seed"]:d for d in done}
    tasks={p["id"]:p for p in plan}
    policy=policy_factory(raw["strategy"],meta["pool"],meta["apc"],spec,
                       pilot=meta.get("revision5",1)==1)
    arrival={p["id"]:p["arrival_ms"]/1000 for p in plan}
    zero=raw["trace"]["zero"]
    prompts={}
    issued=set()
    skipped=Counter()
    ready=[]
    active={}
    sleepers={}
    previous=-1
    pending=list(states)
    for event in raw["trace"]["decisions"]:
        at=event["at"]
        require(previous<=at<=raw["duration"] and event["ns"]/1e9>=zero+at-1e-6,
                "decision clock")
        previous=at
        keep=list(map(tuple,event["active"]))
        require(keep==[k for k in active if k in keep] and len(keep)<spec.concurrency,
                "unknown running request or concurrency overflow")
        for tag in list(active):
            if tag in keep:
                continue
            s=active.pop(tag)
            r=calls[tag]
            require(r["end_s"]<=at+1e-7,"client released a live request")
            if s.turn<spec.turns:
                item=outputs[tag]
                p=tasks[tag[0]]
                obs=(p["feedback_options"][r["verdict"]] if case["kind"]=="feedback"
                     else p["observations"][s.turn-1])
                require(item["observation"]==obs,"changed tool response")
                advance(s,item["output_ids"],obs,case["kind"] in ("tool","feedback"))
                arrival[tag[0]]=r["end_s"]+p["wait_ms"]/1000
                sleepers[tag[0]]=s
        # Match the release heap, including equal timestamps with stable plan order.
        waiting=[s for s in states if s.trajectory.id in sleepers or s in pending]
        matured=sorted((s for s in waiting if arrival[s.trajectory.id]<=at+1e-9),
                       key=lambda s:arrival[s.trajectory.id])
        for s in matured:
            if s.turn==1:
                pending.remove(s)
            else:
                del sleepers[s.trajectory.id]
            ready.append(s)
        if matured:
            ready.sort(key=lambda s:(s.turn==1,arrival[s.trajectory.id]))
        asleep=sorted([s for s in states if s.trajectory.id in sleepers],
                      key=lambda s:arrival[s.trajectory.id])
        require(list(map(ident,ready))==event["ready"] and list(map(ident,asleep))==event["sleeping"],
                "future arrival, stale queue or unreported tool")
        require(event["sample"] is None or event["sample"]["ns"]<=event["ns"],
                "noncausal engine observation")
        choice=decide(policy,ready,list(active.values()),at,asleep,event["sample"])
        require(choice==event["index"] and digest(getattr(policy,"last",{}))==digest(event["detail"]),
                "policy decision not reproducible")
        if choice is None:
            require(active or asleep,"deadlock")
            continue
        for overtaken in ready[:choice]:
            skipped[tuple(ident(overtaken))]+=1
        s=ready.pop(choice)
        tag=tuple(ident(s))
        row=calls[tag]
        ids=outputs[tag]["output_ids"]
        d=completed[seed(s)]
        budget=s.trajectory.budgets[s.turn-1]
        require(tag not in issued and not row["error"] and not row["rejected"] and row["retries"]==0,
                "request repeated, rejected or failed")
        require(row["group"]==s.trajectory.group_id and row["sample"]==s.trajectory.sample_id and
                row["seed"]==seed(s) and row["history_tokens"]==s.history and
                row["history_refill_tokens"]==max(0,s.history-d["cached"]) and
                row["input_tokens"]==d["prompt"]==len(s.prompt) and
                row["cached_tokens"]==d["cached"] and row["output_tokens"]==d["output"]==len(ids)
                and row["issued_budget"]==row["budget"]==budget==d["budget"]
                and len(s.prompt)+budget<=meta["max_context"],"identity or budget")
        require(row["full"]==(len(ids)==budget) and
                ((row["full"] and row["finish_reason"]=="length" and
                  d["status"]=="FINISHED_LENGTH_CAPPED") or
                 (not case["fixed"] and row["finish_reason"]=="stop" and
                  d["status"]=="FINISHED_STOPPED")),"truncation or end condition")
        require(abs(row["ready_s"]-arrival[tag[0]])<1e-6 and
                event["ns"]/1e9-zero<=row["start_s"]+1e-6 and
                arrival[tag[0]]-1e-6<=row["start_s"]<=row["end_s"]<=raw["duration"]
                and abs(row["ready_latency_ms"]-1000*(row["end_s"]-row["ready_s"]))<.01
                and abs(row["client_queue_ms"]-1000*(row["start_s"]-row["ready_s"]))<.01,
                "request clock mismatch")
        if tasks[tag[0]]["reference"] is not None:
            verdict=judge(outputs[tag]["text"],tasks[tag[0]]["reference"])
            require(row["verdict"]==verdict and row["reward"]==int(verdict=="correct"),
                    "reward mismatch")
            if s.turn==1 and case["kind"]=="feedback":
                require(row["feedback"]==verdict and row["first_hash"]==digest(ids),
                        "incorrect verifier")
        prompts[seed(s)]=s.prompt.copy()
        issued.add(tag)
        active[tag]=s
    require(issued==tags and raw["duration"]==max(r["end_s"] for r in calls.values())
            and digest(raw["policy"])==digest(policy.stats() if policy else {}),"admission accounting")
    return prompts,max(skipped.values(),default=0)


def analyze5(meta,case,plan,raw,policy_factory=make_policy):
    require(raw["plan_hash"]==digest(plan) and raw["case"]==case["name"],"plan mismatch")
    steps,done=read_records(raw["steps"].encode())
    decisions=raw["trace"]["decisions"]
    live=audit_live([d[k] for d in decisions for k in ("sample","barrier") if k in d],steps,done)
    prompts,skips=replay5(plan,case,raw,meta,done,policy_factory)
    calls=raw["requests"]
    traces,row=summarize(spec5(case),calls,raw["duration"])
    row.update(validate_engine(raw,row,steps,done,meta))
    blocks,history=analyze_blocks(raw,steps,done)
    row.update(blocks)
    row.update(prefix_costs(calls,prompts))
    row.update(live)
    require(sum(h["tokens"] for h in history if h["outcome"].endswith("_miss"))
            ==(row["history_refill_tokens"] or 0),"history attribution")
    first=[r for r in calls if r["turn"]==1]
    last=[r for r in calls if r["turn"]==spec5(case).turns]
    ends=defaultdict(list)
    scores=defaultdict(set)
    for t in last:
        ends[t["group"]].append(t["end_s"])
        if "reward" in t:
            scores[t["group"]].add(t["reward"])
    for length in sorted({r["budget"] for r in first}):
        row[f"p95_{length}"]=p95(r["ready_latency_ms"] for r in first if r["budget"]==length)
    row.update(job=meta["job"],model=meta["model"],pool=meta["pool"],apc=meta["apc"],
               fixed=case["fixed"],window=raw["window"],repeat=raw["repeat"],
               strategy=raw["strategy"],plan_hash=raw["plan_hash"],
               budget_tokens=sum(sum(p["budgets"]) for p in plan),
               length=sum(r["finish_reason"]=="length" for r in calls),
               stop_at_cap=sum(r["full"] and r["finish_reason"]=="stop" for r in calls),
               decisions=len(decisions),max_bypass=skips,steps=len(steps),
               decisions_ms=sum(d["cost_ns"] for d in decisions)/1e6,
               read_ms=sum(d["read_ns"] for d in decisions)/1e6,
               gate_ms=sum(d.get("gate_ns",0) for d in decisions)/1e6,
               client_ms=raw["client_cpu_ns"]/1e6,group_span_ms=p95(
                   1000*(max(v)-min(v)) for v in ends.values()),
               first_p95=p95(r["ready_latency_ms"] for r in first),
               first_queue_p95=p95(r["client_queue_ms"] for r in first),
               second_p95=p95(r["ready_latency_ms"] for r in calls if r["turn"]==2),
               history_miss=(1-row["history_reuse_rate"] if row["history_tokens"] else None),
               first_reward=sum(t.get("reward",0) for t in first) if scores else None,
               final_reward=sum(t.get("reward",0) for t in last) if scores else None,
               informative_groups=sum(len(v)>1 for v in scores.values()) if scores else None,
               route=raw["policy"].get("route"),prefill=sum(s["prefill"] for s in steps),
               memory_stall=raw["pressure"].get("memory_full_us",0)/1e6/raw["duration"],
               samples=len(raw["samples"]),gpu_missing=sum(r["power_w"] is None for r in raw["samples"]),
               warnings=raw["server"]["warnings"],gpu_peak=raw["server"]["gpu_memory_used_mib_peak"])
    for k in ("power_w","sm_mhz","temperature_c"):
        values=[s[k] for s in raw["samples"] if s[k] is not None]
        row[k]=fmean(values) if values else None
    return row


def audit_job(root, protocol, job, complete=True, tokenizer=None):
    model=job["model"]
    key=job["id"]
    folder=root/key
    plans=load(root/"frozen"/(model+".json.gz"))
    meta=json.loads((folder/"manifest.json").read_text())
    conf=protocol["models"][model]
    require(meta["job"]==key and meta["protocol"]==digest(protocol)
            and meta["model"]==model and meta["pool"]==job.get("pool",conf["pool"])
            and meta["apc"]==job.get("apc","on") and meta["service_model"]==conf["name"]
            and meta["max_context"]==conf["shape"][0],"job identity")
    schedule=list(windows(job))
    from .retry5 import audit_replacement
    replacements,prior_salts=audit_replacement(folder,meta,protocol,plans,job)
    require(digest(schedule)==digest(protocol["schedule"][key]),"order changed")
    if complete:
        require({p.name for p in (folder/"raw").glob("*.json.gz")}==
                {r[3]+".json.gz" for r in schedule},"missing or extra results")
    # The monotonic clock starts anew after a VM reboot. Use the UTC launch
    # records across sessions and enforce monotonicity within each session.
    previous,matched={False:0,True:0},{}
    for repeat,name,arm,label in schedule:
        file=folder/"raw"/(label+".json.gz")
        if not file.exists() and not complete:
            break
        raw=load(file)
        require(raw["strategy"]==arm and raw["repeat"]==repeat and raw["job"]==key and
                raw["window"]==label and raw["plan_hash"]==protocol["plans"][model][name],
                "incorrect window")
        retry=label in replacements
        require(raw["trace"]["zero"]>=previous[retry],"changed run order")
        previous[retry]=raw["trace"]["zero"]+raw["duration"]
        case=protocol["cases"][name]
        try:
            require(raw["cache_salt"] not in prior_salts,"old salt reused in retry")
            row=analyze5(replacements.get(label,meta),case,plans[name],raw)
            row["retry_group"]=label in replacements
        except Exception as exc:
            raise ValueError(f"{key}/{label}: {exc}") from exc
        if tokenizer:
            for t in raw["tokens"]:
                if "text" in t:
                    require(tokenizer.decode(t["output_ids"],skip_special_tokens=True)==t["text"],
                            "decoded answer mismatch")
        ids={(r["trajectory"],r["turn"]):(r["seed"],r["budget"],r["input_tokens"]
             if r["turn"]==1 or case["fixed"] else None) for r in raw["requests"]}
        require(matched.setdefault((name,repeat),ids)==ids,"unmatched arms")
        row.update(raw_sha256=sha(file),salt=raw["cache_salt"])
        yield row


def audit5(root, selected=(), complete=True, decode=False):
    protocol=json.loads((root/"frozen"/"protocol.json").read_text())
    rows=[]
    for job in protocol["config"]["jobs"]:
        if selected and job["id"] not in selected:
            continue
        tok=None
        if decode:
            from tokenizers import Tokenizer
            from .local import HOME
            tok=Tokenizer.from_file(str(HOME/"models"/protocol["models"][job["model"]]["name"]/"tokenizer.json"))
        data=list(audit_job(root,protocol,job,complete,tok))
        print(job["id"],len(data),sum(r["requests"] for r in data),
              sum(r["output_tokens"] for r in data),flush=True)
        rows.extend(data)
    require(rows and len({r["salt"] for r in rows})==len(rows),"empty run or reused salt")
    return rows


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("root",type=Path)
    cli.add_argument("jobs",nargs="*")
    cli.add_argument("--partial",action="store_true")
    cli.add_argument("--decode",action="store_true")
    cli.add_argument("--output",type=Path)
    args=cli.parse_args()
    rows=audit5(args.root,args.jobs,not args.partial,args.decode)
    if args.output:
        if args.partial:
            raise ValueError("Cannot publish incomplete data")
        from .bench import csv_file
        csv_file(args.output,rows)
