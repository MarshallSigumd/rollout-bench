"""Rebuild observed client and reference paths off-line. No inference or new samples."""
from __future__ import annotations
import argparse
from collections import Counter
import csv
import gzip
import io
import json
import time
from .lock10 import ROOT, OUT, verify, read, sha, encoded, require, publish
from . import client9, audit9, engine9, audit7
from .study7 import digest

DEST = OUT / "actual"
OLD = ROOT / "experiments/round9"
CAL = OLD / "cal-00/attempt-000"
R8 = ROOT / "experiments/round8"


def csvfile(rows):
    stream = io.StringIO(newline="")
    w = csv.DictWriter(stream, list(rows[0]), lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
    return stream.getvalue().encode()


def envelope(a, b):
    require(a["ns"] <= a["until"] <= b["ns"] <= b["until"], "old clock")
    return b["until"] - a["ns"]


def reference(samples, spans):
    flags = []
    origin = samples[0]["ns"]
    for j, r in enumerate(samples):
        wall = audit7.stamp(r["utc"])
        before = samples[j-1] if j else None
        span = envelope(before, r) if before else None
        flags.append(dict(number=j+1, start_ns=r["ns"]-origin, end_ns=r["until"]-origin,
                          in_range=spans[0][0] <= wall <= spans[-1][1],
                          in_windows=sum(lo<=wall<=hi for lo,hi in spans),
                          mib_present=r["mib"] is not None,
                          envelope_ns=span, over_4s=span>4_000_000_000 if j else None))
    return flags


def performance(spans, rates):
    a, b, c = [sum(v)/2 for v in spans]
    require(a < b < c and min(rates)>0, "reference clocks")
    interpolated = rates[0]+(rates[2]-rates[0])*(b-a)/(c-a)
    return dict(first_to_last=rates[2]/rates[0]-1, middle=rates[1]/interpolated-1,
                reference_rates=rates)


def tails(calls):
    last = max(c["first_step"] for c in calls if c["turn"]==2)
    slow = max(c["end_ms"] for c in calls)
    return dict(last_return_step=last, end_ms=slow, slowest="|".join(sorted({
                    str(c["group"]) for c in calls if c["end_ms"]==slow})),
                last_return_ids="|".join(sorted(c["trajectory"] for c in calls
                    if c["turn"]==2 and c["first_step"]==last)),
                peak_refill=max(c["history_refill_tokens"] for c in calls if c["turn"]==2))


def trace(raw, meta, case, plan, old, source):
    w, calls, steps, rows = client9.validate(raw,meta,case,plan,old)
    policy = raw["strategy"]
    if policy.startswith("blind"):
        policy = "affinity"
    work = sum(c["output_tokens"] for c in calls)
    require(len(calls)==16 and work==w["budget_tokens"]==2048 and
            all(c["issued_budget"]==c["budget"]==c["output_tokens"] for c in calls),
            "work changed")
    require(len(steps)==w["steps"] and raw["duration"]>0, "clock denominator")
    if not old:
        require(raw["role"] in ("before","middle","after") and policy=="affinity", "R9 role")
        audit9.endpoints(w,raw,calls,rows,plan,False)
    d = client9.audit(raw,plan,calls,policy)
    by = {c["seed"]:c for c in calls}
    sent = [x["q"][x["observed"]] for x in d if x["observed"] is not None]
    first = [s for i,r in enumerate(rows) for s,_,_ in r["tasks"] if by[s]["first_step"]==i]
    require(set(first)==set(sent)==set(by) and len(first)==len(sent)==len(calls), "real submissions")
    ahead = {s:i for i,s in enumerate(d[0]["q"])}
    fields = ("trajectory group sample turn seed input_tokens history_tokens budget output_tokens "
              "cached_tokens history_refill_tokens full_blocks decision ready_ms decision_ms issue_ms "
              "receive_ms enqueue_ms execution_ms first_step first_step_ms first_output_step first_token_ms "
              "release_step release_ms end_ms client_queue_ms ready_latency_ms hit_same hit_other "
              "replaced_miss resident_miss tail_miss input_hash output_hash").split()
    people = [dict(window=w["window"],initial_rank=ahead.get(s), submit_rank=i,
                   execute_rank=first.index(s), **{k:by[s].get(k) for k in fields})
              for i,s in enumerate(sent)]
    keys = ("job window strategy repeat steps decisions physical_peak version_count max_bypass "
            "scheduler_preemptions rescheduled_tokens decisions_ms read_ms client_ms first_p95 second_p95 "
            "mean_step_ms four_output_steps four_decode_steps history_refill_tokens").split()
    entry = dict(source=source, case=raw["case"], role=raw["role"], calls=len(calls), output=work,
                 duration_s=raw["duration"], tokens_s=work/raw["duration"],
                 engine_receive_known=sum(x["receive_ms"] is not None for x in people),
                 guard_ms=w.get("guard_ms"), different_ah=sum(x["A"]!=x["H"] for x in d),
                 states_sha=digest(d), **tails(calls), **{k:w[k] for k in keys})
    require(sum(x["history_refill_tokens"] or 0 for x in people)==entry["history_refill_tokens"],
            "identity accounting")
    return entry, people


def build():
    base = verify("base")
    verify("actual")
    p = read(R8/"frozen/protocol.json")
    plans = json.loads(gzip.decompress((R8/"frozen/qwen.json.gz").read_bytes()))
    index = {f:h for h,f in (s.split("  ",1) for s in (OLD/"sha256.txt").read_text("utf8").splitlines())}
    server = CAL/"server9.json"
    require(sha(server)==index[server.relative_to(OLD).as_posix()], "service receipt")
    root = read(server)["pid"]
    scores, ids, spans, salts = [], [], [], set()
    for pos, src in enumerate(base["window_order"]):
        path = ROOT/src
        raw = json.loads(gzip.decompress(path.read_bytes()))
        meta = read(path.parents[1]/"manifest.json")
        old = pos<80
        c = raw["case"]
        require(raw["cache_salt"] not in salts and raw["job"]==meta["job"] and
                [raw[k] for k in ("repeat","case","strategy","window","role")] in meta["order"] and
                (raw["role"]=="test")==old and raw["plan_hash"]==p["plans"]["qwen"][c], "provenance")
        salts.add(raw["cache_salt"])
        w, people = trace(raw,meta,p["cases"][c],plans[c],old,src)
        scores.append(w)
        ids.extend(people)
        if not old:
            spans.append([audit7.stamp(raw[k]) for k in ("start_utc","end_utc")])
    owners = read(CAL/"owners.json")
    require(len({tuple(engine9.check_tree(r,root)) for r in owners})==1, "old parent chain")
    points = reference(owners, spans)
    totals = {}
    for name, group in (("r8",scores[:80]), ("r9",scores[80:])):
        totals[name] = dict(windows=len(group), **{key:sum(r[key] for r in group) for key in
            ("steps","calls","output","decisions","rescheduled_tokens","scheduler_preemptions",
             "engine_receive_known")})
    for group in ("fixed","rotate"):
        a = [w for w in scores[:80] if w["case"].startswith(group) and w["strategy"] in ("affinity","hard")]
        totals[group] = dict(windows=len(a), decisions=sum(s["decisions"] for s in a),
                             different_ah=sum(s["different_ah"] for s in a))
    rate = performance(spans, [s["tokens_s"] for s in scores[80:]])
    expected = read(CAL/"checked.json")["summary"]
    require(abs(rate["middle"]-expected["mid"])<1e-8 and
            abs(rate["first_to_last"]-expected["drift"])<1e-8, "old drift")
    totals["r9"].update(rate, owner_checks=len(points), in_range=sum(p["in_range"] for p in points),
        adjacent=len(points)-1, over_limit=sum(bool(p["over_4s"]) for p in points),
        max_span_ms=max(p["envelope_ns"] or 0 for p in points)/1e6,
        known_process_memory=sum(p["mib_present"] for p in points), chain_rebuilt=True,
        exclusion_proven=False, cal01_first_query="unknown")
    require(totals["r9"]["steps"]==1546 and totals["r9"]["calls"]==48 and totals["r9"]["output"]==6144
            and len(ids)==1328 and totals["r8"]["calls"]==1280, "fixed historical checks")
    require([(totals[k]["decisions"],totals[k]["different_ah"]) for k in ("fixed","rotate")]==
            [(210,0),(226,9)], "old decisions")
    return {"windows.csv":csvfile(scores), "identities.csv":csvfile(ids),
            "envelopes.csv":csvfile(points), "summary.json":encoded(totals)}


def main():
    arg = argparse.ArgumentParser()
    arg.add_argument("--write", action="store_true")
    args = arg.parse_args()
    t, cpu = time.monotonic(), time.process_time()
    files = build()
    for f, data in files.items():
        if args.write:
            publish(DEST/f, data)
        require((DEST/f).read_bytes()==data, "rebuild "+f)
    if args.write:
        publish(DEST/"cost.json", encoded(dict(wall_s=time.monotonic()-t, cpu_s=time.process_time()-cpu,
                                             services=0, source_lock=sha(OUT/"frozen/actual.json"))))
    print(files["summary.json"].decode())


if __name__=="__main__":
    main()
