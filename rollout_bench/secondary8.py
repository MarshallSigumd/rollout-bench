"""Offline group and arrival checks on R7. Read immutable records, never load a model.

Run from the project root with python -B -m rollout_bench.secondary8.
An output directory can be supplied to main() for independent reconstruction.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime,timedelta
from itertools import product
from math import floor,isfinite
from pathlib import Path
from statistics import median
import csv
import gzip
import hashlib
import io
import json

ROOT = Path(__file__).resolve().parents[1]
R7 = ROOT / "experiments/round7"
OUT = ROOT / "experiments/round8/secondary"
CAP, LIMIT = 148, 8
WIDTH = {"width7", "whole7", "norelease7", "nomargin7", "nosibling7"}
MIX = ("span", "tide", "neutral7", "short7", "age7", "fill7")
CASES = ("mixed_c8", "stream_front", "stream_tail", "unknown7",
         "lengths7", "odd7", "dense6", "sparse6")


def check(cond, reason):
    if not cond:
        raise ValueError(reason)


def encode(x):
    return json.dumps(x, ensure_ascii=False, sort_keys=True,
                      allow_nan=False, separators=(",", ":"))


def sha(data):
    return hashlib.sha256(data).hexdigest()


def pct(xs, q=.95):
    xs = sorted(xs)
    if not xs:
        return None
    k = (len(xs)-1)*q
    i = int(k)
    return xs[i] + (xs[min(i+1, len(xs)-1)]-xs[i])*(k-i)


def file_bytes(rows):
    stream = io.StringIO(newline="")
    wr = csv.DictWriter(stream, list(dict.fromkeys(k for x in rows for k in x)), lineterminator="\n")
    wr.writeheader()
    for x in rows:
        wr.writerow({k: encode(v) if isinstance(v, (dict, list, tuple)) else v for k,v in x.items()})
    return stream.getvalue().encode("utf-8-sig")


def checked_sources():
    catalog = dict(s.split("  ", 1)[::-1] for s in
                   (R7/"sha256.txt").read_text(encoding="utf-8-sig").splitlines())

    def read(name, h=None):
        b = (R7/name).read_bytes()
        check(sha(b) == catalog[name] and (h is None or h == catalog[name]), "digest "+name)
        if name.endswith(".csv"):
            return list(csv.DictReader(io.StringIO(b.decode("utf-8-sig"))))
        return json.loads(gzip.decompress(b) if name.endswith(".gz") else b)

    lock = read("frozen/lock.json")
    protocol = read("frozen/protocol.json", lock["files"]["protocol.json"])
    check(sha(encode(protocol).encode()) == lock["protocol"], "protocol")
    plans = read("frozen/qwen.json.gz", lock["files"]["qwen.json.gz"])
    for name in ("four", "grouped", *CASES):
        check(sha(encode(plans[name]).encode()) == protocol["plans"]["qwen"][name], name)
    def center(d):
        return sum(datetime.fromisoformat(d[x]).timestamp() for x in ("start_utc","end_utc"))/2

    for series in ("cal", "group", "group_off", "arrival"):
        flags = {} if series == "cal" else {x["job"]:x["flags"] for x in
                                           read("analysis/"+series+"/launches.csv")}
        for n in range(3 if series == "cal" else 4):
            job = f"{series}-{n:02d}"
            parent = job+"/attempt-000/"
            meta = read(parent+"manifest.json")
            done = read(parent+"finished.json")
            design = protocol["jobs"][job]
            check(meta["job"] == job and meta["pool"] == CAP and meta["apc"] == "on"
                  and meta["protocol"] == lock["protocol"] and meta["model"] == "qwen", job)
            tests = [u for u in meta["order"] if u[-1]=="test"]
            check(tests == [u for group in design["groups"] for u in group], job+" order")
            run = list(zip(meta["order"], done["rows"], strict=True))
            refs = []
            for spec,receipt in run:
                if spec[-1]!="test":
                    r = read(parent+"raw/"+spec[3]+".json.gz",receipt["sha"])
                    refs.append((center(r),sum(v["output_tokens"] for v in r["requests"])/r["duration"]))
            check(len(refs)==3, "brackets")
            day = (datetime.fromisoformat(meta["created_utc"])+timedelta(hours=8)).date().isoformat()
            for pos, ((rep, case, arm, name, role), receipt) in enumerate(run):
                check(receipt["window"] == name, name)
                if series != "cal" and role != "test":
                    continue
                path = parent+"raw/"+name+".json.gz"
                d = read(path, receipt["sha"])
                check([d[k] for k in ("job","repeat","case","strategy","window","role")] ==
                      [job,rep,case,arm,name,role] and
                      d["plan_hash"] == protocol["plans"]["qwen"][case], name)
                t = center(d)
                (u,f),(v,g) = refs[:2] if t<refs[1][0] else refs[1:]
                factor = refs[0][1]/(f+(g-f)*(t-u)/(v-u))
                tag = dict(job=job, case=case, arm=arm, window=name, series=series,
                           reverse=design["reverse"], pos=pos, flags=flags.get(job, ""),
                           day=day, correction=factor, source=path, sha=receipt["sha"])
                yield tag, d, plans[case]


@dataclass(frozen=True)
class Request:
    name: str
    budget: int
    size: int = 272
    arrival: float = 0

    @property
    def price(self):
        return (self.size+self.budget+14)//16


def ids(e, k):
    return [x[0] for x in e[k]]


class Window:
    """Actual issued, scheduled and completed identities. Outcome checks only."""
    def __init__(self, d, plan):
        self.d = d
        self.events = d["trace"]["decisions"]
        self.zero = d["trace"]["zero"]
        self.calls = {x["trajectory"]:x for x in d["requests"]}
        self.seed = {x["seed"]:x["trajectory"] for x in self.calls.values()}
        self.req = {}
        self.group = {}
        self.issued = {}
        self.first = {}
        self.done = {}
        self.tasks = defaultdict(set)
        self.engine = list(map(json.loads, d["steps"].splitlines()))
        self.steps = {s["step"]:s for s in self.engine if s["event"]=="step"}
        self.start = min(self.steps)
        tokens = {x["trajectory"]:x for x in d["tokens"]}
        for p in plan:
            t = p["id"]
            r = self.calls[t]
            n = len(p["prompt_ids"])
            b, = p["budgets"]
            check(r["turn"] == 1 and r["group"] == p["group_id"] and r["sample"] == p["sample_id"]
                  and r["seed"] == (p["seed"]+(d["repeat"]-1)*10007) % 2**31
                  and r["input_tokens"] == n and b == r["budget"] == r["issued_budget"]
                  == r["output_tokens"] == len(tokens[t]["output_ids"]) and
                  r["finish_reason"] == "length" and r["full"] and not r["error"] and
                  not r["retries"] and not r["rejected"] and abs(1000*r["ready_s"]-p["arrival_ms"])<.001,
                  "fixed workload "+t)
            self.group[t] = p["group_id"]
            self.req[t] = Request(t,b,n,p["arrival_ms"])
        check(len(self.seed)==len(d["requests"])==len(tokens)==len(plan) and
              max(r["end_s"] for r in self.calls.values())==d["duration"], "identity")
        for j,e in enumerate(self.events):
            active, ready = ids(e,"active"), ids(e,"ready")
            check(set(active) <= self.issued.keys() and len(active)<LIMIT and not e["sleeping"],
                  "active calls")
            arrived = [t for t,u in self.req.items() if t not in self.issued and u.arrival<=1000*e["at"]]
            check(ready == sorted(arrived,key=lambda t:self.req[t].arrival), "visible order")
            if e["index"] is not None:
                t = ready[e["index"]]
                self.issued[t] = j
                check(e["ns"] <= self.submit_ns(t)+1000, "submission clock")
        for s in self.engine:
            i = s["step"]
            if s["event"] == "done":
                t = self.seed[s["seed"]]
                check(t not in self.done and s["output"]==s["budget"]==self.req[t].budget and
                      s["status"]=="FINISHED_LENGTH_CAPPED", "completion")
                self.done[t] = s
                continue
            check(s["active"]+s["free"] == s["usable"] == CAP, "engine capacity")
            for k,_,count in s["tasks"]:
                if count:
                    t = self.seed[k]
                    self.first.setdefault(t, i)
                    self.tasks[t].add(i)
        check(self.first.keys()==self.issued.keys()==self.done.keys()==self.req.keys(), "coverage")
        check(list(self.steps)==list(range(self.start,self.start+len(self.steps))), "steps")
        for t in self.req:
            check(self.submit_ns(t) <= self.steps[self.first[t]]["ns"]+1000 and
                  max(self.tasks[t]) == self.done[t]["step"], "start/end")

    def submit_ns(self,t):
        return round((self.zero + self.calls[t]["start_s"])*1e9)

    def summary(self,tag):
        ends, final = defaultdict(list), defaultdict(list)
        points = defaultdict(list)
        for t,r in self.calls.items():
            ends[self.group[t]].append(1000*r["end_s"])
            final[self.group[t]].append(self.done[t]["step"])
            elapsed = 1000*(r["end_s"]-r["ready_s"])
            check(abs(elapsed-r["ready_latency_ms"])<.001, "latency mismatch")
            points[r["budget"]].append(elapsed)
        times = sorted(max(v) for v in ends.values())
        half = (len(times)-1)//2
        midway = sorted(max(v) for v in final.values())[half]
        widths = []
        produced = Counter()
        for i,s in self.steps.items():
            width = 0
            for k,start,n in s["tasks"]:
                t = self.seed[k]
                if start+n >= self.req[t].size+produced[t]:
                    produced[t] += 1
                    width += 1
            if i > midway:
                widths.append(width)
        check(all(produced[t]==u.budget for t,u in self.req.items()), "output count")
        volume = sum(produced.values())
        check(volume==(1024 if tag["series"]=="arrival" else 2048), "volume")
        return dict(**tag, calls=len(self.calls), output=volume, ms=1000*self.d["duration"],
                    rate=volume/self.d["duration"], steps=len(self.steps), decisions=len(self.events),
                    start_order=[t for t in sorted(self.issued,key=self.issued.get)],
                    first_group=times[0], half_group=times[half], span=pct(max(v)-min(v) for v in ends.values()),
                    tail_low=sum(v<=2 for v in widths), peak=max(v["active"] for v in self.steps.values()),
                    prefill=sum(x["prefill"] for x in self.steps.values()),
                    preemptions=sum(s["preemptions"] for s in self.done.values()),
                    replay=sum(s["replay"] for s in self.done.values()),
                    p95=pct(x for v in points.values() for x in v),
                    **{f"p95_{b}":pct(v) for b,v in points.items()})


def calibrate(refs):
    """R7 Affinity references precede arrival measurements. Diagnostic clocks only."""
    intervals = defaultdict(list)
    lags = []
    for w in refs:
        steps = list(w.steps.values())
        for s,t in zip(steps,steps[1:]):
            intervals[bool(s["prefill"]),len(s["tasks"])].append((t["ns"]-s["ns"])/1e6)
        for t,j in w.issued.items():
            lags.append(w.first[t]-w.events[j]["sample"]["step"])
    check(len(refs)==9 and len(lags)==144, "reference set")
    return dict(dt={k:median(v) for k,v in intervals.items()}, count={k:len(v) for k,v in intervals.items()},
                lag=max(lags), lag_hist=dict(Counter(lags)))


def reconstruct(w):
    """Replay zero-ref versions in this window only, including partial-step releases."""
    refs = Counter()
    owned = defaultdict(list)
    generation = Counter()
    snapshots = {}
    for s in w.engine:
        if s["event"]=="step":
            check(not s["preempted"], "width policy preempted")
            for k, hits, new, _ in s["blocks"]:
                for slot in hits:
                    check(generation[slot], "unseen reuse")
                for slot in new:
                    check(not refs[slot], "live replacement")
                    generation[slot] += 1
                for slot in hits+new:
                    owned[k].append(slot)
                    refs[slot] += 1
            check(len(refs)==s["active"], "slot ledger")
        else:
            old = len(refs)
            for slot in owned.pop(s["seed"]):
                refs[slot] -= 1
                if not refs[slot]:
                    del refs[slot]
            check(old-len(refs)==s["released"], "slot release")
        idle = sorted((k,generation[k]) for k in generation.keys()-refs.keys())
        snapshots[s["ns"]] = (len(refs),idle)
    check(not refs and not owned, "drain")
    return snapshots


def p2(w, plan, tables):
    """Count actual task intersection and look for earlier one-stream states."""
    from bisect import bisect_right
    out = tables["p2_open"]
    slots = reconstruct(w)
    times = sorted(slots)
    requests = {p["id"]:set(tuple(p["prompt_ids"][:stop]) for stop in range(16,1024,16))
                for p in plan}

    def total(batch):
        shared = set().union(*(requests[t] for t in batch))
        return len(shared)+sum(w.req[t].price-len(requests[t]) for t in batch)

    def snapshot(j, target):
        e = w.events[j]
        live, ready = ids(e,"active"), ids(e,"ready")
        s = e["sample"]
        at = bisect_right(times,s["ns"])-1
        used, idle = slots[times[at]] if at>=0 else (0,[])
        check(s["used"]==used, "physical sample")
        prices = [total(live+[t]) for t in ready]
        check(prices == [x[0] for x in e["detail"]["candidates"]], "P2 exact price")
        chosen = ready[e["index"]] if e["index"] is not None else ""
        return dict(decision=j,target=target,snapshot=s["step"],phase=s["phase"],
                    sample_ns=s["ns"],decision_ns=e["ns"],live=live,ready=ready,selected=chosen,
                    used=used,free=CAP-used,idle_count=len(idle),idle_versions=idle,
                    progress=e["detail"]["progress7"],F=prices,fit=e["detail"]["fit7"])

    stamp = {t:w.events[j]["ns"] for t,j in w.issued.items()}
    for t,j in w.issued.items():
        e = w.events[j]
        live = ids(e,"active")
        if not live or any(w.group[v]==w.group[t] for v in live):
            continue
        r = snapshot(j,t)
        row = dict(window=w.d["window"], **r)
        k = e["index"]
        price = r["F"][k]
        end = max(w.done[v]["step"] for v in live)
        stop = max(w.done[v]["ns"] for v in live)
        shared = sorted(w.tasks[t].intersection(set().union(*(w.tasks[v] for v in live))))
        earlier = w.steps[w.first[t]]["ns"]
        check(price==143 and r["snapshot"]==end and len(live)==1 and k in r["fit"], "P2 opening")
        check(total(live+[t,next(v for v in r["ready"] if v!=t and w.group[t]==w.group[v])])==152,
              "P2 2+1")
        row.update(price=price,group_forecast=e["detail"]["group_steps7"],
                   predicted_peak=e["detail"]["width7"][k]["peak"],submit_ns=w.submit_ns(t),
                   release_step=end,release_ns=stop,first_step=w.first[t],first_ns=earlier,
                   gap=w.first[t]-end,decision_before_release_ms=(stop-e["ns"])/1e6,
                   submit_before_release_ms=(stop-w.submit_ns(t))/1e6,
                   first_after_release_ms=(earlier-stop)/1e6,
                   overlap=len(shared),overlap_peak=max((w.steps[i]["active"] for i in shared), default=None),
                   old_peak=w.steps[end]["active"],first_peak=w.steps[w.first[t]]["active"])
        out.append(row)
        for pos in (j-1,j,j+1):
            tables["p2_edges"].append(dict(window=w.d["window"],offset=pos-j,**snapshot(pos,t)))
    for i,s in w.steps.items():
        live = [t for t in w.req if stamp[t]<=s["ns"]<w.done[t]["ns"]]
        if len(live)!=1 or len(s["tasks"])!=1:
            continue
        u, = live
        other = [v for v in w.req if stamp[v]>s["ns"] and w.group[v]!=w.group[u]]
        if not other:
            continue
        siblings = [v for v in w.req if stamp[v]>s["ns"] and w.group[v]==w.group[u]]
        tables["p2_scan"].append(dict(window=w.d["window"],step=i,live=u,other=other,
                     sibling=siblings,price=total([u,other[0]]),release=w.done[u]["step"],
                     old_runs_next=i+1 in w.tasks[u],steps_left=w.done[u]["step"]-i))


def fit(held, candidate, spare=0):
    return len(held)<LIMIT and sum(t.price for t in held)+candidate.price+spare<=CAP


@dataclass
class Schedule:
    start: dict
    end: int


def forecast(live, ready, head):
    """Half-open relative steps. No arrivals, no unissued identities outside ready."""
    check(head in ready and fit(live,head), "ineligible head")
    pending = [head]+sorted((t for t in ready if t!=head), key=lambda t:-t.budget)
    starts, close = {}, dict(live)
    now = 0
    while pending:
        t = next((v for v in pending if fit(close,v)), None)
        if t is None:
            check(bool(close), "single task exceeds pool")
            now = min(close.values())
            close = {v:s for v,s in close.items() if s>now}
        else:
            pending.remove(t)
            starts[t] = now
            close[t] = now+t.budget
    return Schedule(starts,max(close.values()))


def deadline(base,t,wait):
    """Absolute slack is computed once per proposal, rounded down in steps."""
    s = base.start[t]
    return min(base.end-t.budget, s+floor((s+t.budget+wait)/10))


class Promises:
    """Client record of previous allowances on a fixed decision history.

    A comparison can tighten a pending promise and never reset the first
    baseline. A bypass is charged only on an actual issue.
    """
    def __init__(self):
        self.first, self.due, self.passed = {}, {}, set()

    def record(self,now,base,wait,delayed):
        for t in delayed:
            check(t not in self.passed, "second discretionary pass")
            self.first[t] = (now+base.start[t],now+base.end)
            self.passed.add(t)
            self.due[t] = now+deadline(base,t,wait[t])

    def tighten(self,now,base,wait):
        for t in self.due.keys() & base.start.keys():
            self.due[t] = min(self.due[t],now+deadline(base,t,wait[t]))

    def override(self,ready,hard,now,age_ms,skips):
        # Returning (True,None) means drain. Do not serve a new arrival
        # when a protected request cannot yet pass the physical gate.
        protected = [t for t in ready if t in self.passed or self.due.get(t,now+1)<=now
                     or (age_ms[t]>=1800 and skips[t])]
        if not protected:
            return False,None
        t = min(protected, key=lambda v:(self.due.get(v,now),v.arrival))
        return True, t if t in hard else None


def profile(live,base,short,due):
    """No trial queue simulation. Check compulsory reservations by deadline.

    For each deadline, count incumbents still running and the inserted job.
    A queued job with an earlier deadline is compulsory there if even its
    earliest possible finish lies later. Include both slots and blocks.
    Separate allocations of equal-budget jobs can have different input sizes.
    """
    initial = dict(live)
    initial[short] = short.budget
    stages = sorted(set(initial.values())|{0})
    release_set = lambda s:[v for v,k in initial.items() if k>s]
    earliest = {t:next(s for s in stages if fit(release_set(s),t)) for t in due}
    rows = []
    for s in sorted(set(due.values())):
        mandatory = [t for t,d in due.items() if d<=s<earliest[t]+t.budget]
        group = defaultdict(int)
        for t in mandatory:
            group[t.budget] += t.price
        held = release_set(s)
        need = sum(t.price for t in held)+sum(group.values())
        slots = len(held)+len(mandatory)
        rows.append(dict(by=s,held=len(held),bands=dict(group),blocks=need,slots=slots,
                         feasible=need<=CAP and slots<=LIMIT))
    # Conservative backfill keeps the *whole* original reservation calendar.
    protected = True
    for at in sorted({0,*base.start.values()}):
        if at >= short.budget:
            break
        simultaneous = release_set(at)+[t for t,s in base.start.items()
                                        if t!=short and s<=at<s+t.budget]
        if len(simultaneous)>LIMIT or sum(t.price for t in simultaneous)>CAP:
            protected = False
    return rows, earliest, protected


def projected_latencies(live,plan,wait_ms,completed,cal):
    """Diagnostic wall-time proxy. Count elapsed wait once, preserve finished calls."""
    starts = plan.start
    ends = {**live,**{t:s+t.budget for t,s in starts.items()}}
    boundaries = sorted({0,*starts.values(),*ends.values()})
    tick = {0:0.}
    extrapolated = False
    for at,nxt in zip(boundaries,boundaries[1:]):
        width = sum(starts.get(t,0)<=at<end for t,end in ends.items())
        extrapolated |= width>4
        w = min(4,width)
        dt = cal["dt"][at in starts.values(),w]
        tick[nxt] = tick[at]+dt+(nxt-at-1)*cal["dt"][False,w]
    values = {**completed,**{t:wait_ms[t]+tick[end] for t,end in ends.items()}}
    bands = {str(n):pct(x for t,x in values.items() if t.budget==n)
             for n in sorted({t.budget for t in values})}
    return values, dict(all=pct(values.values()),**bands), extrapolated


def experiment(live,ready,long,short,tick,wait_ms,finished,cal,book):
    """Only the two optimistic columns assume the sampled step is still usable."""
    a = forecast(live,ready,long)
    b = forecast(live,ready,short)
    result = dict(long_end=a.end,short_end=b.end,advance=a.start[short],
                  delay={t.name:b.start[t]-s for t,s in a.start.items() if b.start[t]>s},
                  long_starts={t.name:s for t,s in a.start.items()},
                  short_starts={t.name:s for t,s in b.start.items()})
    # Preserve the optimistic necessary screen separately. Real authorization
    # never consumes a slot in the already scheduled engine step.
    wait = {t:v/cal["dt"][False,4] for t,v in wait_ms.items()}
    raw_due = {t:deadline(a,t,wait[t]) for t in ready if t!=short}
    raw_levels, earliest, safe = profile(live,a,short,raw_due)
    result.update(raw_class=all(x["feasible"] for x in raw_levels),
                  raw_one=earliest[long]<=raw_due[long], raw_conservative=safe,
                  raw_due={t.name:s for t,s in raw_due.items()})
    robust = []
    for lag in range(1,cal["lag"]+1):
        held = {t:s-lag for t,s in live.items() if s>lag}
        x = forecast(held,ready,long)
        y = forecast(held,ready,short)
        robust.append((held,x,y))
    held,x,y = robust[0]
    due = {t:min(deadline(x,t,wait[t]),book.due.get(t,float("inf"))-tick)
           for t in ready if t!=short}
    levels, earliest, safe = profile(held,x,short,due)
    before, by_base, unsupported0 = projected_latencies(held,x,wait_ms,finished,cal)
    after, by_trial, unsupported1 = projected_latencies(held,y,wait_ms,finished,cal)
    moved = [t for t,s in x.start.items() if y.start[t]>s]
    gains = [base.start[short] for _,base,_ in robust]
    p95 = {name:by_trial[name]/v for name,v in by_base.items()}
    trial_ratios = {t.name:after[t]/before[t] for t in ready if t!=short}
    veto = []
    if y.end>x.end:
        veto.append("end")
    if any(y.start[t]>limit for t,limit in due.items()):
        veto.append("deadline")
    if any(v>1.10 for v in trial_ratios.values()):
        veto.append("individual_ms")
    if any(v>1.10 for k,v in p95.items() if k!="all"):
        veto.append("band")
    if p95["all"]>1.05:
        veto.append("p95")
    if before[short]<=after[short]:
        veto.append("short_ms")
    if any(t in book.passed for t in moved):
        veto.append("second_pass")
    if x.start[short]<=cal["lag"] or min(gains)<=0:
        veto.append("timing")
    if any(v.end>u.end for _,u,v in robust):
        veto.append("lag_end")
    result.update(next_long_end=x.end,next_short_end=y.end,gain_steps=gains,
                  end_by_lag=[[u.end,v.end] for _,u,v in robust],
                  next_long_starts={t.name:s for t,s in x.start.items()},
                  next_short_starts={t.name:s for t,s in y.start.items()},
                  latest={t.name:s for t,s in due.items()},
                  class_checks=levels,class_fit=all(r["feasible"] for r in levels),
                  one_fit=earliest[long]<=due[long], conservative=safe,
                  estimated_base_p95_ms=by_base,estimated_trial_p95_ms=by_trial,
                  p95_ratio=p95,individual_ratio=trial_ratios,ms_gain=before[short]-after[short],
                  width_extrapolated=unsupported0 or unsupported1,
                  violations=veto, held_end={t.name:s for t,s in live.items()})
    return result, x, moved, wait


def observe(e,active,calls,highest,last_ns):
    s = e.get("sample") or {}
    report = s.get("progress") or {}
    expected = [str(calls[t.name]["seed"]) for t in active]
    values = [report.get(seed) for seed in expected]
    used = s.get("used")
    problems = []
    if report.keys()-set(expected):
        problems.append("identity")
    if (type(s.get("ns")) is not int or not last_ns<=s["ns"]<=e["ns"] or
            type(s.get("age_ms")) not in (int,float) or not isfinite(s["age_ms"])
            or not 0<=s["age_ms"]<=150 or type(s.get("step")) is not int or
            s.get("phase") not in ("scheduled","released","idle")):
        problems.append("clock")
    if type(s.get("preemptions")) is not int or s["preemptions"]:
        problems.append("preemption")
    if type(used) is not int or not 0<=used<=CAP or (active and not used):
        problems.append("occupancy")
    for t,n in zip(active,values):
        if n is None:
            problems.append("missing")
        elif type(n) is not int or not 0<=n<t.budget:
            problems.append("bounds")
        elif n==0:
            problems.append("reported_zero")
        elif n<highest.get(t,0):
            problems.append("regression")
    if active and not problems:
        highest.update(zip(active,values))
        if used < sum((t.size+n+14)//16 for t,n in zip(active,values)):
            problems.append("low")
    valid = bool(active and not problems)
    model = (sum((t.size+n+15)//16 for t,n in zip(active,values)) if valid else
             sum(t.price for t in active))
    excess = max(0,used-model) if active and type(used) is int else 0
    # An idle engine needs no progress. A stale prior idle sample has no
    # bearing on the no-live-work optimistic calculation.
    return values, valid, excess, sorted(set(problems))


def tide_rank(stream,ready,live,hard,age,skips):
    """Only the ordering component on the common hard ledger (no shared paths)."""
    aged = [t for t in ready if skips[t] and (age[t]>1800 if stream else
                                             (skips[t]>=LIMIT or round(age[t],3)>=1800))]
    if aged:
        u = max(aged,key=lambda v:(age[v], 0 if stream else skips[v]))
        return u if u in hard else None
    t = max(hard,key=lambda v:v.budget,default=None)
    if not stream or not live or t is None:
        return t
    bound = max(u.budget for u in live)
    if t.budget<=bound:
        return min((v for v in hard if v.budget*2<=bound),key=lambda v:v.budget,default=t)
    return t


def name(t):
    return t.name if t else ""


def details(w, ready, live, long, short, pos):
    """Only called after an independent prediction. Observed times are never inputs."""
    snap = w.events[pos]["sample"]
    s = snap["step"]
    j = w.issued[long.name]
    k = w.issued[short.name]
    running = min((w.done[t.name]["step"] for t in live),default=None)
    prior = [ids(e,"ready")[e["index"]] for e in w.events[pos:j] if e["index"] is not None]
    return dict(release_gap=running-s if running is not None else None,
                long_issue=j,short_issue=k,long_at=w.first[long.name]-s,short_at=w.first[short.name]-s,
                ahead=prior,ahead_shorter=sum(w.req[t].budget<long.budget for t in prior),
                long_latency=1000*(w.calls[long.name]["end_s"]-w.calls[long.name]["ready_s"]),
                short_latency=1000*(w.calls[short.name]["end_s"]-w.calls[short.name]["ready_s"]))


def p3(w,plan,cal,tables):
    check(len(w.req)==len({tuple(p["prompt_ids"][:16]) for p in plan})==8, "shared block")
    arm = w.d["strategy"]
    cohort_stream = len(w.events[0]["ready"])<LIMIT
    highest, since, diverged = {}, {}, {}
    count, skips = Counter(), Counter()
    issued, passed, last_ns = set(), Promises(), 0
    # Separate stress test. Force a promising FIRST historical short issue,
    # then ask if the subsequent historical pass would still be allowed.
    forced = Promises()
    for j,e in enumerate(w.events):
        ready,live = [[w.req[k] for k in ids(e,key)] for key in ("ready","active")]
        actual = ready[e["index"]] if e["index"] is not None else None
        snap = e["sample"] or {}
        at = 1000*e["at"]
        tick = snap.get("step",w.start-1)+1
        progress,fresh,excess,reasons = observe(e,live,w.calls,highest,last_ns)
        last_ns = max(last_ns,snap.get("ns",0))
        hard = [t for t in ready if fit(live,t,excess)]
        full = [t for t in ready if fit(live,t)]
        price = [sum(v.price for v in live)+t.price for t in ready]
        index = lambda v: ready.index(v) if v else None
        longest = max(hard,key=lambda t:t.budget,default=None)
        short = next((t for t in hard if t.budget<longest.budget),None)
        age = {t:at-since.setdefault(t,at) for t in ready}
        waits = {t:at-t.arrival for t in ready+live}
        past = {t:1000*w.calls[t.name]["end_s"]-t.arrival for t in sorted(issued-set(live),
                key=lambda v:v.name)}
        check(all(w.calls[t.name]["end_s"]<=e["at"]+.000001 for t in past), "not complete")
        # No unseen budgets or future arrivals queried here.
        highest_budget = max(t.budget for t in list(issued)+ready)
        rank = {t:t.budget+int(age[t]//50)*16*highest_budget//t.budget for t in ready}
        picks = dict(span=max(full,key=lambda t:t.budget,default=None), longest=longest,
                     tide_hard=tide_rank(cohort_stream,ready,live,hard,age,skips),
                     neutral7=next(iter(hard),None),short7=min(hard,key=lambda t:t.budget,default=None),
                     age7=max(hard,key=rank.get,default=None),fill7=longest)
        if fresh and hard:
            release = min(t.budget-n for t,n in zip(live,progress))
            picks["fill7"] = min((t for t in hard if t.budget<longest.budget and
                              t.budget+1<=release and t.size+len(live)<=2048),
                              key=lambda t:t.budget, default=longest)
        if arm=="tide":
            # Retain native Tide's quotes only on its own observed path.
            # Arrivals use (full,peak). In a finite, non-sharing mixed cohort
            # the forecast is field 2 and full demand is field 3.
            f,p = (0,1) if cohort_stream else (3,2)
            vector = e["detail"]["candidates"]
            check(price==[c[f] for c in vector],"Tide full")
            metric = [t for t,c in zip(ready,vector) if c[p]<=CAP]
            picks["tide"] = tide_rank(cohort_stream,ready,live,metric,age,skips)
        check(actual==picks[arm], "actual choice "+w.d["window"]+" #"+str(j))
        if "hard7" in e["detail"]:
            check([index(t) for t in hard]==e["detail"]["hard7"] and fresh==e["detail"]["fresh"]
                  and price==[v[0] for v in e["detail"]["candidates"]], "hard replay")
        usable = bool(short and (not live or fresh) and not excess)
        locked, guard = passed.override(ready,hard,tick,waits,skips)
        protected, alternate = forced.override(ready,hard,tick,waits,skips)
        base = guard if locked else longest
        for label in ("protect_running","protect_one","conservative","bands","joint"):
            picks[label] = base
        count["states"] += 1
        count["competition"] += int(short is not None)
        count["credible_or_idle"] += int(usable)
        count["outside"] += int(actual is not None and actual not in hard)
        has_prefix = "longest" not in diverged
        evidence = {}
        status = "no_competition" if short is None else "untrusted"
        if usable:
            rem = {t:t.budget-n for t,n in zip(live,progress)}
            detail, trial, moved, wait = experiment(rem,ready,longest,short,tick,waits,past,cal,passed)
            passed.tighten(tick,trial,wait)
            forced.tighten(tick,trial,wait)
            opportunity = detail["advance"]>0 and detail["short_end"]<=detail["long_end"]
            count["short_earlier"] += int(detail["advance"]>0)
            count["opportunity"] += int(opportunity)
            count["prefix"] += int(opportunity and has_prefix)
            status = ("no_advance" if not detail["advance"] else "end_increased"
                      if not opportunity else "screen")
            credible = bool(snap and (not live or snap["phase"]=="scheduled")
                            and not snap["preemptions"] and (not live or not reasons))
            positive = (detail["gain_steps"][0]>cal["lag"] and min(detail["gain_steps"])>0)
            # Simple controls share only the baseline plan and common hard,
            # clock and age restrictions. None uses the alternative end time.
            if not locked and credible and positive:
                picks["protect_running"] = short
                if detail["one_fit"]:
                    picks["protect_one"] = short
                if detail["conservative"]:
                    picks["conservative"] = short
                if detail["class_fit"]:
                    picks["bands"] = short
                if not detail["violations"]:
                    picks["joint"] = short
            if opportunity and actual==short and not protected:
                # Charge a discretionary pass even if the next-step
                # projection could start both on the same iteration.
                forced.record(tick,trial,wait,list(dict.fromkeys([longest,*moved])))
            if picks["joint"]==actual==short:
                passed.record(tick,trial,wait,moved)
            evidence = dict(window=w.d["window"],job=w.d["job"],arm=arm,case=w.d["case"],
                            decision=j,snapshot=tick-1,same_prefix=has_prefix,ready=[t.name for t in ready],
                            budgets=[t.budget for t in ready],long=longest.name,short=short.name,
                            actual=name(actual),age_ms=[waits[t] for t in ready],
                            credible=credible,locked=locked,**detail)
            tables["p3_plans"].append(evidence)
            if opportunity:
                tables["p3_opportunities"].append(dict(**evidence,**details(w,ready,live,longest,short,j),
                                                       joint=name(picks["joint"]),bands=name(picks["bands"])))
        first_diff = []
        for k,v in picks.items():
            if v!=actual and k not in diverged:
                diverged[k] = j
                first_diff.append(k)
        if protected and any(t in forced.passed for t in ready):
            tables["p3_commitments"].append(dict(window=w.d["window"],decision=j,snapshot=tick-1,
                    due={t.name:forced.due[t] for t in ready if t in forced.due},
                    first={t.name:forced.first[t] for t in ready if t in forced.first},
                    forced=name(alternate),actual=name(actual),breach=actual!=alternate,
                    remaining={t.name:forced.due[t]-tick for t in ready if t in forced.due}))
        row = dict(window=w.d["window"],job=w.d["job"],arm=arm,case=w.d["case"],decision=j,
                   actual=name(actual),snapshot=tick-1,at_ms=at,decision_ns=e["ns"],
                   sample_ns=snap.get("ns"),phase=snap.get("phase"),age_ms=snap.get("age_ms"),
                   live=[t.name for t in live],ready=[t.name for t in ready],prices=price,
                   ready_ms=[u.arrival for u in ready],budgets=[u.budget for u in ready],
                   previously_skipped=[skips[t] for t in ready],hard=[t.name for t in hard],
                   known_progress=progress,used=snap.get("used"),fresh=fresh,extra=excess,
                   problems=reasons,unified_exclusion=actual is not None and actual not in hard,
                   competitor=name(short),same_prefix=has_prefix,status=status,first_diff=first_diff,
                   guarded=locked,**{k:name(v) for k,v in picks.items()})
        tables["p3_decisions"].append(row)
        if actual:
            skips.update(ready[:e["index"]])
            issued.add(actual)
    for t in w.req.values():
        r = w.calls[t.name]
        tables["p3_calls"].append(dict(window=w.d["window"],id=t.name,budget=t.budget,
             input=t.size,seed=r["seed"],arrival_ms=t.arrival,decision=w.issued[t.name],
             start_ms=1000*r["start_s"],first_step=w.first[t.name]-w.start,
             release=w.done[t.name]["step"]-w.start,queue_ms=r["client_queue_ms"],
             elapsed_ms=r["ready_latency_ms"],end_ms=1000*r["end_s"]))
    tables["p3_prefix"].append(dict(window=w.d["window"], job=w.d["job"],arm=arm,
                                    case=w.d["case"],first_diff=diverged,**count))
    return count


def examples():
    for case, jobs, waiting, expected in [
        ("observed_320_unknown7_short7_10",[(128,62),(192,127),(256,191),(64,63)],[192,64],(192,254)),
        ("constructed_person",[(256,208),(192,144),(192,144),(64,32)],[128,64],(208,208)),
        ("constructed_pair",[(256,220),(128,88),(64,10),(64,50)],[192,192,64],(220,242)),
    ]:
        active = {Request(f"a{i}",b):n for i,(b,n) in enumerate(jobs)}
        ready = [Request(f"q{i}",b) for i,b in enumerate(waiting)]
        first,short = ready[0],ready[-1]
        a,b = [forecast(active,ready,t) for t in (first,short)]
        check((a.end,b.end)==expected, "counterexample")
        latest = {t:deadline(a,t,0) for t in ready[:-1]}
        rows, earliest, safe = profile(active,a,short,latest)
        yield dict(example=case,active=jobs,waiting=waiting,long_end=a.end,short_end=b.end,
                   long_starts=[a.start[t] for t in ready],short_starts=[b.start[t] for t in ready],
                   personal_ratios=[(b.start[t]+t.budget)/(a.start[t]+t.budget) for t in ready],
                   individual_starts=[earliest[t] for t in ready[:-1]],latest=list(latest.values()),
                   bands=rows,all_fit=all(u["feasible"] for u in rows),conservative=safe)


def compare(xs,ys,metric,threshold=None):
    a,b = [[r[metric] for r in rows] for rows in (xs,ys)]
    n = len(a)
    check(n==len(b)==4 and [x["job"] for x in xs]==[x["job"] for x in ys], "pairing")
    out = dict(metric=metric,n=n,total=sum(a),control_total=sum(b),
               values=a,controls=b,delta=median(x-y for x,y in zip(a,b)))
    nonzero = [v for v in b if v]
    if len(nonzero)!=n:
        return dict(**out, status="no_new" if not any(a+b) else "undefined", ratio=None)
    ratios = [x/y for x,y in zip(a,b)]
    hi_good = metric=="rate"
    worse = min if hi_good else max
    point = median(ratios)
    resamples = [median(vals) for vals in product(ratios,repeat=n)]
    lower,upper = [pct(resamples,p) for p in (.025,.975)]
    loo = [median(ratios[:i]+ratios[i+1:]) for i in range(n)]
    clean = [v for v,x in zip(ratios,xs) if not x["flags"]]
    adj = [v*x["correction"]/y["correction"] for v,x,y in zip(ratios,xs,ys)] if hi_good else []
    subgroup = lambda k,u:median([v for v,x in zip(ratios,xs) if x[k]==u])
    out.update(status="defined",ratio=point,lo=lower,hi=upper,ratios=ratios,
               worst=worse(ratios),worst_job=xs[ratios.index(worse(ratios))]["job"],
               forward=subgroup("reverse",False),reverse=subgroup("reverse",True),
               day={d:subgroup("day",d) for d in sorted({x["day"] for x in xs})},
               clean_n=len(clean),clean=median(clean) if clean else None,
               loo_min=min(loo),loo_max=max(loo),corrected=median(adj) if adj else None)
    if threshold is not None:
        test = (lambda x:x>=threshold) if hi_good else (lambda x:x<=threshold)
        out.update(threshold=threshold,op=">=" if hi_good else "<=",point=test(point),
                   interval=test(lower if hi_good else upper))
    return out


def pairs(tables):
    indexed = defaultdict(list)
    for row in tables["windows"]:
        indexed[row["series"],row["case"],row["arm"]].append(row)
    gate = {"adaptive":{"rate":.95,"preemptions":.5,"replay":.5,"span":1},
            "cohort":{"rate":.98},"sorted7":{"ms":1}}
    for (stage,c,arm),xs in sorted(indexed.items()):
        if stage=="arrival":
            if arm=="span":
                continue
            limits = ({"p95_64":.85,"p95_128":1.10,"p95_192":1.10,"p95_256":1.10,"p95":1.05}
                      if c=="mixed_c8" else {"p95_64":1,"rate":.95}
                      if c in ("stream_front","stream_tail") else {})
            for key in ("rate","ms","steps","p95","p95_64","p95_128","p95_192","p95_256",
                        "preemptions","replay"):
                tables["p3_pairs"].append(dict(case=c,arm=arm,control="span",
                       **compare(xs,indexed[stage,c,"span"],key,limits.get(key))))
        elif arm!="width7":
            for key in ("rate","ms","steps","first_group","half_group","span","tail_low",
                        "prefill","preemptions","replay"):
                cut = gate.get(arm,{}).get(key) if stage=="group" and c=="grouped" else None
                tables["p2_pairs"].append(dict(series=stage,case=c,arm="width7",control=arm,
                           **compare(indexed[stage,c,"width7"],xs,key,cut)))


def build():
    tables, refs, total = defaultdict(list), [], Counter()
    cal = None
    for tag,d,plan in checked_sources():
        w = Window(d,plan)
        if tag["series"]=="cal":
            refs.append(w)
            continue
        if cal is None:
            cal = calibrate(refs)
        tables["windows"].append(w.summary(tag))
        if tag["arm"] in WIDTH:
            p2(w,plan,tables)
        if tag["series"]=="arrival":
            total.update(p3(w,plan,cal,tables))
    tables["examples"] = list(examples())
    pairs(tables)
    a,b = tables["p2_open"],tables["p2_scan"]
    mix = [x for x in tables["windows"] if x["series"]=="arrival"]
    opp, trace = tables["p3_opportunities"], tables["p3_decisions"]
    prefix = [x for x in opp if x["same_prefix"]]
    check(len(tables["windows"])==304 and len(mix)==192 and
          not any(x["preemptions"]+x["replay"] for x in mix), "coverage or safety")
    check(len(a)==11 and all(x["gap"]==1 and x["overlap"]==0 and
          x["submit_before_release_ms"]>0 for x in a), "P2 boundaries")
    check(len(b)==20 and sum(not x["sibling"] for x in b)==12 and
          not any(x["old_runs_next"] and not x["sibling"] for x in b),"P2 sweep")
    check([total[k] for k in ("states","competition","credible_or_idle","short_earlier",
           "opportunity","prefix","outside")]==[2112,675,248,48,22,12,51], "P3 coverage")
    check(all(x["case"]=="stream_front" and len(x["delay"])==1 for x in opp)
          and all(x["decision"]==8 for x in prefix), "delayed set")
    sample, = [x for x in tables["p3_plans"]
               if x["window"]=="320-unknown7-short7" and x["decision"]==10]
    check((sample["long_end"],sample["short_end"],sample["same_prefix"])==(192,254,False),
          "real earlier divergence")
    check(not any(x["joint"]!=x["bands"] or x["joint"]!=x["longest"] for x in trace),
          "new opportunity requires review")
    for arm in MIX[1:]:
        criteria = [x for x in tables["p3_pairs"] if x["arm"]==arm and "threshold" in x]
        check(len(criteria)==9,"P3 targets")
        tables["p3_targets"].append(dict(arm=arm,n=len(criteria),
              point=sum(x["point"] for x in criteria),interval=sum(x["interval"] for x in criteria),
              failed=[x["case"]+"/"+x["metric"] for x in criteria if not x["point"]]))
    for rule in ("span","tide_hard","neutral7","short7","age7","fill7","protect_running",
                 "protect_one","conservative","bands","joint"):
        mismatch = [x for x in trace if x[rule]!=x["longest"]]
        eligible = [x for x in mismatch if x["same_prefix"]]
        first = {}
        for x in eligible:
            first.setdefault(x["window"],x)
        for x in first.values():
            tables["p3_first"].append(dict(order=rule,window=x["window"],job=x["job"],
                    decision=x["decision"],actual=x["actual"],longest=x["longest"],
                    shadow=x[rule],joint=x["joint"],status=x["status"]))
        tables["p3_controls"].append(dict(order=rule,vs_longest=len(mismatch),
            same_prefix=len(eligible),first_windows=len(first),jobs=sorted({x["job"] for x in eligible}),
            vs_joint=sum(x["joint"]!=x[rule] for x in trace),
            earliest=[[x["window"],x["decision"]] for x in eligible[:3]]))
    check(sum(x["raw_class"] for x in opp)==sum(x["raw_one"] for x in opp)==20,
          "deadline profile")
    summary = dict(protocol="secondary8-v1",basis="R7 fixed trajectories only",gpu_windows_added=0,
        p2=dict(windows=112,width_windows=48,opened=len(a),shared_steps=sum(x["overlap"] for x in a),
                possible_steps=len(b),no_pending_sibling=12,old_can_continue=0,
                stop="No common step after any early submission or eligible next-step state."),
        p3=dict(windows=192,**total,prefix_jobs=sorted({x["job"] for x in prefix}),
                release_gap=Counter(x["release_gap"] for x in prefix),
                long_gap=Counter(x["long_at"] for x in prefix),
                next_gain=Counter(x["gain_steps"][0] for x in opp),
                raw_delay=Counter(next(iter(x["delay"].values())) for x in opp),
                problems=Counter(p for x in trace if x["live"] for p in x["problems"]),
                raw_profile_pass=sum(x["raw_class"] for x in opp),
                no_delay_pass=sum(x["raw_conservative"] for x in opp),
                distinct_joint_vs_bands=0,
                stop="No robust joint-only first action. No new throughput estimate."),
        timing=dict(reference_calls=sum(cal["lag_hist"].values()),lag_hist=cal["lag_hist"],
             lag_bound_in_sample=cal["lag"],
             interval_ms=[dict(prefill=p,width=n,median=v,n=cal["count"][p,n])
                          for (p,n),v in sorted(cal["dt"].items())]))
    return tables,summary


def main(out=OUT):
    tables,summary = build()
    out = Path(out)
    files = {name+".csv":file_bytes(rows) for name,rows in tables.items()}
    files["summary.json"] = (json.dumps(summary,ensure_ascii=False,sort_keys=True,indent=2)+"\n").encode()
    files["sha256.txt"] = "".join(f"{sha(b)}  {n}\n" for n,b in sorted(files.items())).encode()
    out.mkdir(parents=True,exist_ok=True)
    for n,b in files.items():
        path = out/n
        if path.exists():
            check(path.read_bytes()==b,"refusing to overwrite "+str(path))
        else:
            with path.open("xb") as fd:
                fd.write(b)
    print(encode(summary))
    return summary


if __name__=="__main__":
    main()
