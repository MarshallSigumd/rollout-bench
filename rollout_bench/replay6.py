"""Round 6 development only: value a pair at actual round 5 decision times.

Only the measured order has a latency, a real slot trace or a refill count.
Alternative scopes are one-decision cost tests on that same state. They do
not advance the state or change the ordering of measured events.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
import gzip
import hashlib
import json
from pathlib import Path
from statistics import median

from .audit5 import analyze5
from .replay5 import serialize
from .round3_audit import require
from .round3_stats import read_records
from .round4_probe import analyze_blocks
from .study3 import ROOT, digest

SOURCE = ROOT / "experiments" / "round5"
DEST = ROOT / "experiments" / "round6" / "replay"
BLOCK = 16


@dataclass(frozen=True)
class Call:
    """A visible call. Growth is zero on the second turn."""
    name: str
    path: tuple[int, ...]
    private: int
    growth: int


@dataclass(frozen=True)
class Pending:
    """Only the previous completed turn. No next budget or tool return time."""
    name: str
    path: tuple[int, ...]
    roots: int
    tail: int
    growth: int
    ended: float
    ready: bool


def growth(tokens):
    # Match round 5's heuristic, including the lower bound on a short answer.
    tail = (tokens + BLOCK - 1) // BLOCK
    return max(2, min(3 * tail, tail + 2 * BLOCK // 3))


class Paths:
    """Exact prefix paths. A matching block requires a matching parent."""

    def __init__(self):
        self.nodes = {}

    def path(self, ids):
        parent, route = 0, []
        for end in range(BLOCK, len(ids), BLOCK):
            edge = parent, tuple(ids[end-BLOCK:end])
            parent = self.nodes.setdefault(edge, len(self.nodes)+1)
            route.append(parent)
        return tuple(route)

    def call(self, name, ids, budget, first=True):
        path = self.path(ids)
        blocks = (len(ids) + budget - 1 + BLOCK - 1) // BLOCK
        return Call(name, path, blocks - len(path), growth(budget) if first else 0)

    def pending(self, name, prompt, answer, ended, ready):
        # The last sampled token has not been forwarded. Even an aligned
        # history ends with a private tail rather than a reusable block.
        ids = prompt + answer
        path = self.path(ids)
        return Pending(name, path, len(prompt)//BLOCK, len(ids)-BLOCK*len(path),
                       growth(len(answer)), ended, ready)


def charge(calls):
    paths = set().union(*(c.path for c in calls))
    return len(paths) + sum(c.private for c in calls), paths


def quote(active, proposed, pending, pool, limit, protect, reliable, excess):
    """Value the next one or two calls assuming no intervening release.

    'full' extends Cohort's first-candidate test to each member in sequence.
    The last member dominates whenever a pair is considered, since a full
    reservation and the protected union cannot shrink when adding a call.
    """
    require(len(proposed) in (1, 2), "candidate width")
    batch = active + proposed
    occupied, paths = charge(batch)
    held = set().union(*(p.path for p in pending)) - paths
    roots = set().union(*(p.path[:p.roots] for p in pending)) - paths
    # Earliest visible completion among ready returns first, then oldest
    # sleeping history. Ignore the heap's private future return ordering.
    next_one = min(pending, key=lambda p: (not p.ready, p.ended, p.name), default=None)
    nearest = set(next_one.path) - paths if next_one else set()
    running_growth = sum(c.growth for c in batch)
    due = running_growth + sum(p.growth for p in pending)
    # The first call on a completely drained client must always be able to
    # proceed. Its sibling now has one live predecessor in this cost test.
    guard = protect and (len(batch) > 1 or any(not p.ready for p in pending))
    live = occupied + excess
    strict = occupied + len(held) + due if guard else occupied
    full = max(live, strict)
    # Narrow only the dormant scope. Keep the growth provision for every
    # unfinished first turn, as in Cohort.
    one = occupied + len(nearest) + running_growth + (next_one.growth if next_one else 0)
    # Give an entire pair a chance. Keep all reusable prompt roots, allow
    # unreferenced answer suffixes to yield, provision one next growth.
    soon = next_one.growth if next_one else max((c.growth for c in batch), default=0)
    floor = occupied + len(roots) + soon
    near = max(live, one) if guard and reliable else full
    pair = max(live, floor) if guard and reliable and len(proposed) == 2 else full
    slots = len(batch) <= limit
    possible = slots and pair <= pool and pair < full
    exposed = max(0, occupied + len(held) + soon - pool) if possible else 0
    require(exposed <= len(held) - len(roots), "pair would consume a protected root")
    return dict(blocks=occupied, idle_extra=len(held), idle_roots=len(roots),
                tail_tokens=sum(p.tail for p in pending), nearest=next_one.name if next_one else "",
                next_extra=len(nearest), next_growth=soon, all_growth=due,
                full=full, near=near, pair=pair, enough_slots=slots,
                full_fit=slots and full<=pool, near_fit=slots and near<=pool,
                pair_fit=slots and pair<=pool, pair_tail_blocks_exposed=exposed)


def opportunities(raw, plan, limit, pool):
    """Rebuild visible state only. Actual later costs are joined separately."""
    paths = Paths()
    tasks = {p["id"]:p for p in plan}
    first, output = ({v["trajectory"]:v for v in raw[key] if v["turn"]==1}
                     for key in ("requests", "tokens"))
    live_calls = {}
    protect = None

    def history(name, at):
        end = first[name]["end_s"]
        require(end <= at+1e-7, "premature history")
        return tasks[name]["prompt_ids"], output[name]["output_ids"], end

    def visible(tag, at):
        name, turn = tag
        require(tasks[name]["arrival_ms"]/1000 <= at+1e-8, "unseen first turn")
        if tuple(tag) not in live_calls:
            prompt = tasks[name]["prompt_ids"]
            if turn == 2:
                _, answer, _ = history(name, at)
                obs = output[name]["observation"]
                if tasks[name]["source"] != "inventory" and obs and answer[-1] == obs[0]:
                    obs = obs[1:]
                prompt = prompt + answer + obs
            live_calls[tuple(tag)] = paths.call(name, prompt, tasks[name]["budgets"][turn-1],
                                                first=turn==1)
        return live_calls[tuple(tag)]

    for index, d in enumerate(raw["trace"]["decisions"]):
        at, detail = d["at"], d["detail"]
        active = [visible(t, at) for t in d["active"]]
        initial = [visible(t, at) for t in d["ready"] if t[1]==1]
        if protect is None:
            require(not active and len(initial)==len(d["ready"]), "unexpected initial state")
            protect = charge(initial)[0] > pool or len(initial)>limit
        if not initial:
            continue
        pending = []
        # Sorting by identity deliberately discards the sleeping heap's tie
        # order and any dependence on unrevealed future return times.
        for ready, tags in [(True,d["ready"]), (False,sorted(d["sleeping"]))]:
            for name, turn in tags:
                if turn == 2:
                    pending.append(paths.pending(name,*history(name,at),ready))
        reliable = detail["fresh"] and not detail["preemptions"] and not detail["drain"]
        head = initial[0]
        sibling = next((c for c in initial[1:] if c.path and c.path == head.path), None)
        ix = d["ready"].index([head.name,1])
        full_live,live_paths = charge(active)
        require(full_live == detail["reserved"], "live reservation mismatch")
        for width in (1,2) if sibling else (1,):
            proposed = [head] if width==1 else [head,sibling]
            q = quote(active,proposed,pending,pool,limit,protect,reliable,detail["excess"])
            if width==1:
                # Independent comparison against the archived single-request
                # decision, including the exact dormant history marginal.
                old = detail["candidates"][ix]
                require(old[3] == q["blocks"] and old[0] == q["blocks"]-full_live,
                        "candidate demand mismatch")
                if protect:
                    require(detail["history_blocks"]-old[6]==q["idle_extra"],
                            "sleeping overlap mismatch")
                admitted = old[3]+detail["excess"]<=pool and not old[7]
                require(q["full_fit"] == admitted, "Cohort history test mismatch")
            # A deliberate change to the dispatch is considered only while
            # Cohort actually waited and no second turn was ready to go.
            stopped = d["index"] is None and not any(t.ready for t in pending)
            yield dict(index=index,at_s=round(at,6),active=len(active),first_waiting=len(initial),
                       dormant=len(pending),ready_returns=sum(t.ready for t in pending),
                       used=detail["used"],excess=detail["excess"],reliable=reliable,
                       original_reason=detail["reason"],protection=protect,stopped=stopped,
                       oldest=head.name,second=sibling.name if width==2 else "",width=width,
                       live_reservation=full_live, marginal=q["blocks"]-full_live,
                       **q,near_open=stopped and q["near_fit"] and not q["full_fit"],
                       pair_open=stopped and q["pair_fit"] and not q["full_fit"])


def revisits(raw, plan):
    """Post-hoc physical losses, time and attribution. Never fed into quote()."""
    steps, done = read_records(raw["steps"].encode())
    _, evidence = analyze_blocks(raw, steps, done)
    by_id = {(v["trajectory"],v["turn"]):v for v in raw["requests"]}
    released = {r["seed"]:r for r in done}
    histories = defaultdict(list)
    for h in evidence:
        histories[h["trajectory"]].append(h)
    index = Paths()
    paths = set()
    answer = {o["trajectory"]:o["output_ids"] for o in raw["tokens"] if o["turn"]==1}
    rows = []
    for p in plan:
        name=p["id"]
        first,second = by_id[name,1],by_id[name,2]
        paths.update(index.path(p["prompt_ids"]+answer[name]))
        rows_for_request=histories[name]
        replaced = [h for h in rows_for_request if h["outcome"]=="replaced_miss"]
        lost=Counter()
        for h in rows_for_request:
            lost[h["outcome"]]+=h["tokens"]
        refill=lost["replaced_miss"]+lost["tail_miss"]+lost["resident_miss"]
        require(refill==second["history_refill_tokens"], "unattributed refill")
        event=released[first["seed"]]
        release_s=event["ns"]/1e9 - raw["trace"]["zero"]
        rows.append(dict(trajectory=name,first_s=round(first["start_s"],6),
                    first_end_s=round(first["end_s"],6),released_s=round(release_s,6),
                    release_step=event["step"],released_blocks=event["released"],
                    ready_s=round(second["ready_s"],6),second_s=round(second["start_s"],6),
                    revisit_step=rows_for_request[0]["revisit_step"],
                    end_s=round(second["end_s"],6),history=second["history_tokens"],
                    hit=second["history_tokens"]-refill,refill=refill,tail=lost["tail_miss"],
                    resident=lost["resident_miss"],overwritten=lost["replaced_miss"],
                    by_first=sum(h["tokens"] for h in replaced if h["overwrite_turn"]==1),
                    by_return=sum(h["tokens"] for h in replaced if h["overwrite_turn"]==2)))
    return rows,len(paths)


def replay(raw,plan,meta,case):
    measured=analyze5(meta,case,plan,raw)
    label=dict(job=raw["job"],scenario=raw["case"],strategy=raw["strategy"],
               repeat=raw["repeat"],window=raw["window"])
    decisions=[]
    if raw["strategy"]=="cohort":
        for q in opportunities(raw,plan,case["concurrency"],meta["pool"]):
            decisions.append(dict(label,**q))
    visits,all_histories=revisits(raw,plan)
    selected=[d for d in decisions if d["width"]==2 and d["stopped"]]
    summary=dict(label,pool=meta["pool"],calls=measured["requests"],
                 first_p95=round(measured["first_p95"],3),second_p95=round(measured["second_p95"],3),
                 first_queue_p95=round(measured["first_queue_p95"],3),
                 makespan_s=round(measured["makespan_s"],6),history_union=all_histories,
                 stops=len(selected),fallback=sum(not d["reliable"] for d in selected),
                 near_open=sum(d["near_open"] for d in selected),
                 pair_open=sum(d["pair_open"] for d in selected),
                 pair_exposed=sum(d["pair_tail_blocks_exposed"]>0 and d["pair_open"] for d in selected),
                 **{k:sum(v[k] for v in visits) for k in ("history","refill","hit","tail","resident",
                                                           "overwritten","by_first","by_return")})
    return decisions,[dict(label,**v) for v in visits],summary


def summarize(windows):
    groups=defaultdict(list)
    fields=("job","scenario","strategy")
    for row in windows:
        groups[tuple(row[k] for k in fields)].append(row)
    for tag,group in sorted(groups.items()):
        yield dict(zip(fields,tag),windows=len(group),
                   near_windows=sum(r["near_open"]>0 for r in group),
                   pair_windows=sum(r["pair_open"]>0 for r in group),
                   union_over_pool=sum(r["history_union"]>r["pool"] for r in group),
                   **{k:median(r[k] for r in group) for k in
                      ("first_p95","first_queue_p95","second_p95","makespan_s","history_union")},
                   **{k:sum(r[k] for r in group) for k in
                      ("calls","stops","fallback","near_open","pair_open","pair_exposed",
                       "history","refill","hit","tail","resident","overwritten","by_first","by_return")})


def publish(source=SOURCE):
    signatures={path:sha for sha,path in (
        line.split("  ",1) for line in (source/"checksums.sha256").read_text().splitlines())}

    def read(name):
        data=(source/name).read_bytes()
        require(hashlib.sha256(data).hexdigest()==signatures[name],"changed "+name)
        return json.loads(gzip.decompress(data) if name.endswith(".gz") else data)

    protocol=read("formal/frozen/protocol.json")
    decisions,visits,windows=[],[],[]
    for job,sequence in protocol["schedule"].items():
        selected=[x for x in sequence if protocol["cases"][x[1]]["kind"]=="tool" or
                  protocol["cases"][x[1]].get("turns")==2]
        if not selected:
            continue
        path="formal/"+job+"/"
        meta=read(path+"manifest.json")
        require(meta["protocol"]==digest(protocol) and meta["apc"]=="on","job protocol")
        plans=read("formal/frozen/"+meta["model"]+".json.gz")
        for rep,name,arm,window in selected:
            raw=read(path+"raw/"+window+".json.gz")
            require((raw["job"],raw["case"],raw["strategy"],raw["repeat"],raw["window"])
                    ==(job,name,arm,rep,window),"incorrect identity")
            require(raw["plan_hash"]==protocol["plans"][meta["model"]][name],"input changed")
            checks,records,row=replay(raw,plans[name],meta,protocol["cases"][name])
            decisions.extend(checks)
            visits.extend(records)
            windows.append(row)
    return dict(opportunities=decisions,revisits=visits,windows=windows,summary=list(summarize(windows)))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true")
    parser.add_argument("--out",type=Path,default=DEST)
    args=parser.parse_args()
    results=publish()
    if not args.check:
        args.out.mkdir(parents=True,exist_ok=True)
    for label,rows in results.items():
        path=args.out/(label+".csv")
        data=serialize(rows)
        if args.check or path.exists():
            require(path.read_bytes()==data,"changed table "+str(path))
        else:
            with path.open("xb") as f:
                f.write(data)
        print(label,len(rows),hashlib.sha256(data).hexdigest())


if __name__=="__main__":
    main()
