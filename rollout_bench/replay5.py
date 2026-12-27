"""CPU-only, causal projection and retrospective scoring of round-four traces.

Run python -B -m rollout_bench.replay5 --check from the repository root.
The projection accepts just a fixed plan, observed progress and current load.
No generated IDs, future arrivals, completion times or rewards enter it.
"""
from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import io
import json
from bisect import bisect_left
from collections import Counter, defaultdict
from dataclasses import dataclass
from itertools import groupby
from pathlib import Path

from .round3_audit import require
from .round3_stats import read_records
from .round4_sensitivity import checked_calls
from .runner import percentile
from .study3 import ROOT, digest
from .study4 import windows4

DEST = ROOT / "experiments" / "round5" / "replay"
ARCHIVES = ("round4", "round4-followup", "round4-wave")


@dataclass(frozen=True)
class Job:
    name: str
    length: int
    budget: int
    edges: frozenset[int]

    def charge(self, generated):
        # The last sampled token does not have a KV position.
        return (self.length + max(1, generated) + 14) // 16


def workload(plan, apc):
    """Intern path edges, retaining the final logit position as private."""
    nodes, jobs = {}, {}
    for p in plan:
        ids = p["prompt_ids"]
        require(len(p["budgets"]) == 1 and ids and p["budgets"][0] > 0, "fixed single turn")
        edges = set()
        parent = 0
        if apc:
            for end in range(16, len(ids), 16):
                parent = nodes.setdefault((parent, tuple(ids[end-16:end])), len(nodes)+1)
                edges.add(parent)
        jobs[p["id"]] = Job(p["id"], len(ids), p["budgets"][0], frozenset(edges))
    require(len(jobs) == len(plan), "duplicate planned trajectory")
    return jobs


def demand(batch, progress=None, after=None):
    """Block cost for an already filtered set of simultaneous live calls."""
    total, shared = 0, set()
    for j in batch:
        out = j.budget if after is None else progress.get(j.name, 0) + after
        total += j.charge(out) - len(j.edges)
        shared.update(j.edges)
    return total + len(shared)


def project(batch, progress, used):
    """Ideal synchronized decode. Between releases the demand is monotonic.

    One scheduled position can still be in flight. A job with its final forward
    already scheduled therefore contributes at t=0, not from t=1 onward.
    """
    remaining = {j.name: j.budget - progress.get(j.name, 0) for j in batch}
    require(all(0 <= remaining[j.name] <= j.budget for j in batch), "invalid progress")
    ends = sorted(set(remaining.values()))
    first = ends[0] if ends else 0
    peak = before = guard = used
    start = demand([j for j in batch if remaining[j.name]], progress, 1)
    for t in ends:
        if t:
            live = [j for j in batch if remaining[j.name] >= t]
            peak = max(peak, demand(live, progress, t))
            # Sensitivity only: let later finishers advance up to one block
            # further at each projected boundary, without exceeding their cap.
            guard = max(guard, demand(live, progress, t) + sum(
                j.charge(min(j.budget, progress.get(j.name, 0) + t + 16)) -
                j.charge(progress.get(j.name, 0) + t) for j in live))
        if t == first:
            before = peak
    return dict(full=demand(batch), start=start, first=first, before=before, peak=peak, guard=guard)


@dataclass
class Frame:
    ns: int
    step: int
    slots: dict
    progress: dict
    done: frozenset
    released: str | None
    preempted: set
    replay: dict
    used: int

    def usage(self, cohort):
        if self.slots.keys() <= cohort:
            return self.used
        return len(set().union(*(s for k, s in self.slots.items() if k in cohort)))


def frames(steps, done, names, jobs):
    """Reconstruct physical slot references, including partial releases.

    The step timestamp precedes the forward pass. 'progress' denotes the
    scheduled frontier, retained even if a preemption rewinds the KV cursor.
    """
    state, high, progress, closed = {}, Counter(), {}, set()
    frames = [Frame(-1, 0, {}, {}, frozenset(), None, set(), {}, 0)]
    releases = defaultdict(list)
    for d in done:
        releases[d["step"]].append(d)
    refs = Counter()

    def drop(name, count):
        before = len(refs)
        for slot in state.pop(name):
            refs[slot] -= 1
            if not refs[slot]:
                del refs[slot]
        require(before - len(refs) == count, "release reference count")

    def record(ns, released=None):
        require(ns >= frames[-1].ns, "engine timestamp order")
        frames.append(Frame(ns, n, state.copy(), progress.copy(), frozenset(closed),
                            released, evictions if not released else set(),
                            replay if not released else {}, len(refs)))

    for n, s in enumerate(steps, 1):
        evictions, replay = set(), {}
        lost = iter(s["preempted"])
        for event in s["blocks"]:
            name = names[event[0]]
            if len(event) == 1:
                pre = next(lost, None)
                require(pre is not None and pre[0] == event[0], "preemption event")
                drop(name, pre[2])
                evictions.add(name)
            else:
                _, hits, fresh, _ = event
                new = hits + fresh
                require(not any(x in refs for x in fresh) and
                        len(set(new)) == len(new) and
                        not state.get(name, frozenset()).intersection(new) and
                        all(0 <= x < s["usable"] for x in new), "physical overlap")
                state[name] = state.get(name, frozenset()).union(new)
                refs.update(new)
        require(next(lost, None) is None and len(refs) == s["active"], "physical count")
        for seed, pos, k in s["tasks"]:
            name, stop = names[seed], pos + k
            require(len(state[name]) == (stop+15)//16, "position count")
            overlap = max(0, min(high[name], stop) - pos)
            if overlap:
                replay[name] = overlap
            high[name] = max(high[name], stop)
            progress[name] = max(0, high[name] - jobs[name].length + 1)
        require(sum(replay.values()) == s["replay"], "replayed positions")
        record(s["ns"])
        for d in releases[s["step"]]:
            name = names[d["seed"]]
            drop(name, d["released"])
            closed.add(name)
            record(d["ns"], name)
    require(not refs and closed == jobs.keys(), "incomplete release")
    return frames


def score(timeline, pos, cohort, peak, union):
    """Only the scoring side sees future frames. Count physical slots once.

    Future arrivals are excluded from the cohort but can affect the measured
    course through competition. Deduplicate consequences by (step, trajectory).
    """
    current = timeline[pos]
    actual = before = current.usage(cohort)
    release = None
    above = streak = longest = 0
    first_under = None
    for f in timeline[pos+1:]:
        if f.released:
            if release is None and f.released in cohort:
                release = f.step - current.step
            if cohort <= f.done:
                break
            continue
        count = f.usage(cohort)
        actual = max(actual, count)
        if release is None:
            before = actual
        if count > peak:
            if first_under is None:
                first_under = f.step
            streak += 1
            above += 1
            longest = max(streak, longest)
        else:
            streak = 0
        if first_under is not None and f.step > first_under:
            for name in cohort & f.preempted:
                union["preempt"].add((f.step, name))
            for name in cohort & f.replay.keys():
                union["replay"][f.step, name] = f.replay[name]
    return dict(observed=actual, observed_before=before, release_steps=release,
                error=actual-peak, under_steps=above, max_streak=longest,
                first_under_step=first_under)


def replay(plan, raw, pool, apc, limit, label):
    calls = checked_calls(raw, plan, True)
    jobs = workload(plan, apc)
    names = {row["seed"]: name for (name, _), row in calls.items()}
    steps, done = read_records(raw["steps"].encode())
    require(steps[0]["usable"] == pool and len(names) == len(done) and
            all(d["prompt"] == jobs[names[d["seed"]]].length and
                d["output"] == d["budget"] == jobs[names[d["seed"]]].budget for d in done),
            "request to engine join")
    timeline = frames(steps, done, names, jobs)
    timestamps = [f.ns for f in timeline]
    issued, ready, rows = {}, list(jobs), []
    union = dict(preempt=set(), replay={})
    for index, d in enumerate(raw["trace"]["decisions"], 1):
        cutoff = d["ns"] - d["cost_ns"]
        require(not issued or cutoff >= max(issued.values()), "decision time order")
        pos = bisect_left(timestamps, cutoff) - 1
        require(pos >= 0 and len(ready) == d["waiting"], "decision cutoff or queue")
        f = timeline[pos]
        active = set(d["active"]) - f.done
        require(f.slots.keys() <= active and active == issued.keys() - f.done,
                "in-flight ledger disagreement")
        live = [jobs[n] for n in sorted(active)]
        head = jobs[ready[0]]
        one = project(live + [head], f.progress, f.used)
        chosen = d["chosen"]
        if chosen is not None:
            require(ready.pop(d["index"]) == chosen, "selection order")
            issued[chosen] = d["ns"]
        batch = live + ([jobs[chosen]] if chosen is not None else [])
        if not batch:  # An observed engine release can precede client wake-up.
            continue
        forecast = project(batch, f.progress, f.used)
        observed = score(timeline, pos, {j.name for j in batch}, forecast["peak"], union)
        rows.append(dict(**label, decision=index, cutoff_ns=cutoff, step=f.step, used=f.used,
                         queued=d["waiting"], active=len(active), chosen=chosen,
                         visible=" ".join(j.name+"="+str(f.progress.get(j.name, 0)) for j in live),
                         head=head.name,
                         head_extra=one["full"]-demand(live), head_peak=one["peak"],
                         head_strict=one["full"] <= pool, head_overlap=one["peak"] <= pool,
                         **forecast, **observed))
    require(not ready, "missing requests")
    hand = []
    if label["scenario"] == "grouped":
        hand = handoffs(plan, jobs, timeline, issued, pool, limit, label, names, done)
    summary = dict(**label, steps=len(steps), actual_peak=max(s["active"] for s in steps),
                   preemptions=sum(s["preemptions"] for s in steps),
                   replay=sum(s["replay"] for s in steps), decisions=len(rows),
                   under=sum(r["error"] > 0 for r in rows),
                   peak_error=max(r["error"] for r in rows),
                   max_streak=max(r["max_streak"] for r in rows),
                   later_preemptions=len(union["preempt"]), later_replay=sum(union["replay"].values()))
    return rows, summary, hand

def handoffs(plan, jobs, timeline, issued, pool, limit, label, names, done):
    """Replay observed completion opportunities of adjacent prefix groups.

    This isolates the preceding groups. Do not interpret the resulting times
    as the completion times a counterfactual policy would have achieved.
    """
    groups = [[p["id"] for p in group] for _, group in groupby(plan, key=lambda p: p["group_id"])]
    previous, rows = set(), []
    for k, (prior, candidate) in enumerate(zip(groups, groups[1:]), 1):
        previous.update(prior)
        require(len(candidate) >= 2 and len({tuple(p["prompt_ids"]) for p in plan
                                             if p["id"] in candidate}) == 1, "not grouped")
        observed = next(f.step for f in timeline if f.slots.keys() & set(candidate))
        last_ns = max(issued[n] for n in previous)
        initial = bisect_left([f.ns for f in timeline], last_ns) - 1
        require(initial >= 0, "invalid timestamp")
        tail = [d for d in done if names[d["seed"]] in previous]
        first = {}
        opportunities = [timeline[initial]] + [
            f for f in timeline[initial+1:] if f.released in previous]
        for f in opportunities:
            unfinished = sorted(previous - f.done)
            live = [jobs[n] for n in unfinished]
            physical = f.usage(previous)
            inputs = {n: f.progress.get(n, 0) for n in unfinished}
            # The next group is a NEW proposal. Suppress its observed progress.
            forecast = {}
            for width in (1, 2, len(candidate)):
                hypothetical = live + [jobs[n] for n in candidate[:width]]
                forecast[width] = project(hypothetical, inputs, physical)
            last = forecast[len(candidate)]
            for policy, width, charge in (("one", 1, forecast[1]["peak"]),
                                          ("pair", 2, forecast[2]["peak"]),
                                          ("whole", len(candidate), last["peak"]),
                                          ("strict", len(candidate), last["full"])):
                if charge <= pool and len(live) + width <= limit:
                    first.setdefault(policy, f.step)
            rows.append(dict(**label, boundary=k, step=f.step, finished_in_group=len(f.done & set(prior)),
                             older_outstanding=len(live), previous_used=physical, all_used=f.used,
                             earlier_dispatch=any(issued[n] <= max(f.ns, last_ns) for n in candidate),
                             older_progress=" ".join(n+"="+str(inputs.get(n, 0)) for n in unfinished),
                             available_slots=limit-len(live), active_full=demand(live),
                             single_extra=forecast[1]["full"]-demand(live),
                             single_peak=forecast[1]["peak"], pair_peak=forecast[2]["peak"],
                             pair_guard=forecast[2]["guard"],
                             whole_extra=last["full"]-demand(live), whole_start=last["start"],
                             whole_before_release=last["before"], whole_peak=last["peak"],
                             whole_full=last["full"], next_actual_step=observed,
                             previous_total_preemptions=sum(d["preemptions"] for d in tail),
                             previous_total_replay=sum(d["replay"] for d in tail)))
        for row in rows[-len(opportunities):]:
            row.update({"first_"+policy: first.get(policy) for policy in ("one","pair","whole","strict")})
    return rows


def aggregate(decisions, windows):
    parts, observations = defaultdict(list), defaultdict(list)
    keys = ("job", "scenario", "strategy", "pool")
    for rows, bins in ((windows, parts), (decisions, observations)):
        for row in rows:
            bins[tuple(row[k] for k in keys)].append(row)
    for key, group in sorted(parts.items()):
        data = observations[key]
        errors = [r["error"] for r in data]
        first = [r["observed_before"]-r["before"] for r in data]
        yield dict(zip(keys, key), windows=len(group), decisions=len(data),
                   under=sum(e > 0 for e in errors), max_under=max(0, max(errors)),
                   error_min=min(errors), error_median=percentile(errors, 0.5),
                   error_p95=round(percentile(errors, 0.95), 4), error_max=max(errors),
                   first_under=sum(e > 0 for e in first), first_error_max=max(first),
                   guard_under=sum(r["observed"] > r["guard"] for r in data),
                   guard_tighter_than_full=sum(r["guard"] < r["full"] for r in data),
                   longest=max(r["max_streak"] for r in data),
                   later_preemptions=sum(w["later_preemptions"] for w in group),
                   later_replay=sum(w["later_replay"] for w in group),
                   head_overlap_only=sum(r["head_overlap"] and not r["head_strict"] for r in data),
                   median_steps=percentile([w["steps"] for w in group], 0.5),
                   median_peak=percentile([w["actual_peak"] for w in group], 0.5),
                   preemptions=sum(w["preemptions"] for w in group),
                   replay=sum(w["replay"] for w in group))


def publish(root=ROOT / "experiments"):
    decisions, windows, hand = [], [], []
    for archive in ARCHIVES:
        folder = root / archive
        expected = {path: sha for sha, path in (
            line.split("  ", 1) for line in (folder/"checksums.sha256").read_text().splitlines())}

        def checked(path):
            data = (folder/path).read_bytes()
            require(hashlib.sha256(data).hexdigest() == expected[path], "archive changed " + path)
            return json.loads(gzip.decompress(data) if path.endswith(".gz") else data)

        for manifest in sorted(folder.glob("*/manifest.json")):
            job = manifest.parent.name
            meta = checked(job+"/manifest.json")
            if meta["design"] not in ("main", "refinement", "release"):
                continue
            plans = checked(job+"/plans.json.gz")
            for case, repeat, strategy, window in windows4(meta):
                if not case["fixed"] or case["kind"] in ("tool", "feedback"):
                    continue
                plan = plans[case["name"]]
                raw = checked(job+"/raw/"+window+".json.gz")
                require(raw["window"] == window and raw["repeat"] == repeat and
                        raw["strategy"] == strategy and raw["plan_hash"] == digest(plan),
                        "mismatched window")
                label = dict(job=job, scenario=case["name"], strategy=strategy, pool=meta["pool"],
                             window=window, repeat=repeat)
                rows, summary, events = replay(plan, raw, meta["pool"], meta["apc"] == "on",
                                               case["concurrency"], label)
                decisions.extend(rows)
                windows.append(summary)
                hand.extend(events)
    return dict(decisions=decisions, windows=windows, handoffs=hand,
                summary=list(aggregate(decisions, windows)))


def serialize(rows):
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue().encode("utf-8-sig")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=DEST)
    parser.add_argument("--check", action="store_true", help="compare tables without writing")
    args = parser.parse_args()
    tables = publish()
    if not args.check:
        args.out.mkdir(parents=True, exist_ok=True)
    for label, rows in tables.items():
        data = serialize(rows)
        target = args.out/(label+".csv")
        if args.check or target.exists():
            require(target.read_bytes() == data, f"changed {target}, use a fresh --out")
        else:
            with target.open("xb") as file:
                file.write(data)
        print(label, len(rows), hashlib.sha256(data).hexdigest())


if __name__ == "__main__":
    main()
