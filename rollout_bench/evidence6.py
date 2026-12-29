"""Offline joins of window-local engine, client and answer traces for round six.

All step indices in these tables are relative to the captured window, starting
at zero.  Request positions use [start, stop).  Concurrency is observable,
counterfactual blame is not.  No part of this module runs on the inference path.
"""
from __future__ import annotations

import re
from bisect import bisect_left
from collections import Counter, defaultdict
from decimal import Decimal

from .archive5 import loose_number
from .feedback import judge
from .outcomes6 import Outcomes, intervals
from .replay6 import Paths
from .round3_audit import require
from .round3_stats import read_records
from .round4_probe import analyze_blocks
from .runner import percentile
from .study3 import digest


def _group(rows, fields):
    out = defaultdict(list)
    for row in rows:
        out[tuple(row[k] for k in fields)].append(row)
    return out


def _priority(raw, pool):
    """One row per return-policy decision where at least one first turn waits.

    The first fitting candidate is a single call, not a promise that two
    siblings fit together. Delays until actual issue overlap across decisions.
    """
    calls = {(r["trajectory"], r["turn"]): r for r in raw["requests"]}
    events = raw["trace"]["decisions"]
    for index, event in enumerate(events):
        d = event["detail"]
        if d.get("route6") != "return" or "candidates" not in d:
            continue
        first = [j for j, (_, turn) in enumerate(event["ready"]) if turn == 1]
        if not first:
            continue
        price = d["candidates"]
        require(len(price) == len(event["ready"]), "missing return candidate")
        fit = [j for j in first if price[j][1] <= pool]
        j = (fit or first)[0]
        task = tuple(event["ready"][j])
        issued = calls[task]["start_s"]
        i = event["index"]
        chosen = event["ready"][i] if i is not None else None
        contest = bool(fit and chosen and chosen[1] > 1)
        idle = i is None and not event["active"]
        # A defer with no active request spans until the next client decision.
        # This is not a CUDA idle measurement.
        until = events[index+1]["at"] if index+1 < len(events) else None
        if idle:
            require(until is not None and until >= event["at"], "unfinished idle interval")
        yield dict(decision=index, at_s=event["at"], first_waiting=len(first),
                   ready_returns=len(event["ready"])-len(first), active=len(event["active"]),
                   sleeping=len(event["sleeping"]), used=(event["sample"] or {}).get("used"),
                   first_fitting=len(fit), first_id=task[0], full=price[j][0],
                   estimate=price[j][1], headroom=pool-price[j][1],
                   history_blocks=d.get("history_blocks"), private_allowance=d.get("private_allowance"),
                   chosen_id=chosen[0] if chosen else None, chosen_turn=chosen[1] if chosen else None,
                   chosen_estimate=price[i][1] if chosen else None, reason=d.get("reason"),
                   return_over_first=int(contest), until_issue_ms=(issued-event["at"])*1000,
                   idle_defer_ms=(until-event["at"])*1000 if idle else 0)


def _decisions(raw, plan, case, apc):
    """Independently price even FIFO decisions that never quoted a peak."""
    paths = Paths()
    prompts = {p["id"]: p["prompt_ids"] for p in plan}
    tokens = {(t["trajectory"], t["turn"]): t for t in raw["tokens"]}
    calls = {(c["trajectory"], c["turn"]): c for c in raw["requests"]}
    edges, private = {}, {}
    for tag in sorted(calls):
        tr, turn = tag
        if turn > 1:
            old = tokens[tr, turn-1]
            answer, obs = old["output_ids"], old["observation"]
            if case["kind"] in ("tool", "feedback") and obs and answer[-1] == obs[0]:
                obs = obs[1:]
            prompts[tr] = prompts[tr] + answer + obs
        require(len(prompts[tr]) == calls[tag]["input_tokens"], "incorrect realized prompt")
        edges[tag] = paths.path(prompts[tr]) if apc else ()
        private[tag] = (len(prompts[tr]) + calls[tag]["budget"] + 14)//16 - len(edges[tag])

    bypass, deferred, drain = Counter(), Counter(), Counter()
    selected = {}
    for index, event in enumerate(raw["trace"]["decisions"]):
        ready = list(map(tuple, event["ready"]))
        d, i = event["detail"], event["index"]
        if d.get("drain") or d.get("reason") == "drain":
            drain.update(ready)
        if i is None:
            deferred.update(ready)
            continue
        bypass.update(ready[:i])
        tag = ready[i]
        live = list(map(tuple, event["active"]))
        union = set().union(*(edges[t] for t in live))
        reserved = len(union) + sum(private[t] for t in live)
        marginal = private[tag] + len(set(edges[tag])-union)
        sample = event["sample"] or {}
        seed = calls[tag]["seed"]
        # Permission to spend a suffix need not change a single admission.
        # Reconstruct the prefix union to distinguish the three cases.
        allowance = d.get("private_allowance", 0) if tag[1] == 1 else 0
        dormant = discount = 0
        if allowance:
            hidden = set()
            for k in ready + list(map(tuple, event["sleeping"])):
                if k[1] > 1:
                    hidden.update(edges[k][:(calls[k]["history_tokens"]-1)//16])
            dormant = len(hidden - union - set(edges[tag]))
            discount = min(allowance, dormant)
            require(d["estimate"] == d["full"]+dormant-discount, "suffix allowance mismatch")
        selected[seed] = dict(decision=index, at_s=event["at"], reason=d.get("reason"),
            private_allowance=allowance, dormant_at_allowance=dormant, discount=discount,
            crosses_pool=int(bool(discount) and d["estimate"] <= raw["server"]["kv_blocks_per_engine"]-1
                             < d["estimate"]+discount),
            active_seeds=[calls[t]["seed"] for t in live], used=sample.get("used"),
            age_ms=sample.get("age_ms"), fresh=d.get("fresh"), drain_seen=drain[tag],
            deferrals_seen=deferred[tag], bypassed=bypass[tag], reserved=reserved,
            marginal=marginal, full_blocks=reserved+marginal, reported_full=d.get("full"),
            estimate=d.get("estimate"), release_steps=d.get("release_steps"),
            history_blocks=d.get("history_blocks"), gate_ms=event.get("gate_ns", 0)/1e6)
    require(len(selected) == len(calls), "missing admission")
    return selected


def _engine(steps, done, calls, excess):
    """Count output positions once and charge every replay to its latest pause.

    Walk ordered slot events to observe peaks *before* a preemption as well as
    occupancy after scheduling.  A cancelled allocation cannot be inferred
    from a preemption; the victim and co-resident requests are reported apart.
    """
    base = steps[0]["step"]
    finished = _group(done, ("step",))
    high, first, generated = Counter(), {}, Counter()
    emitting = defaultdict(Counter)
    pauses, latest, peaks = [], {}, []
    held, refs = defaultdict(list), Counter()

    def release(seed, count):
        before = len(refs)
        for slot in held.pop(seed):
            refs[slot] -= 1
            if not refs[slot]:
                del refs[slot]
        require(before-len(refs) == count, "wrong physical release count")

    for i, step in enumerate(steps):
        peak = len(refs)
        victims = iter(step["preempted"])
        for event in step["blocks"]:
            if len(event) == 1:
                seed, cursor, blocks = next(victims)
                require(seed == event[0] and seed in held, "wrong victim")
                c = calls[seed]
                pause = dict(event=len(pauses), step=i, seed=seed, trajectory=c["trajectory"],
                    turn=c["turn"], cursor=cursor, high=high[seed], released=blocks,
                    before_blocks=len(refs), excess_victim=int(seed in excess),
                    excess_live=sorted(excess.intersection(held)), resume_step=None,
                    resume_position=None, replay=0, replay_prefill=0, intervals=[])
                pauses.append(pause)
                latest[seed] = pause
                release(seed, blocks)
            else:
                seed, hits, fresh, _ = event
                blocks = hits + fresh
                held[seed].extend(blocks)
                refs.update(blocks)
                peak = max(peak, len(refs))
        require(len(refs) == step["active"] and peak <= step["usable"], "wrong physical peak")
        peaks.append(peak)
        replay = 0
        for seed, start, count in step["tasks"]:
            first.setdefault(seed, i)
            stop = start + count
            c = calls[seed]
            prompt = c["input_tokens"]
            if seed in latest and latest[seed]["resume_step"] is None:
                latest[seed].update(resume_step=i, resume_position=start)
            old_stop = min(high[seed], stop)
            if old_stop > start:
                pause = latest[seed]
                pause["replay"] += old_stop - start
                pause["replay_prefill"] += max(0, min(prompt, old_stop)-start)
                pause["intervals"].append([i, start, old_stop])
                replay += old_stop-start
            # The last prompt position emits sample 1.  Each subsequent
            # newly forwarded position emits the next sample.
            new = max(0, stop - max(prompt-1, start, high[seed]))
            if new:
                generated[seed] += new
                emitting[c["turn"], c["budget"]][i] += new
            high[seed] = max(high[seed], stop)
        require(replay == step["replay"], "inconsistent replay intervals")
        for d in finished.get((base+i,), ()):
            release(d["seed"], d["released"])
            require(generated[d["seed"]] == d["output"], "inconsistent output positions")
    require(not held and not refs and first.keys() == calls.keys(), "incomplete release")
    require(all(p["resume_step"] is not None for p in pauses), "missing resume")
    return peaks, first, emitting, pauses


def _revisits(raw, steps, done, requests, plan):
    _, evidence = analyze_blocks(raw, steps, done)
    parts = _group(evidence, ("seed",))
    by_tag = {(r["trajectory"], r["turn"]): r for r in requests}
    waits = {p["id"]: p["wait_ms"] for p in plan}
    for r in requests:
        if r["turn"] == 1:
            continue
        tr = r["trajectory"]
        a = by_tag[tr, r["turn"]-1]
        rows = parts[r["seed"],]
        lost = Counter()
        for h in rows:
            lost[h["outcome"]] += h["tokens"]
        overwritten = [h for h in rows if h["outcome"] == "replaced_miss"]
        refill = sum(n for k, n in lost.items() if k.endswith("_miss"))
        require(refill == r["history_refill_tokens"] and
                rows[0]["revisit_step"]-steps[0]["step"] == r["first_step"],
                "inconsistent history attribution")
        yield dict(trajectory=tr, turn=r["turn"], seed=r["seed"], first_seed=a["seed"],
            first_s=a["start_s"], first_end_s=a["end_s"], release_step=a["release_step"],
            released_s=a["released_s"], released_blocks=a["released_blocks"], wait_ms=waits[tr],
            ready_s=r["ready_s"], second_s=r["start_s"], revisit_step=r["first_step"],
            revisit_s=r["engine_s"], gap_steps=r["first_step"]-a["release_step"], end_s=r["end_s"],
            first_queue_ms=a["client_queue_ms"], second_queue_ms=r["client_queue_ms"],
            first_ms=a["ready_latency_ms"], second_ms=r["ready_latency_ms"],
            history=r["history_tokens"], full_blocks=(r["history_tokens"]-1)//16,
            tail_tokens=(r["history_tokens"]-1)%16+1, added_prompt=r["input_tokens"]-r["history_tokens"],
            hit=r["history_tokens"]-refill, hit_other=lost["hit_other"], refill=refill,
            tail=lost["tail_miss"], resident=lost["resident_miss"], apc_off=lost["apc_off_miss"],
            overwritten=lost["replaced_miss"],
            by_first=sum(h["tokens"] for h in overwritten if h["overwrite_turn"] == 1),
            by_return=sum(h["tokens"] for h in overwritten if h["overwrite_turn"] > 1),
            by_decode=sum(h["tokens"] for h in overwritten if h["overwrite_purpose"] == "decode"),
            overwrite_seeds=sorted({h["overwrite_seed"] for h in overwritten}),
            first_overwrite_step=min((h["overwrite_step"]-steps[0]["step"] for h in overwritten),
                                     default=None))


def _stages(calls, emitting, steps):
    for (turn, budget), items in sorted(_group(calls, ("turn", "budget")).items()):
        actual = emitting[turn, budget]
        tokens = sum(r["output_tokens"] for r in items)
        require(tokens == sum(actual.values()) > 0, "output count by budget")
        row = dict(turn=turn, budget=budget, n=len(items), tokens=tokens,
            at_cap=sum(r["full"] for r in items),
            length=sum(r["finish_reason"] == "length" for r in items),
            stop_at_cap=sum(r["full"] and r["finish_reason"] == "stop" for r in items),
            history_refill=sum(r["history_refill_tokens"] for r in items),
            window_steps=steps, emitting_steps=len(actual), output_per_step=tokens/steps,
            output_per_emitting_step=tokens/len(actual), peak_step_output=max(actual.values()),
            max_bypassed=max(r["bypassed"] for r in items),
            requests_seeing_drain=sum(r["drain_seen"] > 0 for r in items),
            requests_deferred=sum(r["deferrals_seen"] > 0 for r in items),
            preemptions=sum(r["preemptions"] for r in items),
            replay=sum(r["replay"] for r in items))
        for k in ("client_queue_ms", "latency_ms", "ready_latency_ms", "ttft_ms", "wait_steps"):
            row[k+"_p95"] = percentile([r[k] for r in items if r[k] is not None], .95)
        yield row


# Always record the old last-number metric.  A number somewhere inside a
# derivation or a truncated answer does not establish the model's conclusion.
_CONCLUSION = re.compile(
    r"(?:^|####\s*|\b(?:final\s+)?answer(?:\s+is|:)\s*)\$?"
    r"([-+]?(?:\d+|\d{1,3}(?:,\d{3})+)(?:\.\d+)?)\.?\s*$", re.I)


def _answer(text, reference, reason):
    strict = judge(text, reference)
    number = loose_number(text)
    loose = bool(number) and Decimal(number) == Decimal(reference.replace(",", ""))
    line = text.strip().splitlines()[-1] if text.strip() else ""
    match = _CONCLUSION.search(line)
    clear = strict != "format" or (reason != "length" and match is not None and number
                                   and match[1].replace(",", "") == number)
    return dict(strict=strict, last_number=number, loose_correct=int(loose),
                copied17=int(judge(text, "17") == "correct"), clear=int(bool(clear)))


def _feedback(raw, plan, case):
    outputs = {(t["trajectory"], t["turn"]): t["text"] for t in raw["tokens"]}
    calls = {(r["trajectory"], r["turn"]): r for r in raw["requests"]}
    for p in plan:
        tr, ref = p["id"], p["reference"]
        template = (case["questions6"][p["source_line"]-1]["template"]
                    if "questions6" in case else None)
        row = dict(trajectory=tr, group=p["group_id"], sample=p["sample_id"],
                   source=p["source"], line=p["source_line"], template=template, reference=ref)
        for prefix, turn in (("first", 1), ("last", 2)):
            call, text = calls[tr, turn], outputs[tr, turn]
            result = _answer(text, ref, call["finish_reason"])
            require(result["strict"] == call["verdict"] and
                    (turn != 1 or text == call["first_text"]), "feedback text or score")
            result.update(seed=call["seed"], reason=call["finish_reason"],
                          tokens=call["output_tokens"], reward=call["reward"])
            row.update({prefix+"_"+k: v for k, v in result.items()})
        row["gain"] = row["last_reward"] - row["first_reward"]
        row["change"] = ("loss" if row["gain"] < 0 else "unchanged" if row["gain"] == 0
                         else "ambiguous" if not row["first_clear"]
                         else "format" if row["first_loose_correct"] else "number")
        yield row, [outputs[tr, 1], outputs[tr, 2]]


def _feedback_tables(answers):
    """Keep paired identities. The same output under three arms gets one vote.

    Different instructions on the same source are distinct conditions and
    should not be pooled as independent questions. Report discordant arms
    explicitly rather than choosing the highest-scoring answer.
    """
    fields = ("phase", "job", "model", "scenario", "repeat", "source", "line")
    ids, groups = [], []
    for tag, rows in sorted(_group(answers, fields).items()):
        base = dict(zip(fields, tag), template=rows[0]["template"], reference=rows[0]["reference"])
        by_arm = _group(rows, ("strategy",))
        by_id = _group(rows, ("sample", "first_seed", "last_seed"))
        require(all(len(items) == len(by_arm) == len({a["strategy"] for a in items})
                    for items in by_id.values()), "unmatched feedback identity")
        stable = []
        for (sample, first, last), g in sorted(by_id.items()):
            item = dict(base, sample=sample, first_seed=first, last_seed=last, arms=len(g))
            for k in ("first_reward", "last_reward", "gain", "change"):
                values = {r[k] for r in g}
                item[k] = next(iter(values)) if len(values) == 1 else None
            item["disagreement"] = int(item["first_reward"] is None or item["last_reward"] is None)
            item["by_arm"] = {r["strategy"]: [r["first_reward"], r["last_reward"], r["change"]]
                              for r in sorted(g, key=lambda x: x["strategy"])}
            ids.append(item)
            stable.append(item)
        for (arm,), items in sorted(by_arm.items()) + [(("consensus",), stable)]:
            group = dict(base, strategy=arm, identities=len(items))
            for side in ("first", "last"):
                scores = [r[side+"_reward"] for r in items if r[side+"_reward"] is not None]
                group[side+"_agreed"] = len(scores)
                group[side+"_correct"] = sum(scores)
                group[side+"_informative"] = (int(len(set(scores)) > 1)
                                             if len(scores) == len(items) else None)
            for name in ("number", "format", "ambiguous", "loss", "unchanged"):
                group[name] = sum(r["change"] == name for r in items)
            group["unresolved_changes"] = sum(r["change"] is None for r in items)
            groups.append(group)
    return {"feedback_ids.csv": ids, "feedback_groups.csv": groups}


class Evidence:
    """Accumulate only derived rows, dropping the large step records per call."""

    def __init__(self):
        self.data = defaultdict(list)
        self.reserve = {}
        self.outcomes = Outcomes()

    @staticmethod
    def _pair(r):
        return tuple(r[k] for k in ("phase", "job", "model", "scenario", "repeat",
                                     "pool", "apc", "trajectory", "turn", "seed", "budget"))

    def add(self, row, raw, case, plan, meta):
        label = {k: row[k] for k in ("phase", "job", "launch", "window", "model", "pool",
                                     "apc", "scenario", "strategy", "repeat", "fixed", "flag")}
        require(raw["case"] == label["scenario"] and label["pool"] == meta["pool"] and
                label["apc"] == meta["apc"], "evidence label mismatch")
        self.outcomes.add(row, raw, plan)
        steps, done = read_records(raw["steps"].encode())
        if row["phase"] == "formal" and row["fixed"]:
            self.data["step_intervals.csv"].extend(dict(label, **s) for s in intervals(steps))
        row["step6"] = digest([sorted(s["tasks"]) for s in steps])
        origin, zero = steps[0]["step"], raw["trace"]["zero"]
        times = [s["ns"] for s in steps]
        by_seed = {c["seed"]: c for c in raw["requests"]}
        released = {d["seed"]: d for d in done}
        rules = _decisions(raw, plan, case, meta["apc"] == "on")
        excess = {s for s, d in rules.items() if d["full_blocks"] > meta["pool"]}
        peaks, first, emitting, pauses = _engine(steps, done, by_seed, excess)
        require(sum(p["replay"] for p in pauses) == row["rescheduled_tokens"] and
                len(pauses) == row["scheduler_preemptions"], "preemption attribution")
        for p in pauses:
            self.data["preemptions.csv"].append(dict(label, **p))

        calls = []
        for seed, c in by_seed.items():
            d, end = rules[seed], released[seed]
            decision = raw["trace"]["decisions"][d["decision"]]
            ready = bisect_left(times, (zero+c["ready_s"])*1e9)
            issued = bisect_left(times, (zero+c["start_s"])*1e9)
            release = end["step"]-origin
            require(0 <= ready <= issued <= first[seed] <= release, "request/step clock order")
            r = dict(label, **{k: v for k, v in c.items() if k not in ("first_text", "first_hash")})
            r.update(decision=d["decision"], reason=d["reason"], bypassed=d["bypassed"],
                     private_allowance=d["private_allowance"], discount=d["discount"],
                     crosses_pool=d["crosses_pool"],
                     drain_seen=d["drain_seen"], deferrals_seen=d["deferrals_seen"],
                     history_blocks=d["history_blocks"], first_step=first[seed],
                     engine_s=times[first[seed]]/1e9-zero, queue_steps=issued-ready,
                     wait_steps=first[seed]-ready, release_step=release,
                     released_s=end["ns"]/1e9-zero, released_blocks=end["released"],
                     preemptions=end["preemptions"], replay=end["replay"],
                     replay_prefill=end["replay_prefill"])
            calls.append(r)
            if r["strategy"] == "reserve6":
                self.reserve[self._pair(r)] = r
            if seed in excess or (d["reported_full"] or 0) > meta["pool"]:
                # Timing overlap starts when a decision completes.  The peak
                # spans through this request's final release, including later
                # arrivals.  The earlier-release lead is an opportunity only.
                start = bisect_left(times, decision["ns"])
                earlier = [released[s]["step"]-origin for s in d["active_seeds"]
                           if released[s]["ns"] >= decision["ns"] and released[s]["released"]]
                next_free = min(earlier, default=None)
                self.data["overshoot.csv"].append(dict(label, **d, seed=seed, trajectory=r["trajectory"],
                    turn=r["turn"], budget=r["budget"], actual_excess=int(seed in excess),
                    first_step=first[seed], release_step=release, wait_steps=r["wait_steps"],
                    queue_steps=r["queue_steps"], client_queue_ms=r["client_queue_ms"],
                    peak_blocks=max(peaks[start:release+1]),
                    scheduled_peak=max(peaks[first[seed]:release+1]), next_free_step=next_free,
                    lead_steps=None if next_free is None else max(0, next_free-first[seed]),
                    preemptions=end["preemptions"], replay=end["replay"],
                    victim_events=[p["event"] for p in pauses if p["seed"] == seed],
                    live_events=[p["event"] for p in pauses if seed in p["excess_live"]]))
        self.data["requests.csv"].extend(calls)
        self.data["stages.csv"].extend(dict(label, **v) for v in _stages(calls, emitting, len(steps)))
        if any(r["turn"] > 1 for r in calls):
            self.data["revisits.csv"].extend(dict(label, **v, makespan_s=raw["duration"])
                                             for v in _revisits(raw, steps, done, calls, plan))
            for v in _priority(raw, meta["pool"]):
                self.data["priority.csv"].append(dict(label, **v))
        if case["kind"] == "feedback":
            for i, (item, texts) in enumerate(_feedback(raw, plan, case)):
                self.data["feedback.csv"].append(dict(label, **item))
                # Keep all changed scores and one pre-selected sample per
                # window. JSON array cells delimit the exact model text.
                if i == 0 or item["gain"]:
                    self.data["feedback_samples.csv"].append(dict(label, **item, texts=texts))

    def tables(self):
        for item in self.data.get("overshoot.csv", ()):
            control = self.reserve.get(self._pair(item))
            for metric in ("wait_steps", "queue_steps", "client_queue_ms"):
                item["reserve_minus_"+metric] = (control[metric]-item[metric] if control else None)
        tables = dict(self.data)
        tables.update(self.outcomes.tables())
        if "feedback.csv" in tables:
            tables.update(_feedback_tables(tables["feedback.csv"]))
        return tables
