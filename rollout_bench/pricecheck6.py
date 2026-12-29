"""Offline, single-decision sensitivity on immutable round-six client states.

Compare the locked Roots prices with charging 31 blocks per uncovered question
or requiring a progress entry for every active call. Never feed any alternative
choice into a later state, and never infer a service time from a choice.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from pathlib import Path

from . import audit6, roots6, supplement6
from .archive5 import table
from .archive6 import checksum
from .audit5 import analyze5
from .dispatch5 import advance, decide
from .plans5 import spec5
from .round3_audit import require
from .study3 import ROOT, digest, load, states_for
from .study5 import sha
from .study6 import factory

PUBLIC = ROOT/"experiments"/"round6-prices"
CAP = 148
CASES = ("multi_eos", "long_tool")


def freshness(sample, active, calls, latched):
    """Compute validity independently of Tide, including the empty-idle exception."""
    if sample is None:
        return False, [], "no_snapshot"
    missing = []
    invalid = False
    progress = sample["progress"]
    for tag in active:
        seed = str(calls[tag]["seed"])
        if seed not in progress:
            missing.append(tag)
        else:
            n = progress[seed]
            invalid |= type(n) is not int or not 0 <= n <= calls[tag]["budget"]
    age = 0 if not active and sample["used"] == 0 else sample["age_ms"]
    if latched or sample["preemptions"]:
        return False, missing, "preempted"
    if not 0 <= sample["used"] <= CAP:
        return False, missing, "occupancy"
    if not 0 <= age <= 150:
        return False, missing, "age"
    if invalid:
        return False, missing, "progress"
    return True, missing, "partial" if missing else "complete"


def select(ready, active, since, bypass, at, full, hits, quotes):
    """The feasible set precedes aging and the no-active-call drain."""
    fit = [i for i, p in enumerate(quotes) if p <= CAP]
    aged = [i for i, tag in enumerate(ready) if bypass[tag] and at-since[tag] >= 1.8]
    if aged:
        k = min(aged, key=lambda i: since[ready[i]])
        choice = k if k in fit else None
    else:
        choice = min(fit, key=lambda i: (ready[i][1] > 1, -hits[i], since[ready[i]], i),
                     default=None)
    drain = choice is None and not active
    if drain:
        choice = min((i for i, v in enumerate(full) if v <= CAP), key=lambda i: since[ready[i]])
    return fit, choice, int(drain)


def key_text(tag):
    return f"{tag[0]}:{tag[1]}"


def partial_roots(waiting, serving, calls):
    """Post-hoc boundary diagnostic for the 512-token, two-turn captures.

    A live first request has 31 shareable input blocks. A pending return can
    still want the 32nd. Another returning member covers that block as well.
    Count group IDs only, independent of both quoted prices.
    """
    pending = {calls[t]["group"] for t in waiting}
    first = {calls[t]["group"] for t in serving if t[1] == 1}
    returns = {calls[t]["group"] for t in serving if t[1] == 2}
    return sorted((first & pending) - returns)


def rows(raw, plan, case, observed):
    """Use actual first answers only to rebuild already completed histories."""
    calls = {(r["trajectory"], r["turn"]):r for r in raw["requests"]}
    answers = {(r["trajectory"], r["turn"]):r for r in raw["tokens"]}
    states, paths, roots, private = {}, {}, {}, {}
    for turn in (1, 2):
        for state in states_for(plan, raw["repeat"]):
            tid = state.trajectory.id
            tag = tid, turn
            if turn == 2:
                first = answers[tid, 1]
                advance(state, first["output_ids"], first["observation"], True)
            states[tag] = state
            prompt = state.prompt
            require(len(prompt) == calls[tag]["input_tokens"] and
                    len(state.trajectory.prompt_ids) == 512, "unexpected prompt geometry")
            # Use literal token prefixes, not the runtime's interned node IDs.
            paths[tag] = {tuple(prompt[:n]) for n in range(16, len(prompt), 16)}
            roots[tag] = {p for p in paths[tag] if len(p) <= min(512, state.history-1)}
            private[tag] = (len(prompt)+calls[tag]["budget"]+14)//16-len(paths[tag])
    since, issued, skipped = {}, set(), Counter()
    preempted = False
    for index, event in enumerate(raw["trace"]["decisions"]):
        live, ready, sleep = (list(map(tuple, event[k])) for k in ("active", "ready", "sleeping"))
        now, sample = event["at"], event["sample"]
        closed = issued.difference(live)
        completed = {t for t, n in closed if n == 1}
        for t in ready:
            since.setdefault(t, now)
        if completed:
            valid, missing, reason = freshness(sample, live, calls, preempted)
            waiting = [t for t in ready+sleep if t[1] > 1]
            present = set().union(*(paths[t] for t in live))
            protected = set().union(*(roots[t] for t in waiting))-present
            groups = {calls[t]["group"] for t in waiting} - {calls[t]["group"] for t in live}
            used = len(present)+sum(private[t] for t in live)
            full = [used+private[t]+len(paths[t]-present) for t in ready]
            hits = [len(paths[t] & present) for t in ready]
            exact = [len(protected-paths[t]) for t in ready]
            flat = [31*len(groups-{calls[t]["group"]}) for t in ready]
            def prices(soft, fresh):
                return [f+d-(min(16,d) if fresh and t[1] == 2 else 0)
                        for t,f,d in zip(ready, full, soft, strict=True)]
            offers = dict(exact=prices(exact, valid), flat=prices(flat, valid),
                          strict=prices(exact, valid and not missing), zero=prices(exact, False))
            actions = {k:select(ready, live, since, skipped, now, full, hits, q)
                       for k,q in offers.items()}
            fit, chosen, drain = actions["exact"]
            # An isolated invocation of the locked code verifies the independent
            # prices, eligibility and real priority rule at the recorded state.
            locked = roots6.factory("root6", CAP, "on", spec5(case))
            locked.route = "return"
            locked.completed = completed
            locked.returned = {t for t, n in closed if n > 1}
            locked.preempted = preempted
            locked.since, locked.bypass = since.copy(), skipped.copy()
            def items(tags):
                return [states[t] for t in tags]
            decision = decide(locked, items(ready), items(live), now, items(sleep), sample)
            detail = locked.last
            require(decision == chosen and valid == detail["fresh"] and
                    list(zip(full, offers["exact"])) == detail["candidates"] and
                    exact == detail["dormant_roots"] and drain == detail["drain"],
                    "locked choice or price mismatch")
            require(full == [p[0] for p in event["detail"]["candidates"]], "changed hard charge")
            if observed:
                require(decision == event["index"] and digest(detail) == digest(event["detail"]),
                        "observed root decision changed")
            def label(i):
                return key_text(ready[i]) if i is not None else "wait"
            row = dict(launch=raw["job"], window=raw["window"], scenario=raw["case"],
                       strategy=raw["strategy"], repeat=raw["repeat"], decision=index,
                       observed=int(observed), at_s=now, active=len(live),
                       missing=len(missing), missing_ids=[key_text(t) for t in missing],
                       freshness=reason, fresh=int(valid), used=(sample or {}).get("used"),
                       ready=[key_text(t) for t in ready], actual=label(event["index"]),
                       full=full, dormant=exact, flat_dormant=flat, hits=hits,
                       feasible_wait=int(bool(fit) and chosen is None),
                       partial_credit=int(bool(missing) and valid and offers["exact"] != offers["zero"]),
                       partial_chosen=int(bool(missing) and valid and chosen is not None and
                           offers["exact"][chosen] < offers["zero"][chosen]))
            if observed:
                # Keep the original pre-review table byte-for-byte unchanged.
                boundary = [partial_roots(waiting, live+[t], calls) for t in ready]
                row["partial_input_groups"] = boundary
                row["unexplained_blocks"] = [
                    d-f-len(g) for d,f,g in zip(exact, flat, boundary, strict=True)]
            for k,q in offers.items():
                allowed, pick, emptied = actions[k]
                row.update({k+"_prices":q, k+"_fit":allowed, k+"_choice":label(pick),
                            k+"_drain":emptied})
                if k != "exact":
                    row.update({k+"_price_diff":int(q != offers["exact"]),
                                k+"_fit_diff":int(allowed != fit),
                                k+"_action_diff":int(pick != chosen),
                                k+"_wait_diff":int((pick is None) != (chosen is None))})
            yield row
        preempted |= bool((sample or {}).get("preemptions"))
        if event["index"] is not None:
            issued.add(ready[event["index"]])
            skipped.update(ready[:event["index"]])


def summarize(data):
    groups = defaultdict(list)
    for r in data:
        groups[r["scenario"], r["strategy"]].append(r)
        groups["all", "all"].append(r)
    for (case, arm), group in sorted(groups.items()):
        stats = dict(scenario=case, strategy=arm, windows=len({r["window"] for r in group}),
                     states=len(group), active_ids=sum(r["active"] for r in group),
                     missing_ids=sum(r["missing"] for r in group),
                     incomplete_states=sum(bool(r["missing"]) for r in group),
                     waiting=sum(r["exact_choice"] == "wait" for r in group),
                     reasons=dict(sorted(Counter(r["freshness"] for r in group).items())))
        for k in group[0]:
            if k.endswith("_diff") or k in ("partial_credit", "partial_chosen",
                                           "feasible_wait", "exact_drain"):
                stats[k] = sum(r[k] for r in group)
        yield stats


def examples(data):
    tests = {(131,13):([133,165,165],[149,165,165],[0],[],"wait"),
             (100,15):([133,133,132,132,165,165],[149,149,148,148,165,165],
                       [0,1,2,3],[2,3],"g0002-s001:2")}
    for (repeat, idx), (base, strict, fits, strict_fits, choice) in tests.items():
        r, = [r for r in data if r["scenario"] == "multi_eos" and r["strategy"] == "tide"
              and (r["repeat"],r["decision"]) == (repeat,idx)]
        require(r["active"] == 2 and r["missing"] == r["fresh"] == 1 and
                r["exact_prices"] == base and r["strict_prices"] == strict and
                r["exact_fit"] == fits and r["strict_fit"] == strict_fits and
                r["exact_choice"] == "g0001-s000:2" and r["strict_choice"] == choice and
                r["full"][0] == 118 and r["dormant"][0] == 31,
                "pre-review counterexample changed")
        yield r


def verify(root, out, observed=False, check=False):
    phase = "supplement" if observed else "formal"
    policy = roots6.factory if observed else factory(phase)
    protocol, plans = audit6.frozen(root, phase)
    names = list(protocol["jobs"]) if observed else (
        [f"core-{k:02}" for k in range(10)]+["ablate-00","ablate-01"])
    arms = ("root6", "keep_root6") if observed else ("tide","queue6")
    data, sources = [], []
    for name in names:
        job = protocol["jobs"][name]
        attempts = sorted((root/name).glob("attempt-*"))
        require(attempts and (attempts[-1]/"finished.json").is_file(), "incomplete "+name)
        # Latest capture of a whole completed group. The main archive verifier
        # independently checks all earlier attempts and the recovery boundary.
        for group in job["groups"]:
            _, case = group[0][:2]
            if case not in CASES:
                continue
            folder = next(a for a in reversed(attempts)
                          if all((a/"raw"/(r[3]+".json.gz")).is_file() for r in group))
            meta = audit6.read(folder/"manifest.json")
            require(meta["protocol"] == digest(protocol) and meta["pool"] == CAP, "wrong source")
            closed = (folder/"finished.json").is_file()
            receipt = audit6.read(folder/("finished.json" if closed else "interrupted.json"))
            for repeat, _, arm, label, role in group:
                if arm not in arms:
                    continue
                file = folder/"raw"/(label+".json.gz")
                h = (next(v["sha"] for v in receipt["rows"] if v["window"] == label)
                     if closed else receipt["windows"][file.name])
                raw = load(file)
                require(sha(file) == h and raw["job"] == name and raw["window"] == label and
                        raw["strategy"] == arm and raw["repeat"] == repeat and role == "test" and
                        raw["case"] == case and raw["plan_hash"] == protocol["plans"]["qwen"][case],
                        "altered price source")
                plan = plans["qwen"][case]
                analyze5(meta, protocol["cases"][case], plan, raw, policy)
                if observed:
                    audit6.guard(raw)
                part = list(rows(raw, plan, protocol["cases"][case], observed))
                require(part, "no decisions after a first completion")
                data.extend(part)
                sources.append(dict(launch=name, attempt=folder.name, window=label,
                                    sha256=h, states=len(part), closed=int(closed),
                                    plan_sha256=raw["plan_hash"]))
    stats = list(summarize(data))
    total = next(r for r in stats if r["strategy"] == "all")
    require(total["windows"] == len(sources) == (24 if observed else 28), "coverage changed")
    if not observed:
        require(len(data) == 545 and total["flat_fit_diff"] == 0 and
                total["strict_fit_diff"] == 17, "pre-review validation failed")
        table(out/"examples.csv",list(examples(data)),check)
    table(out/"states.csv",data,check)
    table(out/"summary.csv",stats,check)
    table(out/"sources.csv",sources,check)
    if observed and (root/"effects.csv").is_file():
        import csv
        from .archive5 import add
        from .plots6 import supplement
        def read_table(name):
            with (root/name).open(encoding="utf-8-sig", newline="") as stream:
                return list(csv.DictReader(stream))
        add(out/"tradeoff.svg", supplement(read_table("effects.csv"), read_table("targets.csv")), check)
    checksum(out,check)
    print(phase,total)


def early(formal, out, check):
    """Post-hoc price of the two last first calls, only at queue6's actual issues."""
    protocol, plans = audit6.frozen(formal, "formal")
    found = []
    for i in range(3):
        run = f"ablate-{i:02d}"
        folder = formal/run/"attempt-000"
        meta = audit6.read(folder/"manifest.json")
        receipt = audit6.read(folder/"finished.json")
        require(meta["protocol"] == digest(protocol) and meta["pool"] == CAP, "early control")
        for case in CASES:
            label = f"{130+i}-{case}-queue6"
            path = folder/"raw"/(label+".json.gz")
            h = next(v["sha"] for v in receipt["rows"] if v["window"] == label)
            raw = load(path)
            require(sha(path) == h and raw["case"] == case and raw["window"] == label
                    and raw["job"] == run and raw["strategy"] == "queue6"
                    and raw["plan_hash"] == protocol["plans"]["qwen"][case], "early input")
            plan = plans["qwen"][case]
            specification = protocol["cases"][case]
            analyze5(meta, specification, plan, raw, factory("formal"))
            events = raw["trace"]["decisions"]
            issued = [j for j,e in enumerate(events) if e["index"] is not None]
            choices = [tuple(events[j]["ready"][events[j]["index"]]) for j in issued]
            require([t for t,k in choices[:8] if k == 1] == sorted(s["id"] for s in plan),
                    "early ordering")
            prompts = {s["id"]: s["prompt_ids"] for s in plan}
            output = {s["trajectory"]:s["output_ids"] for s in raw["tokens"] if s["turn"] == 1}
            def paths(ids):
                return {tuple(ids[:n]) for n in range(16,len(ids),16)}
            states = {s["decision"]:s for s in rows(raw, plan, specification, False)}
            calls = {(c["trajectory"],c["turn"]):c for c in raw["requests"]}
            for k in (6,7):
                j = issued[k]
                event, state = events[j], states[j]
                n, d = event["index"], event["detail"]
                # First calls of this last group have no dormant siblings. Check the
                # actual full-history difference, including any shared live prefixes.
                sleeping = set().union(*(paths(prompts[t]+output[t]) for t,_ in event["sleeping"]))
                active = set().union(*(paths(prompts[t]) for t,_ in event["active"]))
                dormant = len(sleeping-active-paths(prompts[choices[k][0]]))
                actual = d["estimate"]
                require(actual == state["full"][n] and d["fresh"] and
                        dormant == d["history_blocks"] and not d["returned"] and d["due"] == 24, "wrong early issue")
                found.append(dict(launch=run, scenario=case, window=label, sha256=h, decision=j,
                    issue_number=k+1, trajectory=choices[k][0], active=state["active"],
                    sleeping=len(event["sleeping"]), at_ms=1000*calls[choices[k]]["start_s"],
                    actual=actual, with_growth_only=actual+d["due"],
                    with_history_only=actual+d["history_blocks"],
                    with_inputs_only=state["exact_prices"][n],
                    with_flat_only=state["flat_prices"][n]))
    require(len(found)==12, "early coverage")
    table(out/"issues.csv", found, check)
    checksum(out,check)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--formal", type=Path, default=ROOT/"experiments/round6/formal")
    cli.add_argument("--supplement", type=Path, default=supplement6.PUBLIC)
    cli.add_argument("--out", type=Path, default=PUBLIC)
    scope = cli.add_mutually_exclusive_group()
    scope.add_argument("--precheck", action="store_true", help="only the published 28-window pre-review")
    scope.add_argument("--observed-only", action="store_true",
                       help="analyze the six-arm captures without historical, trace-specific assertions")
    cli.add_argument("--check", action="store_true")
    a = cli.parse_args()
    if not a.observed_only:
        verify(a.formal, a.out/"precheck", check=a.check)
    if not a.precheck and not a.observed_only:
        early(a.formal, a.out/"early", a.check)
    if not a.precheck:
        verify(a.supplement, a.out/"observed", observed=True, check=a.check)


if __name__ == "__main__":
    main()
