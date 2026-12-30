"""Rebuild the round-seven erratum from public records, using only the standard library.

No scheduler imports. Prices and shadow actions are rebuilt from admitted calls,
causal snapshots and token paths, then compared to the frozen traces. Apparent
trial types are used only to reproduce the old export and explain mismatches.
"""
from __future__ import annotations

import csv
import gzip
import hashlib
import io
import itertools
import json
import math
import operator
import re
from collections import Counter, defaultdict
from decimal import Decimal
from pathlib import Path
from statistics import median
from xml.etree import ElementTree

R7 = Path(__file__).resolve().parents[1]/"experiments"/"round7"
DEST = R7.parent/"round8"/"errata"
CAP = 148
LATE = ("H", "L", "S", "T", "M")
EARLY = ("E", "EH", "ER", "EC", "third", "fourth", "strictE", "tool16", "all20")
OPS = {">": operator.gt, "<": operator.lt, "<=": operator.le, ">=": operator.ge}


def check(ok, message):
    if not ok:
        raise ValueError(message)


def stringify(obj):
    return json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def fingerprint(obj):
    return sha(stringify(obj).encode())


class Archive:
    def __init__(self):
        self.hashes = {name: h for h, name in (s.split("  ", 1)
                       for s in (R7/"sha256.txt").read_text(encoding="utf-8-sig").splitlines())}
        self.used = {}
        lock = self.read("frozen/lock.json")
        self.lock = lock["protocol"]
        self.p = self.read("frozen/protocol.json")
        check(self.lock == fingerprint(self.p), "protocol")
        for path, value in lock["files"].items():
            check(self.hashes["frozen/"+path] == value, "lock "+path)
        aux = self.read("gates/mechanisms.json")
        check(aux["parent"] == self.lock, "mechanism order")
        self.jobs = {**self.p["jobs"], **aux["jobs"]}
        self.plans = json.loads(gzip.decompress(self.bytes("frozen/qwen.json.gz")))

    def bytes(self, name):
        data = (R7/name).read_bytes()
        check(sha(data) == self.hashes[name], "source hash "+name)
        self.used[name] = self.hashes[name]
        return data

    def read(self, name):
        return json.loads(self.bytes(name))

    def table(self, name):
        buf = io.StringIO(self.bytes("analysis/"+name+".csv").decode("utf-8-sig"), newline="")
        return list(csv.DictReader(buf))

    def windows(self, stage):
        gate = self.read(f"gates/{stage}.json")
        check(gate["passed"] and len(gate["starts"]) == 4, "incomplete "+stage)
        seen = set()
        for start in gate["starts"]:
            job = start["id"]
            base = job+"/"+start["attempt"]
            check(sha(self.bytes(base+"/checked.json")) == gate["proofs"][base], base)
            meta = self.read(base+"/manifest.json")
            receipts = {r["window"]: r["sha"] for r in self.read(base+"/finished.json")["rows"]}
            order = [r for r in meta["order"] if r[-1] == "test"]
            groups = self.jobs[job]["groups"]
            check(meta["protocol"] == self.lock and order == sum(groups, []), job)
            for repeat, case, arm, name, _ in order:
                data = self.bytes(base+"/raw/"+name+".json.gz")
                check(sha(data) == receipts[name] and name not in seen, name)
                seen.add(name)
                raw = json.loads(gzip.decompress(data))
                check([raw[k] for k in ("job", "repeat", "case", "strategy", "window")] ==
                      [job, repeat, case, arm, name] and
                      raw["plan_hash"] == self.p["plans"][meta["model"]][case], name)
                yield raw
        check(len(seen) == gate["tests"], stage+" receipt count")


def _prefixes(seq):
    # Literal full token prefixes. The final prompt position is private.
    return {tuple(seq[:n]) for n in range(16, len(seq), 16)}


def geometry(raw, plan):
    replies = {(r["trajectory"], r["turn"]): r for r in raw["tokens"]}
    calls = {(r["trajectory"], r["turn"]): r for r in raw["requests"]}
    check(len(calls) == len(replies) == 2*len(plan), "two turns required")
    paths, roots, hist, total, inputs = {}, {}, {}, {}, {}
    for row in plan:
        tr = row["id"]
        inputs[tr] = row["prompt_ids"]
        ids = inputs[tr]
        for t in (1, 2):
            k = tr, t
            c = calls[k]
            if t == 2:
                old = replies[tr, 1]
                obs = old["observation"]
                first = ids + old["output_ids"]
                check(len(first) == c["history_tokens"], "history length")
                ids = first + obs[int(bool(obs) and first[-1] == obs[0]):]
                hist[k] = _prefixes(first)
                roots[k] = {p for p in hist[k] if len(p) <= len(inputs[tr])}
            check(c["budget"] == row["budgets"][t-1] and c["input_tokens"] == len(ids)
                  and c["group"] == row["group_id"] and not c["error"], "incorrect workload")
            paths[k] = _prefixes(ids)
            total[k] = (len(ids) + c["budget"] + 14)//16
    return calls, paths, hist, roots, total, inputs


def status(sample, prior, sent, live, calls, known_peak, preempted):
    """Separate a proven post-snapshot submission from a previously missing ID."""
    if not sample:
        return ["missing"]*len(live), [0]*len(live), ["missing"], False
    stamp, step = sample["ns"], sample["step"]
    raw = {int(k): p for k, p in sample["progress"].items()}
    flags, states, counts = [], [], []
    if not (0 <= sample["age_ms"] <= 150 and 0 <= sample["used"] <= CAP and
            stamp > 0 and step >= prior.get("step", -1) and stamp >= prior.get("ns", 0)):
        flags.append("snapshot")
    if preempted:
        flags.append("preemption")
    if raw.keys() - {calls[k]["seed"] for k in live}:
        flags.append("identity")
    for k in live:
        s = calls[k]["seed"]
        p = raw.get(s, 0)
        if s not in raw:
            label = "new" if stamp <= sent.get(s, -1) and s not in prior else "old"
        elif type(p) is not int or not 0 <= p <= calls[k]["budget"]:
            label, p = "range", 0
        elif p < prior.get(s, 0):
            label = "rewind"
        elif stamp < sent.get(s, 0):
            label = "clock"
        else:
            label = "decode" if p else "zero"
            prior[s] = p
        states.append(label)
        counts.append(p)
        if label not in ("decode", "new", "zero"):
            flags.append(label)
    prior.update(step=max(prior.get("step", -1), step), ns=max(prior.get("ns", 0), stamp))
    if sample["used"] > known_peak:
        flags.append("physical")
    fresh = (not preempted and 0 <= sample["used"] <= CAP and "range" not in states and
             (not live and not sample["used"] or 0 <= sample["age_ms"] <= 150))
    return states, counts, flags, fresh


def select(prices, order, aged, drain):
    fit = [j for j, value in enumerate(prices) if value <= CAP]
    allowed = [aged] if aged is not None else order
    return fit, next((j for j in allowed if j in fit), drain)


def decisions(raw, plan):
    calls, paths, hist, roots, total, inputs = geometry(raw, plan)
    group = {k: c["group"] for k, c in calls.items()}
    prior, since, sent, submitted, skipped = {}, {}, {}, set(), Counter()
    arm = raw["strategy"].removesuffix("_plain")
    preempted = False
    for ix, e in enumerate(raw["trace"]["decisions"]):
        live, ready, sleep = [list(map(tuple, e[k])) for k in ("active", "ready", "sleeping")]
        closed = submitted - set(live)
        ended = Counter(t for _, t in closed)
        detail, chosen, sample = e["detail"], e["index"], e["sample"]
        for k in ready:
            since.setdefault(k, e["at"])
        live_paths = set().union(*(paths[k] for k in live))
        booked = len(live_paths) + sum(total[k] - len(paths[k]) for k in live)
        preempted |= bool(sample and sample["preemptions"])
        states, counts, faults, fresh = status(sample, prior, sent, live, calls, booked, preempted)
        if ended[1]:
            v = detail["v7"]
            check((states, counts, faults, fresh, booked) ==
                  (v["state"], v["counts"], v["faults"], detail["fresh"], detail["reserved"]),
                  f"snapshot {raw['window']} {ix}")
            valid = fresh and not faults
            positive = valid and any(counts)
            ranked = [[k[1] == 2, -len(paths[k] & live_paths), since[k], j]
                      for j, k in enumerate(ready)]
            order = sorted(range(len(ready)), key=ranked.__getitem__)
            aged = min((j for j, k in enumerate(ready) if skipped[k] and e["at"]-since[k] >= 1.8),
                       key=lambda j: since[ready[j]], default=None)
            hard = [booked + total[k] - len(paths[k] & live_paths) for k in ready]
            drain = None if live else min((j for j, f in enumerate(hard) if f <= CAP),
                                          key=lambda j: since[ready[j]])
            def pick(prices):
                return select(prices, order, aged, drain)
            queue = [k for k in ready if k[1] == 2]
            r = set().union(*(roots[k] for k in queue)) - live_paths
            t = set().union(*(roots[k] for k in sleep)) - live_paths
            history = set().union(*(hist[k] for k in queue + sleep)) - live_paths
            debt = [len((r | t) - paths[k]) for k in ready]
            def quote(freshness):
                return [f + max(0, d - (16 if freshness and k[1] == 2 else 0))
                        for k, f, d in zip(ready, hard, debt)]
            old, base = quote(fresh), quote(valid)
            ofit, oi = pick(old)
            vfit, vi = pick(base)
            check((ofit, oi, vfit, vi, aged, ranked, [skipped[k] for k in ready]) ==
                  (v["old_fit"], v["old"], v["valid_fit"], v["validated"], v["aged"],
                   v["rank"], v["bypass"]), "historical ranking")
            check([list(x) for x in zip(hard, old)] == detail["candidates"] and
                  debt == detail["dormant_roots"], "input path accounting")
            width = Counter(group[k] for k in live)
            blocked = (positive and not ofit and not vfit and 0 < len(live) < 8
                       and ended[1] == len(plan) and all(k[1] == 2 for k in live+ready))
            early = blocked and not ended[2]
            late = blocked and not sleep and len(live) == 3
            ret = sum(k[1] == 2 for k in live)
            held = {group[k] for k in queue+sleep}
            first_fits = any(k[1] == 1 and f <= CAP for k, f in zip(ready, hard))
            prices = {name: base.copy() for name in v["shadow"]}
            eligible = {name: [] for name in ("third", "fourth", "late")}
            forecast, ready_cost, tool_cost = {}, [], []
            for j, k in enumerate(ready):
                f, d, path, topic = hard[j], debt[j], paths[k], group[k]
                rd, td = len(r-path), len(t-path)
                ready_cost.append(rd)
                tool_cost.append(td)
                live_plus = live + [k]
                grace = 16 if k[1] == 2 and valid else 0
                prices["Z"][j] = f+d
                prices["G"][j] = f+max(0, d-(20 if positive and k[1] == 2 else grace))
                if "new" in states:
                    prices["strict"][j] = prices["strictE"][j] = f+d
                flat = 31*len(held - {group[z] for z in live_plus})
                partial = ((held & {group[z] for z in live_plus if z[1] == 1})
                           - {group[z] for z in live_plus if z[1] == 2})
                for variant, amount in (("flat", flat), ("patched", flat+len(partial)),
                                        ("history", len(history-path)), ("hard", 0)):
                    prices[variant][j] = f+max(0, amount-grace)
                if k[1] == 1:
                    if not ret and not ended[2]:
                        prices["growth"][j] = prices["history"][j]+24
                    mate = next((z for z in ready if z != k and z[1] == 1 and group[z] == topic), None)
                    if mate:
                        extra = total[mate] - len(paths[mate] & (path | live_paths))
                        prices["pair"][j] = prices["marginal"][j] = base[j]+extra
                elif live:
                    for test, limit in (("cap1", 1), ("cap2", 2), ("cap3", 3),
                                        ("if_first", 0 if first_fits else 8)):
                        if ret >= limit:
                            prices[test][j] = CAP+1

                def match(z):
                    if z == k or z[1] != 2 or group[z] != topic:
                        return False
                    a, b = inputs[k[0]], inputs[z[0]]
                    n = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))
                    return n//16 >= 2 and len(path & paths[z]) >= n//16

                early_slot, prediction = None, None
                if f <= CAP < f+max(0, d-16) and aged in (None, j):
                    if early and sorted(width.values()) == [2] and not width[topic] and any(map(match, ready)):
                        early_slot = 3
                    if early and sorted(width.values()) == [1, 2] and width[topic] == 1 and any(map(match, live)):
                        early_slot = 4
                    if early_slot:
                        rule = "third" if early_slot == 3 else "fourth"
                        eligible[rule].append(j)
                        for name, allowance in (("E", td-20), ("EH", 0), ("EC", d-51),
                                                ("ER", rd-20), ("all20", d-20), ("tool16", td-16)):
                            prices[name][j] = f+max(0, allowance)
                        prices[rule][j] = prices["E"][j]
                        if "new" not in states:
                            prices["strictE"][j] = prices["E"][j]
                    if late and any(map(match, live)):
                        eligible["late"].append(j)
                        progress = counts + [0]
                        h = min(calls[z]["budget"]-p for z, p in zip(live_plus, progress))
                        spare = [max(0, calls[z]["budget"]-p-h-2) for z, p in zip(live_plus, progress)]
                        whole = sum(spare)//16
                        individual = sum(total[z]-(calls[z]["input_tokens"]+calls[z]["budget"]+14-m)//16
                                         for z, m in zip(live_plus, spare))
                        prediction = [h, whole, individual, max(counts)]
                        forecast[j] = prediction
                        prices["H"][j] = f
                        for name, ok in (("L", True), ("S", max(counts) >= 32),
                                         ("T", whole >= base[j]-CAP), ("M", individual >= base[j]-CAP)):
                            if ok:
                                prices[name][j] = f+max(0, d-20)
                check(v["debt"][j] == [rd, td, rd+td-d, prediction or early_slot], "legacy trial")
            actions = {name: pick(q)[1] for name, q in prices.items()}
            check(actions == v["shadow"] and prices[arm] == v["prices"] and
                  pick(prices[arm]) == (v["fit"], chosen), f"action {raw['window']} #{ix}")
            check(chosen is None or hard[chosen] <= CAP, "hard limit")
            yield dict(decision=ix, at_s=e["at"], actual=chosen, V=vi, old=oi,
                       active=e["active"], ready=e["ready"], sleeping=e["sleeping"],
                       snapshot=sample["step"] if sample else None, state=states, faults=faults,
                       aged=aged, order=order, F=hard, D=debt, R=ready_cost, T=tool_cost,
                       price_old=old, price_V=base, price_actual=prices[arm],
                       price_third=prices["third"], price_fourth=prices["fourth"],
                       price_L=prices["L"], forecast=forecast, **eligible,
                       shadow={k: actions[k] for k in ("L", "third", "fourth", "E", "EH", "ER", "EC")})
        else:
            check("v7" not in detail, "unexpected opening label")
        if chosen is not None:
            k = ready[chosen]
            submitted.add(k)
            skipped.update(ready[:chosen])
            if sample:
                sent[calls[k]["seed"]] = sample["ns"] + round(sample["age_ms"]*1e6)


def classify(arm, is3, is4, late):
    """Separate admission policy from the presence of an auxiliary estimate."""
    variant = arm.removesuffix("_plain")
    if variant in EARLY and (is3 or is4):
        return "early_3" if is3 else "early_4"
    if variant in LATE and late:
        return "late_local"
    return "policy_"+variant


def attribution(stage, raw, plan, tables):
    name, arm = raw["window"], raw["strategy"]
    key = dict(stage=stage, job=raw["job"], window=name, case=raw["case"], arm=arm)
    calls = {(r["trajectory"], r["turn"]): r for r in raw["requests"]}
    stats = Counter()
    first_diff = {}
    first_step = {}
    base_step = raw["trace"]["base"]["step"]
    for line in raw["steps"].splitlines():
        event = json.loads(line)
        for seed, _, _ in event.get("tasks", ()):
            first_step.setdefault(seed, event["step"]-base_step-1)
    for q in decisions(raw, plan):
        j = q["actual"]
        selected = j is not None
        action = q["ready"][j] if selected else None
        table = dict(key, **q, action=action)
        tables["decisions"].append(table)
        stats["decisions"] += 1
        for k, alt in dict(q["shadow"], V=q["V"]).items():
            if alt != j:
                first_diff.setdefault(k, q["decision"])
        for label in ("third", "fourth", "late"):
            stats[label] += int(bool(q[label]))
        candidates = sorted(set(q["third"]+q["fourth"]+q["late"]))
        if not candidates:
            continue
        # The frozen forecast export picked the selected trial, or the first
        # trial in queue order on a wait. All eligible candidates remain here.
        target = j if j in candidates else candidates[0]
        for n in candidates:
            is3, is4, late = (n in q[k] for k in ("third", "fourth", "late"))
            old = "L" if late else "3" if is3 else "4"
            used = n == j
            row = dict(key, decision=q["decision"], candidate=n,
                       trajectory=q["ready"][n][0], seed=calls[tuple(q["ready"][n])]["seed"],
                       early3=int(is3), early4=int(is4), late=int(late),
                       actual_index=j, actual_action=action or "wait", submitted=int(used),
                       source=classify(arm, is3, is4, late) if used else
                              "other_candidate" if selected else "wait",
                       L_arm=int(arm == "L"), L_choice=q["shadow"]["L"],
                       L_same_submission=int(used and q["shadow"]["L"] == n),
                       L_wait=int(q["shadow"]["L"] is None), fourth_choice=q["shadow"]["fourth"],
                       F=q["F"][n], D=q["D"][n], ready_debt=q["R"][n], tool_debt=q["T"][n],
                       old_price=q["price_old"][n], V_price=q["price_V"][n],
                       actual_price=q["price_actual"][n], third_price=q["price_third"][n],
                       fourth_price=q["price_fourth"][n], L_price=q["price_L"][n],
                       forecast=q["forecast"].get(n), old_label=old if used else "",
                       prediction_row=int(n == target))
            row.update(elapsed=q["snapshot"]-base_step, actual_first_step=first_step[row["seed"]])
            tables["eligibility"].append(row)
            if is4 and late:
                tables["joint"].append(row)
            if n == target:
                tables["predictions"].append(row)
            if used:
                check(q["V"] is None and q["old"] is None and q["price_actual"][j] <= CAP,
                      "not a new submission")
                tables["interventions"].append(row)
                stats["submitted"] += 1
                if old == "L":
                    tables["legacy_L"].append(row)
    tables["windows"].append(dict(key, decisions=stats["decisions"], third=stats["third"],
                                  fourth=stats["fourth"], late=stats["late"], submitted=stats["submitted"],
                                  **{"first_vs_"+k: first_diff.get(k)
                                     for k in ("V", "L", "third", "fourth", "E", "EH", "EC", "ER")}))


def compare_exports(archive, tables):
    for entity in ("interventions", "predictions"):
        old = {}
        for f in sorted((R7/"analysis").glob("*/"+entity+".csv")):
            for r in archive.table(f.parent.name+"/"+entity):
                tag = f.parent.name, r["window"], int(r["decision"])
                check(tag not in old, "duplicate derived key")
                old[tag] = r
        for r in tables[entity]:
            tab = old.pop((r["stage"], r["window"], r["decision"]))
            check((r["F"], r["actual_price"]) == (int(tab["F"]), int(tab["price"])), "trial quote")
            if entity == "interventions":
                check((r["old_label"], r["seed"], r["old_price"]) ==
                      (tab["trigger"], int(tab["submitted"]), int(tab["old"])), "legacy map")
                check(r["elapsed"] == int(tab["elapsed"]), "snapshot step")
            else:
                check((r["forecast"] or (3 if r["early3"] else 4)) == json.loads(tab["trial"])
                      and r["trajectory"] == tab["target"] and bool(r["submitted"]) ==
                      (tab["submitted"] == "True") and r["actual_first_step"] ==
                      int(tab["actual_first_step"]), "prediction map")
        check(not old, "unmatched "+entity)

    joint = tables["joint"]
    legacy = tables["legacy_L"]
    changed = [r for r in legacy if r["L_wait"]]
    issues = Counter(r["stage"] for r in changed)
    check(len(joint) == 17 and len(changed) == 11 and len(legacy) == 68
          and sum(r["L_arm"] for r in legacy) == 26
          and issues == dict(observation=2, scope=4, unequal=2, wait=3)
          and all(r["source"] == "early_4" and r["fourth_choice"] == r["candidate"]
                  and r["actual_price"] <= CAP < r["L_price"] for r in changed)
          and [r for r in joint if r["submitted"]] == changed
          and all(r["source"] == "wait" for r in joint if not r["submitted"]),
          "legacy classification changed")
    sources = Counter(r["source"] for r in legacy)
    for stage in sorted({r["stage"] for r in tables["interventions"]}):
        items = [r for r in legacy if r["stage"] == stage]
        tables["labels"].append(dict(stage=stage, old_L=len(items), early_4=issues[stage],
            actual_L=sum(r["L_arm"] for r in items),
            others_same_as_L=sum(r["L_same_submission"] and not r["L_arm"] for r in items),
            joint_wait=sum(r["stage"] == stage and not r["submitted"] for r in joint),
            arms=dict(Counter(r["arm"] for r in items))))
    for w in tables["windows"]:
        if w["stage"] == "wait" and w["case"] == "long_now":
            tables["zero_wait"].append(w)
    counts = {arm: sum(w["first_vs_V"] is not None for w in tables["zero_wait"] if w["arm"] == arm)
              for arm in ("E", "EH", "ER")}
    check(counts["EH"] == 0 and counts["E"] == 1, "zero-wait boundary")
    return dict(legacy_L_sources=dict(sources), changed_labels=dict(issues), long_now_vs_V=counts)


def pct(v, p=.95):
    rows = sorted(v)
    if not rows:
        return None
    pos = p*(len(rows)-1)
    j = int(pos)
    return rows[j]+(pos-j)*(rows[math.ceil(pos)]-rows[j])


def ci(v):
    check(len(v) == 4, "require all four independent starts")
    draws = [median(x) for x in itertools.product(v, repeat=4)]
    return median(v), pct(draws, .025), pct(draws, .975)


def measures(raw, stage):
    calls = raw["requests"]
    groups = defaultdict(list)
    for r in calls:
        groups[r["group"]].append(r["end_s"])
        check(not r["error"] and (stage not in ("group", "early") or raw["case"] == "multi_eos" or
              r["output_tokens"] == r["budget"] and r["finish_reason"] == "length"), "workload")
    turns = [c for c in calls if c["turn"] == 2]
    n = sum(c["output_tokens"] for c in calls)
    done = [json.loads(x) for x in raw["scheduler"].splitlines()]
    check(max(c["end_s"] for c in calls) == raw["duration"] and len(done) == len(calls), "clock")
    info = dict(scheduler_preemptions=sum(c["preemptions"] for c in done),
                rescheduled_tokens=sum(c["replayed"] for c in done),
                group_span_ms=pct(1000*(max(t)-min(t)) for t in groups.values()),
                output_tokens_s=n/raw["duration"], makespan_s=raw["duration"])
    if stage == "early":
        info.update(first_p95=pct(1000*(c["end_s"]-c["ready_s"]) for c in calls if c["turn"] == 1),
                    second_p95=pct(1000*(c["end_s"]-c["ready_s"]) for c in turns),
                    return_queue_p95=pct(1000*(c["start_s"]-c["ready_s"]) for c in turns),
                    history_miss=sum(max(0, c["history_tokens"]-c["cached_tokens"]) for c in turns) /
                                 sum(c["history_tokens"] for c in turns))
        back = {c["seed"]: c["input_tokens"] for c in turns}
        steps = wides = pure = 0
        check(not info["scheduler_preemptions"] and not info["rescheduled_tokens"], "early safety")
        for line in raw["steps"].splitlines():
            s = json.loads(line)
            if s["event"] != "step":
                continue
            steps += 1
            emissions = sum(k in back and start+amount >= back[k] for k, start, amount in s["tasks"])
            if emissions >= 4:
                wides += 1
                pure += not s["prefill"]
        info.update(steps=steps, four_output_steps=wides, four_decode_steps=pure)
    return info


def gates(archive, all_stats, tables):
    original = archive.read("gates/development.json")
    actual = archive.read("analysis/verdict.json")
    fixed = [w for w in tables["windows"] if w["stage"] == "early" and w["case"] == "long_tool"]
    choices = {k: sum(w["first_vs_"+k] is not None for w in fixed if w["arm"] == "E")
               for k in ("EH", "EC", "ER")}
    candidate = "E" if min(choices.values()) >= 2 else "EH"
    controls = archive.p["rules"]["control_order"]

    def pairs(stage, case, arm, control, metric):
        return [(job, all_stats[stage, case, job, arm][metric], all_stats[stage, case, job, control][metric])
                for job in sorted({k[2] for k in all_stats if k[:2] == (stage, case)})]

    def rank(arm):
        return median(x/y for _, x, y in pairs("early", "long_tool", arm, "affinity", "output_tokens_s"))

    strongest = max((k for k in controls if k != candidate), key=rank)
    check(choices == original["E_distinct"] and candidate == actual["candidate"] == "EH"
          and strongest == actual["strongest"] == "ER"
          and sum(w["first_vs_V"] is not None for w in fixed if w["arm"] == candidate) == 4
          and all(math.isclose(rank(a), original["ranking"][a]) for a in controls), "selection")

    def add(stage, case, arm, control, metric, op, threshold, difference=False):
        items = pairs(stage, case, arm, control, metric)
        v = [x-y if difference else x/y for _, x, y in items]
        estimate, lo, hi = ci(v)
        item = dict(stage=stage, case=case, arm=arm, control=control, metric=metric,
                    quantity="delta" if difference else "ratio", values=v, estimate=estimate,
                    lo=lo, hi=hi, op=op, threshold=threshold,
                    point=OPS[op](estimate, threshold), interval=OPS[op](hi if "<" in op else lo, threshold))
        tables["gates"].append(item)
        return item

    for target in original["criteria"]:
        metric = target["metric"]
        scene = "multi_eos" if metric in ("first_p95", "second_p95", "history_miss") else "long_tool"
        row = add("early", scene, candidate, target["control"], metric, target["operator"],
                  target["threshold"], target["threshold"] == 0)
        check(row["point"] == target["passed"] and all(math.isclose(x, y, abs_tol=1e-8)
              for x, y in zip(row["values"], target["items"], strict=True)), "P1 gate")
    failed = [r["metric"] for r in tables["gates"] if not r["point"]]
    check(failed == ["output_tokens_s", "second_p95", "history_miss"]
          and not original["passed"] and not actual["promote"], "promotion")

    flags = {r["job"]: r["flags"] for r in archive.table("group/launches")}
    check(["P2", "grouped", "duration", "sorted7", "<=", 1, "upper"] in
          archive.p["rules"]["criteria"], "frozen time direction")
    for job, x, y in pairs("group", "grouped", "width7", "sorted7", "makespan_s"):
        tables["time"].append(dict(job=job, width7_s=x, sorted7_s=y, time_ratio=x/y,
                                   throughput_ratio=y/x, flags=flags[job]))
    for r in archive.table("group/targets"):
        metric, op = ("makespan_s", "<=") if r["control"] == "sorted7" else (r["metric"], r["op"])
        item = add("group", "grouped", "width7", r["control"], metric, op, float(r["cut"]))
        check((item["point"], item["interval"]) == (r["point"] == "True", r["interval"] == "True"),
              "P2 gate direction")
    group = [r for r in tables["gates"] if r["stage"] == "group"]
    check(len(group) == 6 and sum(r["point"] for r in group) == 4
          and sum(r["interval"] for r in group) == 3 and all(flags.values()), "P2 passes")
    return dict(candidate=candidate, strongest=strongest, failed=failed, promote=False,
                time_ratio=ci([r["time_ratio"] for r in tables["time"]]),
                throughput_ratio=ci([r["throughput_ratio"] for r in tables["time"]]))


def denominators(archive, stats, tables):
    """A zero difference may be reported as such. It is not a zero ratio."""
    for f in sorted((R7/"analysis").glob("*/effects.csv")):
        stage = f.parent.name
        for r in archive.table(stage+"/effects"):
            if r["quantity"] not in ("both_zero", "positive_over_zero", "undefined"):
                continue
            case, arm, ref, field = (r[x] for x in ("case", "arm", "control", "metric"))
            pairs = [(job, stats[stage, case, job, arm][field], stats[stage, case, job, ref][field])
                     for job in sorted({k[2] for k in stats if k[:2] == (stage, case)})]
            x = [item[1] for item in pairs]
            y = [item[2] for item in pairs]
            check(len(pairs) == 4 and 0 in y, "empty denominator")
            status = ("both_zero" if not any(x+y) else
                      "positive_over_zero" if any(p and not q for _, p, q in pairs) else "undefined")
            delta = [p-q for _, p, q in pairs]
            check(status == r["quantity"] and math.isclose(median(delta), float(r["estimate"])),
                  "zero handling")
            tables["undefined"].append(dict(stage=stage, case=case, arm=arm, control=ref,
                  metric=field, quantity=status, candidate=x, baseline=y, ratio=None,
                  delta_median=median(delta), display={"both_zero":"双零，无新增",
                  "positive_over_zero":"基准为零时有新增", "undefined":"部分分母为零"}[status]))
    counts = Counter(r["quantity"] for r in tables["undefined"])
    check(counts["both_zero"] == 553, "double-zero coverage")
    return dict(counts)


def strict(text, reference):
    last = (text.rstrip().splitlines() or [""])[-1].strip()
    m = re.fullmatch(r"####\s*\$?([-+]?(?:\d+|\d{1,3}(?:,\d{3})+)(?:\.\d+)?)\.?", last)
    if not m:
        return "format"
    return "correct" if Decimal(m.group(1).replace(",", "")) == Decimal(reference) else "incorrect"


def feedback(archive, raw, readings, out):
    case = raw["case"]
    tasks = archive.p["cases"][case]["questions7"]
    req = {(x["trajectory"], x["turn"]): x for x in raw["requests"]}
    tok = {(x["trajectory"], x["turn"]): x for x in raw["tokens"]}
    check(len(req) == len(tok) == 16, "P4 cardinality")
    for p in archive.plans[case]:
        tr = p["id"]
        task = tasks[int(p["group_id"][1:])]
        template = task["template"]
        check(p["reference"] == task["reference"], "P4 answer")
        a, b = req[tr, 1], req[tr, 2]
        identity = [raw["repeat"], case, tr, a["seed"], b["seed"]]
        entry = dict(job=raw["job"], window=raw["window"], arm=raw["strategy"], case=case,
                     trajectory=tr, template=template, identity=fingerprint(identity),
                     seed=a["seed"], next_seed=b["seed"])
        for t, side in ((1, "first"), (2, "second")):
            c, result = req[tr, t], tok[tr, t]
            text = result["text"]
            judgment = strict(text, task["reference"])
            check(c["verdict"] == judgment and c["budget"] == 192 and
                  c["output_tokens"] == len(result["output_ids"]) <= 192, "strict P4")
            reading = readings[fingerprint([task["question"], task["reference"], text])]
            entry[side+"_index"] = int(reading["index"])
            entry[side+"_reading"] = reading["a"] if reading["a"] == reading["b"] else "ambiguous"
            entry[side+"_strict"] = judgment
            entry[side+"_finish"] = c["finish_reason"]
        first = tok[tr, 1]
        obs = first["observation"]
        check(obs == p["feedback_options"][a["feedback"]] and a["feedback"] == a["verdict"]
              and b["input_tokens"] == len(p["prompt_ids"])+len(first["output_ids"])+len(obs)
              - int(first["output_ids"][-1] == obs[0]), "actual P4 feedback")
        entry.update(feedback=a["feedback"], feedback_hash=fingerprint(obs),
                     numeric=int(a["feedback"] == "incorrect"),
                     ambiguous_task=int(template == "weekly_saving"),
                     first_at_cap=int(a["output_tokens"] == 192))
        out.append(entry)


def p4(rows, tables):
    identities = defaultdict(list)
    pairs = defaultdict(list)
    for r in rows:
        identities[r["identity"]].append(r)
        pairs[r["first_index"], r["second_index"]].append(r)
    check(len(rows) == 256 and len(identities) == 64 and len(pairs) == 84
          and all(len({r["arm"] for r in group}) == len(group) == 4 for group in identities.values()),
          "P4 matching")
    for key, group in sorted(pairs.items()):
        r = group[0]
        check(len({x["feedback"] for x in group}) == 1, "inconsistent feedback")
        tables["feedback_pairs"].append(dict(first_index=key[0], second_index=key[1], template=r["template"],
              first_reading=r["first_reading"], second_reading=r["second_reading"],
              feedback=r["feedback"], calls=len(group), identities=len({v["identity"] for v in group})))
    numeric = [r for r in rows if r["numeric"]]
    clear = [r for r in numeric if not r["ambiguous_task"] and not r["first_at_cap"]]
    strict_set = [r for r in clear if r["first_reading"] == "wrong"]
    wrong = [r for r in tables["feedback_pairs"] if r["first_reading"] == "wrong"]
    def size(items):
        return [len(items), len({r["identity"] for r in items})]
    check((size(numeric), size(clear), size(strict_set)) == ([21, 6], [8, 2], [4, 1])
          and len(wrong) == 22 and Counter(r["feedback"] for r in wrong) == dict(format=18, incorrect=4)
          and not any(r["second_reading"] == "correct" for r in wrong)
          and not any((r["first_strict"] == "correct") != (r["second_strict"] == "correct")
                      for r in rows), "feedback transition")
    return dict(all=size(rows), numeric=size(numeric), ambiguous_task=size(
                [r for r in numeric if r["ambiguous_task"]]), capped=size([r for r in numeric if r["first_at_cap"]]),
                clear_task_uncapped=size(clear), clear_task_wrong=size(strict_set),
                text_pairs=len(pairs), wrong_pairs=len(wrong),
                actual_prompts_for_wrong_pairs=dict(Counter(r["feedback"] for r in wrong)),
                semantic_corrections=0, strict_gains=0, strict_losses=0)


def panels(archive, tables, result):
    html = archive.bytes("index.html").decode()
    deck, gates_text = html.split("const all=", 1)[1].split(", gate=", 1)
    charts = json.loads(deck)
    dev, _ = json.JSONDecoder().raw_decode(gates_text)
    check(dev == archive.read("gates/development.json"), "dashboard gates")
    changes = {}
    pairs = set()
    for r in tables["interventions"]:
        if r["stage"] in ("base", "early"):
            changes.setdefault(r["window"], r["elapsed"])
            if r["source"] in ("early_4", "late_local"):
                pairs.add((r["window"], r["decision"]))
    check(len(charts) == 96 and all(w["job"].split("-")[0] in ("base", "early")
          and changes.get(w["key"]) == w["change"] for w in charts), "dashboard markers")
    after = archive.table("after_pair")
    check(all((r["window"], int(r["trigger"])) in pairs for r in after), "after_pair keys")
    effects, mixed = [ElementTree.fromstring(archive.bytes("analysis/"+x+".svg"))
                      for x in ("effects", "mixed")]
    text = "".join(effects.itertext())
    check("sorted7" in text and format(result["throughput_ratio"][0], ".3f") in text and
          "固定短档优先" in "".join(mixed.itertext()), "archived panels")
    tables["panels"] = [
        dict(artifact="index.html", inspected=len(charts), impact="base、early 的首个放宽步及九项判据一致"),
        dict(artifact="analysis/after_pair.csv", inspected=len(after), impact="仅这两组，触发决策号一致"),
        dict(artifact="analysis/effects.svg", inspected="sorted7", impact="原图为吞吐比，时间比见补图"),
        dict(artifact="analysis/mixed.svg", inspected="short7", impact="混排执行时间线，不按回访资格分组"),
        dict(artifact="analysis/*/predictions.csv", inspected=len(tables["predictions"]),
             impact="预测向量保留，来源与资格分列"),
        dict(artifact="analysis/*/interventions.csv", inspected=len(tables["interventions"]),
             impact="以窗口和决定号连接更正表"),
        dict(artifact="analysis/*/effects.csv", inspected=len(tables["undefined"]),
             impact="缺分母行只报绝对变化")]


def chart(tables, result):
    """Supplement the old charts without changing labels in historical files."""
    labels = [("L 臂实际提交", sum(r["L_arm"] for r in tables["legacy_L"]), "#137969"),
              ("其他臂与 L 同选", sum(r["others_same_as_L"] for r in tables["labels"]), "#49749a"),
              ("早放第四条，L 等待", sum(result["changed_labels"].values()), "#b35132")]
    output = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 840 376" width="840" height="376">',
              '<rect width="840" height="376" rx="12" fill="#f6f8fa"/>',
              '<g font-family="Microsoft YaHei, sans-serif" font-size="16" fill="#21384b">',
              '<text x="30" y="41" font-size="21" font-weight="bold">旧表 68 次 L 标注的实际来源</text>']
    for j, (name, n, color) in enumerate(labels):
        y = 69+j*39
        output += [f'<text x="30" y="{y+16}">{name}</text>',
                   f'<rect x="230" y="{y}" width="{n*16}" height="21" rx="3" fill="{color}"/>',
                   f'<text x="{240+n*16}" y="{y+17}">{n}</text>']
    value, lo, hi = result["time_ratio"]
    x = lambda a: round(90+3500*(a-.98))
    output += ['<text x="30" y="229" font-size="20" font-weight="bold">按题排列的整批耗时比　width7 / sorted7</text>',
               f'<path stroke="#617580" stroke-dasharray="4 3" d="M{x(1)} 247v51"/>',
               f'<path stroke="#b35132" stroke-width="4" d="M{x(lo)} 273H{x(hi)}"/>',
               f'<circle cx="{x(value)}" cy="273" r="7" fill="#b35132"/>',
               f'<text x="{x(1)}" y="315" text-anchor="middle">1.00</text>']
    for n in (lo, value, hi):
        output.append(f'<text x="{x(n)}" y="{258 if n == value else 305}" text-anchor="middle">{n:.4f}</text>')
    output += ['<text x="30" y="354">低于 1 更快。四次启动均带设备标记，线段为配对中位比的双侧 95% 区间。</text>',
               '</g></svg>']
    return ("\n".join(output)+"\n").encode()


def csv_bytes(rows, compress):
    buff = io.StringIO(newline="")
    writer = csv.DictWriter(buff, list(dict.fromkeys(k for r in rows for k in r)), lineterminator="\n")
    writer.writeheader()
    for r in rows:
        writer.writerow({k: stringify(v) if isinstance(v, (list, dict)) else v for k, v in r.items()})
    data = buff.getvalue().encode("utf-8-sig")
    if not compress:
        return data
    stream = io.BytesIO()
    with gzip.GzipFile(fileobj=stream, mode="wb", compresslevel=6, mtime=0) as f:
        f.write(data)
    return stream.getvalue()


def main(out=DEST):
    archive, all_stats, tables = Archive(), {}, defaultdict(list)
    readings = {r["hash"]: r for r in archive.table("feedback/readings")}
    check(len(readings) == 148, "P4 readings")
    for folder in sorted((R7/"analysis").glob("*/effects.csv")):
        stage = folder.parent.name
        for raw in archive.windows(stage):
            if any("v7" in e["detail"] for e in raw["trace"]["decisions"]):
                attribution(stage, raw, archive.plans[raw["case"]], tables)
            if stage == "feedback":
                feedback(archive, raw, readings, tables["feedback"])
            all_stats[stage,raw["case"],raw["job"],raw["strategy"]] = measures(raw, stage)
    result = compare_exports(archive, tables)
    result.update(gates(archive, all_stats, tables))
    result["undefined"] = denominators(archive, all_stats, tables)
    result["feedback"] = p4(tables["feedback"], tables)
    panels(archive, tables, result)
    result["tables"] = {k: len(rows) for k, rows in tables.items()}
    result["raw_windows"] = len(all_stats)
    check(len(all_stats) == 960 and len(tables["windows"]) == 412
          and len(tables["decisions"]) == 9219, "archive completeness")
    tables["sources"] = [dict(path=path, sha256=h) for path, h in sorted(archive.used.items())]
    files = {}
    for name, rows in tables.items():
        compressed = name == "decisions"
        files[name+(".csv.gz" if compressed else ".csv")] = csv_bytes(rows, compressed)
    files["correction.svg"] = chart(tables, result)
    files["summary.json"] = (json.dumps(result, ensure_ascii=False, sort_keys=True, indent=2)+"\n").encode()
    files["sha256.txt"] = "".join(sha(data)+"  "+k+"\n" for k, data in sorted(files.items())).encode()
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    for name, data in files.items():
        dest = out/name
        if dest.exists():
            check(dest.read_bytes() == data, "refusing to overwrite different "+name)
        else:
            with dest.open("xb") as f:
                f.write(data)
    return result


if __name__ == "__main__":
    print(stringify(main()))
