"""Post-hoc checks. Compare task completion and censoring without changing any gate."""
from __future__ import annotations

from collections import defaultdict

from .round3_audit import require
from .runner import percentile
from .study3 import digest


def intervals(steps):
    """Wall intervals from the dispatch of one engine step to the next.

    Restrict the width comparison to adjacent, identical decode batches.
    A gap can include scheduler and host delays as well as GPU work.
    """
    groups = defaultdict(list)
    previous = None
    for j, step in enumerate(steps):
        steady = (not step["prefill"] and not step["preemptions"] and not step["replay"]
                  and step["tasks"] and all(t[2] == 1 for t in step["tasks"]))
        keys = tuple(sorted(t[0] for t in step["tasks"])) if steady else None
        if j:
            ms = (step["ns"] - steps[j-1]["ns"])/1e6
            require(ms >= 0, "backwards step clock")
            groups["all",0].append((ms,j-1))
            if keys and keys == previous:
                groups["steady",0].append((ms,j-1))
                groups["width",len(keys)].append((ms,j-1))
            else:
                groups["other",0].append((ms,j-1))
        previous = keys
    for (kind, width), group in sorted(groups.items()):
        values = [g[0] for g in group]
        peak, first = max(group, key=lambda g:g[0])
        yield dict(kind=kind, width=width or None, intervals=len(values),
                   total_ms=sum(values), mean_ms=sum(values)/len(values),
                   p50_ms=percentile(values,.50), p95_ms=percentile(values,.95),
                   p99_ms=percentile(values,.99), max_ms=peak, longest_from_step=first,
                   over_100ms=sum(v>100 for v in values), over_100ms_total=sum(v for v in values if v>100))


def _id(r):
    return r["trajectory"], r["turn"], r["seed"], r["budget"]


def _completion(calls):
    groups = defaultdict(list)
    for c in calls:
        groups[c["group"]].append(c["end_s"])
    require(len(groups) == 4 and all(len(g) == 4 for g in groups.values()),
            "need four groups of four")
    ready = sorted(max(g) for g in groups.values())
    return dict(**{f"ready_{k}_ms": 1000*t for k, t in enumerate(ready, 1)},
                mean_ready_ms=250*sum(ready),
                within_group_ms_p95=1000*percentile([max(g)-min(g) for g in groups.values()], .95))


def _compare_stops(label, name, ref, a, b):
    require(a.keys() == b.keys(), "different natural request sets")
    for turn in sorted({key[1] for key in a}):
        keys = [k for k in a if k[1] == turn]
        pairs = [(a[k], b[k]) for k in keys]
        row = dict(label, strategy=name, reference=ref, turn=turn, calls=len(keys),
                   budget=sum(k[-1] for k in keys))
        for prefix, arm in (("candidate_", a), ("control_", b)):
            rows = [arm[k] for k in keys]
            row.update({prefix+"output": sum(c["output_tokens"] for c in rows),
                        prefix+"length": sum(c["finish_reason"] == "length" for c in rows),
                        prefix+"stop_at_cap": sum(c["finish_reason"] == "stop" and c["full"]
                                                  for c in rows)})
        for field, check in (("length", lambda r: r["finish_reason"] == "length"),
                             ("cap", lambda r: r["full"])):
            row["new_"+field] = sum(check(x) and not check(y) for x,y in pairs)
            row["lost_"+field] = sum(check(y) and not check(x) for x,y in pairs)
        row.update(same_output_tokens=sum(x["output_tokens"] == y["output_tokens"] for x,y in pairs),
                   same_sequence=sum(x["sequence"] == y["sequence"] for x,y in pairs),
                   same_history=sum(x["context"] == y["context"] for x,y in pairs),
                   same_history_and_sequence=sum((x["context"], x["sequence"]) ==
                                                 (y["context"], y["sequence"]) for x,y in pairs))
        yield row


class Outcomes:
    def __init__(self):
        self.stops = defaultdict(dict)
        self.four = defaultdict(dict)

    def add(self, row, raw, plan):
        phase, job, case = row["phase"], row["job"], row["scenario"]
        natural = not row["fixed"] and phase in ("formal", "protection", "supplement")
        ordered = (phase == "formal" and case in ("four", "grouped") and
                   job in ("core", "smol", "pool128", "pool212", "pool511", "off"))
        if not natural and not ordered:
            return
        meta = (phase, job, row["launch"], row["attempt"], row["model"], row["pool"],
                row["apc"], row["repeat"], row["flag"])
        name = row["strategy"]
        tokens = {(t["trajectory"],t["turn"]): t for t in raw["tokens"]}
        calls = {_id(c): c for c in raw["requests"]}
        require(len(calls) == len(raw["requests"]) == len(tokens), "duplicate output identity")
        sequences = {k: digest(tokens[k[:2]]["output_ids"]) for k in calls}
        if natural:
            arms = self.stops[meta+(case,)]
            require(name not in arms, "duplicate natural arm")
            arms[name] = {}
            for k, c in calls.items():
                previous = tokens[k[0],k[1]-1] if k[1] > 1 else {}
                # Compare actual prior answer and observation separately from the new sampling.
                context = digest([previous.get("output_ids"), previous.get("observation")])
                arms[name][k] = dict(sequence=sequences[k], context=context, full=c["full"],
                                     output_tokens=c["output_tokens"], finish_reason=c["finish_reason"])
            return

        windows = self.four[meta]
        require((case,name) not in windows and all(c["ready_s"] == 0 and c["turn"] == 1 and
                c["output_tokens"] == c["budget"] == 128 for c in calls.values()), "order controls")
        schedule = [(e["ready"][e["index"]][0],len(e["active"])+1)
                    for e in raw["trace"]["decisions"] if e["index"] is not None]
        order = [k for k,n in schedule]
        if name == "baseline":
            require(order == [r["id"] for r in plan], "baseline did not retain input order")
        info = {k:row[k] for k in ("window","route6","steps","prefill","scheduler_preemptions",
                                    "rescheduled_tokens","output_tokens_s")}
        info.update(_completion(calls.values()), peak_client=max(n for k,n in schedule))
        windows[case,name] = (digest(sorted(plan,key=lambda p:p["id"])), order, sequences, info)

    def tables(self):
        fields = ("phase", "job", "launch", "attempt", "model", "pool", "apc", "repeat", "flag")
        out = {}
        unpaired = []

        def note_if_split(label, scenario, arms, reference, keys):
            # The input replay already rejects an incomplete comparison group.
            # Independent groups of that repeat can straddle a restart.
            require(any(k[:3] == key[:3] and k[3] != key[3] and k[4:8] == key[4:8]
                        and k[9:] == key[9:] and reference in items for k,items in keys.items()),
                    "missing control across all attempts")
            unpaired.append(dict(label, scenario=scenario, available=sorted(arms),
                                 missing=reference, reason="different_attempt"))

        stops = []
        for key, arms in sorted(self.stops.items()):
            label = dict(zip((*fields,"scenario"), key, strict=True))
            if "tide" not in arms:
                note_if_split(label, key[-1], arms, "tide", self.stops)
                continue
            for name, calls in sorted(arms.items()):
                refs = {"affinity" if "affinity" in arms else "cohort"}
                if name == "tide" and label["phase"] == "formal":
                    refs.update(arms)
                if label["phase"] == "protection" and (name.startswith("keep_") or name=="tide"):
                    refs.add("cohort")
                if name.startswith("keep_"):
                    refs.add(name.removeprefix("keep_"))
                if name == "keep_root6":
                    refs.update(("keep_queue6", "queue6", "tide"))
                if name == "root6":
                    refs.add("queue6")
                for ref in sorted((refs & arms.keys()) - {name}):
                    stops.extend(_compare_stops(label, name, ref, calls, arms[ref]))
        if stops:
            out["natural_stops.csv"] = stops

        groups = []
        for key, windows in sorted(self.four.items()):
            label = dict(zip(fields, key, strict=True))
            if ("grouped","baseline") not in windows:
                note_if_split(label, "four", windows, ("grouped","baseline"), self.four)
                continue
            plan, order, answers, base = windows["grouped","baseline"]
            for (case, name), (inputs, issue, sequences, info) in sorted(windows.items()):
                require(plan == inputs and answers.keys() == sequences.keys(), "order control changed")
                times = {f"delta_{k}_ms": info[f"ready_{k}_ms"]-base[f"ready_{k}_ms"]
                         for k in range(1,5)}
                groups.append(dict(label, scenario=case, strategy=name, **info,
                    grouped_baseline=base["window"], same_issue_order=int(order == issue),
                    same_sequences=sum(answers[k] == sequences[k] for k in answers),
                    speed_vs_grouped=info["output_tokens_s"]/base["output_tokens_s"], **times))
        if groups:
            out["group_ready.csv"] = groups
        if unpaired:
            out["unpaired_outcomes.csv"] = unpaired
        return out
