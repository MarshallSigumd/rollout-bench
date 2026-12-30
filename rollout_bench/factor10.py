"""R10 CPU-only, fixed-trace factor experiment. Run with -B and optional --check.

Interpretation locked before the first replay. Release eligibility is the R6/R9
original-slot, original-key test, even after a same-key rewrite. Direct credit
always requires the same full pre-fork generation. For the stricter possible
reading of the protocol we additionally count changes in eligible scores and
permutations if original generation were required at each release.

Only the observed runs have actual completion times. No scores or historical
targets are used to choose the next simulated slot. Simulations never drive
the engine. Old inputs are read under the R10 base lock.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import gzip
from hashlib import sha256
import io
import json
from statistics import median

from . import lock10
from .factor10_pool import MODES, Treatment, check_work, copies, deployed, verify_switch
from .factor10_evidence import compare, placebo, ratio
from .replay9_bounds import enumerate_small, floor_for
from .replay9_inputs import ReplayError, Trace, check, digest
from .replay9_r8 import captures

TARGET = lock10.OUT / "factor"
TIMELINE = "813-fixed3-hard"
MAIN = ("off", "original")
SUBSTITUTE = (
    ("original", "stable"), ("original", "depth"), ("original", "time"),
    ("original", "early"), ("original", "late"), ("depth", "coverage"),
    ("depth_time", "original"), ("depth", "depth_time"), ("coverage", "original"),
    ("off", "stable"), ("off", "depth"), ("stable", "depth"), ("early", "late"))
FACTORS = ("depth", "coverage", "depth_time", "original")
MEASURES = ("before", "after", "G", "C", "net", "ratio", "worst", "harmed", "harmed_ids",
            "worst_ids", "max_before", "max_after", "max_after_ids", "changed",
            "linked_gain", "linked_loss", "linked_versions", "linked_G", "linked_C",
            "changed_width_steps", "changed_hit_lengths")
FIRSTS = ("first_queue", "first_head", "first_take_order", "first_take_set",
          "first_victims", "first_linked_take", "first_effect")


def compact(x):
    return json.dumps(x, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


def table(rows):
    keys = list(dict.fromkeys(k for row in rows for k in row))
    buf = io.StringIO(newline="")
    w = csv.DictWriter(buf, keys, lineterminator="\n")
    w.writeheader()
    for row in rows:
        w.writerow({k: compact(v) if isinstance(v, (tuple, list, dict)) else v
                    for k, v in row.items()})
    return buf.getvalue().encode("utf-8")


class Archive:
    """Stream window-local JSON lines. Do not keep uncompressed ledgers in RAM."""

    def __init__(self):
        self.buffer = io.BytesIO()
        self.stream = gzip.GzipFile(fileobj=self.buffer, mode="wb", compresslevel=5, mtime=0)

    def add(self, data):
        self.stream.write((compact(data) + "\n").encode("utf-8"))

    def seal(self):
        self.stream.close()
        return self.buffer.getvalue()


def validate_certificate(cert, bound):
    """Recheck both sides directly, without using the optimizer's recurrence."""
    caps, intervals = cert["capacities"], cert["intervals"]
    points, cut = set(cert["points"]), set(cert["discarded"])
    check(len(caps) == len(cert["events"]) and len(points) == len(cert["points"])
          and len(intervals) + bound["active_hits"] == 280, "certificate shape")
    load = [0] * len(caps)
    charged = set()
    for j, (s, e, key, seed) in enumerate(intervals):
        check(0 <= s < e <= len(caps) and cert["events"][e][2:] == (seed, "take"),
              "invalid retention endpoint")
        if any(s <= i < e for i in points):
            charged.add(j)
        if j not in cut:
            for i in range(s, e):
                load[i] += 1
    check(all(0 <= x <= c <= 148 for x, c in zip(load, caps)),
          "retained set violates capacity")
    check(len(charged) - sum(caps[i] for i in points) == len(cut) == cert["loss"]
          and bound["floor"] == 128 + 16*len(cut), "dual bound mismatch")


def measured(t, run, raw, work, keys, bound, path, fingerprint):
    returning = [c for c in t.calls.values() if c.turn == 2]
    last = max(t.first[c.seed][0] for c in returning)
    finish = max(c.row["end_s"] for c in returning)
    peak = max(run.lookups[c.seed].refill for c in returning)
    out = dict(**keys, observed=run.mode, source_path=path, sha256=fingerprint,
               salt_sha256=digest(t.salt), group=0, calls=len(t.calls),
               output=sum(c.row["output_tokens"] for c in t.calls.values()),
               steps=len(t.frames), base_step=t.base_step, releases=len(run.rankings),
               full_publications=sum(v.full is not None for v in run.versions.values()),
               touches=sum(len(q.hits) for q in run.lookups.values()),
               duration_s=raw["duration"], last_start=last,
               last_ids=[c.identity for c in returning if t.first[c.seed][0] == last],
               slowest_topics=sorted({c.row["group"] for c in returning if c.row["end_s"] == finish}),
               slowest_ids=[c.identity for c in returning if c.row["end_s"] == finish],
               completion_s=finish, max_actual=peak,
               max_actual_ids=[c.identity for c in returning if run.lookups[c.seed].refill == peak],
               floor=bound["floor"] if bound else None,
               bound_scope="partial" if bound else "same_key_copies_only",
               actual_switch_pair=False, G=None, C=None, net=None, ratio=None, worst=None,
               engine_receive_s=None, **run.summary())
    people = []
    for c in returning:
        q = run.lookups[c.seed]
        first = run.completed[c.identity, 1].call
        people.append(dict(**keys, identity=c.identity, group=c.row["group"], seed=c.seed,
                           step=q.at[0], position=q.at[1], first_seed=first.seed,
                           before_end_s=first.row["end_s"], ready_s=c.row["ready_s"],
                           start_s=c.row["start_s"], end_s=c.row["end_s"], **work[c.identity],
                           first_hit_blocks=len(run.lookups[first.seed].hits),
                           return_hit_blocks=len(q.hits), refill=q.refill,
                           engine_receive_s=None))
    return out, people


def fixed_scope(raw, index):
    case, source = raw["case"], raw["strategy"]
    condition = "fixed" if case.startswith("fixed") else (
        "rotating" if case.startswith("rotate") else "aa")
    section = "copies" if case == "long_tool" else (
        "main" if source in ("affinity", "hard") else "other")
    return dict(index=index, window=raw["window"], source=source, condition=condition,
                repeat=raw["repeat"], section=section)


def factorial(keys, modes):
    values = [modes[m].refill if m in modes else None for m in FACTORS]
    a, b, c, d = values

    def delta(x, y):
        return None if x is None or y is None else x - y

    cov0, cov1, t0, t1 = delta(a, b), delta(c, d), delta(a, c), delta(b, d)
    check(delta(cov0, cov1) == delta(t0, t1), "factorial decomposition")
    return dict(**keys, B00=a, B10=b, B01=c, B11=d,
                coverage_without_time=cov0, coverage_with_time=cov1,
                time_without_coverage=t0, time_with_coverage=t1, interaction=delta(cov0, cov1))


def metadata(keys, actual, pair):
    return dict(**keys, baseline=pair[0], variant=pair[1], observed=actual["observed"],
                source_last_start=actual["last_start"], source_last_ids=actual["last_ids"],
                source_slowest_topics=actual["slowest_topics"], source_end_s=actual["completion_s"],
                source_duration_s=actual["duration_s"], shadow_end_s=None, shadow_duration_s=None)


def compact_pair(meta, comparison, error=None):
    d = dict(**meta, valid=error is None, error=error)
    d.update({k: comparison.get(k) for k in MEASURES})
    for k in FIRSTS:
        x = comparison.get(k)
        d[k] = x["at"] if isinstance(x, dict) else x
    d["quantity_only"] = ((d["before"] > 0 and 5*d["after"] <= 4*d["before"])
                           if not error and meta["baseline"] == "off" else None)
    d["positive_direct"] = bool(d["linked_gain"] and d["net"] > 0) if not error else None
    return d


def group_costs(rows):
    groups = defaultdict(list)
    for r in rows:
        groups[r["section"], r["source"], r["condition"], r["baseline"], r["variant"]].append(r)
    for (section, source, condition, base, variant), group in groups.items():
        ok = [r for r in group if r["valid"]]
        g, c = (sum(r[k] for r in ok) for k in ("G", "C"))
        worst = max((r["worst"] for r in ok), default=None)
        yield dict(section=section, source=source, condition=condition, baseline=base,
                   variant=variant, planned=len(group), valid=len(ok), G=g if ok else None,
                   C=c if ok else None, net=g-c if ok else None, ratio=ratio(c, g),
                   median_net=median(r["net"] for r in ok) if ok else None, worst=worst,
                   worst_cases=[[r["window"], x] for r in ok if r["worst"] == worst
                                for x in r["worst_ids"]],
                   harmed=sum(r["harmed"] for r in ok) if ok else None,
                   direct_positive=sum(r["positive_direct"] for r in ok),
                   queue=sum(r["first_queue"] is not None for r in ok),
                   chosen=sum(r["first_victims"] is not None for r in ok),
                   linked=sum(r["first_effect"] is not None for r in ok),
                   transfer_ties=sum(r["net"] == 0 and r["C"] > 0 for r in ok),
                   G0_Cpositive=sum(not r["G"] and r["C"] > 0 for r in ok),
                   quantity_only=(sum(r["quantity_only"] for r in ok) if base == "off" else None))


def counterexamples(rows):
    # Source order, then the frozen pair order. Report both the first example
    # overall and the first per direction, including explicit nulls.
    criteria = {
        "queue": lambda r: r["first_queue"] is not None,
        "victim": lambda r: r["first_victims"] is not None,
        "direct_effect": lambda r: r["first_effect"] is not None,
        "victim_no_hit_change": lambda r: r["first_victims"] is not None and
                                            not r["changed_hit_lengths"],
        "tie_with_transfer": lambda r: not r["net"] and r["C"] > 0,
        "winner": lambda r: r["net"] > 0,
        "loser": lambda r: r["net"] < 0,
        "simpler_wins": lambda r: r["baseline"] == "original" and
                                     r["variant"] in ("depth", "stable") and r["net"] > 0,
        "simpler_loses": lambda r: r["baseline"] == "original" and
                                      r["variant"] in ("depth", "stable") and r["net"] < 0,
        "zero_gain_with_loss": lambda r: not r["G"] and r["C"] > 0,
    }

    def first_cases(candidates):
        return {tag: next((r for r in candidates if r["valid"] and matches(r)), None)
                for tag, matches in criteria.items()}

    results = {}
    for section in ("all", "main", "other"):
        scoped = [r for r in rows if section == "all" or r["section"] == section]
        by_pair = {a+"->"+b: first_cases([r for r in scoped if r["baseline"] == a and
                                        r["variant"] == b]) for a, b in (MAIN, *SUBSTITUTE)}
        results[section] = dict(first=first_cases(scoped), by_pair=by_pair)
    return results


def summary(sheets, small, timeline):
    actual = sheets["measured"]
    check(Counter(x["section"] for x in actual) == {"main":16, "other":56, "copies":8},
          "historical scope")
    check(len(sheets["shadow"]) == 72 and len(sheets["substitutions"]) == 72 * len(SUBSTITUTE)
          and len(sheets["factorial"]) == 72 and len(sheets["runs"]) == 72 * 9 + 8
          and len(sheets["measured_people"]) == 80 * 8, "matrix completeness")
    primary = {}
    for source in ("affinity", "hard"):
        rows = [r for r in sheets["shadow"] if r["condition"] == "fixed" and r["source"] == source]
        check(len(rows) == 4, "fixed source denominator")
        delta = [r["net"] for r in rows]
        primary[source] = dict(windows=[r["window"] for r in rows], off_minus_original=delta,
                               median=median(delta) if None not in delta else None,
                               qualified=sum(r["positive_direct"] is True for r in rows),
                               denominator=4, valid=sum(r["valid"] for r in rows))
    valid = [r for r in sheets["runs"] if r["valid"]]
    check(small == 3402, "small exact enumeration")
    counts = Counter(x["section"] for x in actual)
    return dict(source="R8 archived inference only", windows=len(actual), sections=dict(counts),
                actual_calls=sum(x["calls"] for x in actual),
                actual_steps=sum(x["steps"] for x in actual),
                actual_outputs=sum(x["output"] for x in actual),
                published=sum(x["full_publications"] for x in actual),
                touched=sum(x["touches"] for x in actual),
                certificates=sum(x["floor"] is not None for x in actual), exhaustive=small,
                repeated_keys=dict(Counter(x["window"] for x in sheets["copies"])),
                placebo_windows=sum(x["same"] is True for x in sheets["controls"]),
                placebo_successes=sum(x["success"] is True for x in sheets["controls"]),
                fixed=primary, mechanism_only=all(r["qualified"] >= 2 for r in primary.values()),
                actual_switch_pairs=0, measured_effect=None, services_started=0,
                runs_planned=len(sheets["runs"]), runs_valid=len(valid),
                failures=[x for x in sheets["runs"] if not x["valid"]],
                generation_scores_differ=sum(x["generation_scores_differ"] for x in valid),
                generation_queue_differs=sum(x["generation_queue_differs"] for x in valid),
                min_free=min(x["min_free"] for x in valid), max_width=max(x["peak"] for x in valid),
                tie_check={k: timeline.get(k) for k in ("window", "G", "C", "net", "worst")})


def build():
    lock10.verify("factor")
    base = lock10.verify("base")
    sources = [x for x in base["window_order"] if x.startswith("experiments/round8/")]
    check(len(sources) == 80, "locked source count")
    sheets = defaultdict(list)
    events, bounds, pairs = Archive(), Archive(), Archive()
    all_rows, timeline = [], {}
    small = enumerate_small()
    for index, (raw, plan, rel, fingerprint) in enumerate(captures()):
        path = "experiments/round8/" + rel
        check(path == sources[index] and base["files"][path] == fingerprint, "locked source")
        keys = fixed_scope(raw, index)
        source, window = keys["source"], keys["window"]
        mode = deployed(source)
        trace = Trace(raw, plan, mode, legacy=True)
        bits = [row["guard6"]["enabled"] for f in trace.frames for row, _ in f.releases]
        check(verify_switch(source, bits) == mode, "release bit readback")
        work = check_work(trace, plan, raw)
        actual = Treatment(trace, mode, verify=True).run()
        stats = {}
        bound = floor_for(trace, actual, stats)
        if trace.partial:
            validate_certificate(stats["bound"], bound)
            bounds.add(dict(**keys, certificate=stats["bound"], bound=bound))
        else:
            twins = list(copies(window, actual))
            check(twins and len(twins) == actual.counters["duplicate_publications"],
                  "duplicate-publication count")
            sheets["copies"].extend(twins)
        obs, people = measured(trace, actual, raw, work, keys, bound, path, fingerprint)
        sheets["measured"].append(obs)
        sheets["measured_people"].extend(people)
        runs, failures = {mode: actual}, {}
        for trial in (MODES if trace.partial else ("off",)):
            detail = dict(**keys, mode=trial, observed=(trial == mode), valid=True, error=None)
            if trial != mode:
                try:
                    sim = Treatment(trace, trial).run()
                    check(sim.refill >= bound["floor"], "below optimistic interval floor")
                    for at, e in actual.events.items():
                        check(sim.events[at]["free_after"] == e["free_after"],
                              f"live shape changed at {at}")
                    runs[trial] = sim
                except ReplayError as exc:
                    failures[trial] = str(exc)
                    detail.update(valid=False, error=str(exc))
            if trial in runs:
                r = runs[trial]
                detail.update(**r.summary(),
                              generation_scores_differ=r.counters["generation_scores_differ"],
                              generation_queue_differs=r.counters["generation_queue_differs"])
                events.add(dict(window=window, mode=trial, observed=(trial == mode),
                                salt_sha256=obs["salt_sha256"], group=0, widths=r.widths, **r.ledger))
            sheets["runs"].append(detail)
        if "off" in runs:
            control = placebo(runs["off"], Treatment(trace, "off").run())
        else:
            control = dict(same=None, queue_changes=None, victim_changes=None, net=None, success=None)
        sheets["controls"].append(dict(**keys, **control))
        if not trace.partial:
            continue
        sheets["factorial"].append(factorial(keys, runs))
        for pair in (MAIN, *SUBSTITUTE):
            u, v = pair
            meta = metadata(keys, obs, pair)
            report = {}
            error = "; ".join(m + ": " + failures[m] for m in pair if m in failures) or None
            if not error:
                report = compare(runs[u], runs[v])
                check(len(report["identities"]) == 8, "incomplete cost ledger")
                for x in report["identities"]:
                    d = dict(**keys, baseline=u, variant=v)
                    d.update({k: x[k] for k in ("identity", "seed", "lookup", "before", "after",
                              "saved", "before_hits", "after_hits", "strict", "reason")})
                    sheets["by_identity"].append(d)
                    if x["saved"]:
                        sheets["witnesses"].append(dict(**keys, baseline=u, variant=v, **x))
            row = compact_pair(meta, report, error)
            sheets["shadow" if pair == MAIN else "substitutions"].append(row)
            all_rows.append(row)
            extended = {**keys, "source_path":path, "salt_sha256":obs["salt_sha256"], "group":0,
                        "observed":mode, "baseline":u, "variant":v, "error":error, **report}
            pairs.add(extended)
            if window == TIMELINE and pair == ("original", "stable"):
                timeline = dict(**extended, base_step=trace.base_step, aliases=actual.ledger["aliases"])
    check(timeline, "missing transfer example")
    sheets["grouped"] = list(group_costs(all_rows))
    results = summary(sheets, small, timeline)
    sheets["witnesses"]  # Keep an explicit empty table if all returns coincide.
    files = {name+".csv":table(rows) for name, rows in sheets.items()}
    files.update({"events.jsonl.gz":events.seal(), "bounds.jsonl.gz":bounds.seal(),
                  "comparisons.jsonl.gz":pairs.seal(), "summary.json":lock10.encoded(results),
                  "counterexamples.json":lock10.encoded(counterexamples(all_rows)),
                  "timeline.json":lock10.encoded(timeline)})
    files["sha256.txt"] = "".join(sha256(data).hexdigest()+"  "+name+"\n"
                                    for name, data in sorted(files.items())).encode("ascii")
    return files


def main():
    parser = argparse.ArgumentParser(description="R10 offline factor replay, no model calls")
    parser.add_argument("--check", action="store_true", help="require and compare existing files")
    args = parser.parse_args()
    files = build()
    if args.check:
        for name, content in files.items():
            check((TARGET/name).read_bytes() == content, "reproduction mismatch: "+name)
    else:
        check(not any((TARGET/name).exists() for name in files), "archive exists, use --check")
        for name, content in files.items():
            lock10.publish(TARGET/name, content)
    print(files["summary.json"].decode("utf-8"))


if __name__ == "__main__":
    main()
