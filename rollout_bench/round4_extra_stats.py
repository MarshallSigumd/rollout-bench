"""Keep post-study estimates separate from the five-arm campaign."""
from __future__ import annotations

import csv
import json
import shutil
import tempfile
from pathlib import Path
from statistics import median

from .bench import csv_file
from .campaign4 import checksums, conditions, files, history_cost, tables, termination
from .round3_audit import require
from .round4_audit import audit
from .round4_followup import jobs, protocol, settings
from .round4_stats import aggregate, index_by, pair
from .runner import percentile
from .study4 import ARMS


def validate_design(rows, design="refinement"):
    require(len({r["cache_salt"] for r in rows}) == len(rows), "cache isolation")
    arms = ARMS[design]
    n = len(arms)
    start = settings(design)["first_repeat"]
    expected = {(j["job"], case) for j in jobs(design) for case in j["cases"]}
    cases = index_by(rows, "job", "scenario")
    require(set(cases) == expected, "missing or unexpected condition")
    for spec in jobs(design):
        count = spec["repeats"]
        require(count in (n, 2*n), "incomplete rotation")
        for case in spec["cases"]:
            runs = index_by(cases[spec["job"], case], "repeat")
            require(set(runs) == {(k,) for k in range(start, start+count)}, "repeat range")
            order = [[r["strategy"] for r in runs[k,]] for k in range(start, start+count)]
            require(all(len(r) == n and set(r) == set(arms) for r in order) and
                    all(set(pos) == set(arms) for pos in zip(*order[:n])) and
                    all(order[k] == order[k-n][::-1] for k in range(n, count)), "order")


def goals(pairs):
    """Critical study first. Other settings show transfer, not pooled evidence."""
    targets = settings()["criteria"]
    controls = [("tool_wait", "affinity", "output_tokens_s_pct", "min", "short_tool_min_vs_affinity"),
                ("grouped", "adaptive", "output_tokens_s_pct", "min", "grouped_min_vs_adaptive"),
                ("grouped", "adaptive", "preemptions", "max", "grouped_preemption_max_ratio"),
                ("multi_eos", "affinity", "history_miss_pct", "max", "natural_history_miss_vs_affinity")]
    for spec in jobs():
        for case, control, metric, direction, key in controls:
            if case not in spec["cases"]:
                continue
            matched = [r for r in pairs if (r["job"], r["scenario"], r["strategy"], r["control"]) ==
                       (spec["job"], case, "balanced", control)]
            require(len(matched) == spec["repeats"], "target subset")
            if metric == "preemptions":
                count = sum(r["ref_preemptions"] for r in matched)
                ratio = sum(r["new_preemptions"] for r in matched)/count if count else None
                n = len(matched) if count else 0
            else:
                vals = [r[metric] for r in matched if r[metric] is not None]
                ratio = 1 + median(vals)/100 if vals else None
                n = len(vals)
            ok = None
            if ratio is not None and n == len(matched):
                ok = ratio >= targets[key] if direction == "min" else ratio <= targets[key]
            yield dict(job=spec["job"], scenario=case, control=control, measure=metric,
                       valid=n, planned=len(matched), ratio=ratio, direction=direction,
                       threshold=targets[key], passed=ok)


def wave_latency(rows, source):
    for (job,), windows in index_by(rows,"job").items():
        with (source/job/"requests.csv").open(encoding="utf-8-sig", newline="") as f:
            calls = index_by(csv.DictReader(f),"window")
        for r in windows:
            if not r["scenario"].startswith("mixed"):
                continue
            items = calls[r["window"],]
            require(sorted(int(x["budget"]) for x in items) == [64]*4+[128,192,192,256],
                    "mixed budget set")
            d = {k:r[k] for k in ("job","scenario","repeat","strategy","window",
                                   "kv_active_blocks_peak","preemptions","rescheduled_tokens")}
            d["native_demand_peak"] = r.get("native_demand_peak")
            for var in ("release_estimate","release_full_demand","release_excess"):
                d[var] = r.get(var)
            for size in ("64","128","192","256","all"):
                group = [x for x in items if size=="all" or x["budget"]==size]
                for field in ("client_queue_ms","ready_latency_ms"):
                    d[field+"_"+size+"_p95"] = percentile([float(x[field]) for x in group],.95)
            require(abs(d["ready_latency_ms_64_p95"]-r["short_p95_ms"])<1e-6 and
                    abs(d["ready_latency_ms_all_p95"]-r["ready_latency_ms_p95"])<1e-6,
                    "stratified P95")
            yield d


def wave_goals(pairs, latencies):
    targets = settings("release")["criteria"]
    latency = {(r["job"],r["scenario"],r["repeat"],r["strategy"]):r for r in latencies}
    for spec in jobs("release"):
        job = spec["job"]
        for case in spec["cases"]:
            group = [r for r in pairs if (r["job"],r["scenario"],r["strategy"],r["control"]) ==
                     (job,case,"wave","span")]
            require(len(group) == spec["repeats"], "release target subset")
            def test(name, metric, values, *, total=False):
                vals = [v for v in values if v is not None]
                value = (sum(vals) if total else median(vals)) if vals else None
                direction = name.rsplit("_",1)[-1]
                limit = targets[name]
                passed = None
                if len(vals)==len(group):
                    passed = value>=limit if direction=="min" else value<=limit
                return dict(job=job,scenario=case,control="span",measure=metric,valid=len(vals),
                            planned=len(group),statistic="sum" if total else "median_ratio",
                            value=value,direction=direction,threshold=limit,passed=passed)
            def ratios(metric):
                return [1+r[metric]/100 if r[metric] is not None else None for r in group]
            if case=="multi_eos":
                yield test("multi_eos_history_miss_max","history_miss",ratios("history_miss_pct"))
            elif case=="tool_wait":
                yield test("tool_wait_speed_min","output_tokens_s",ratios("output_tokens_s_pct"))
            else:
                yield test("mixed_speed_min","output_tokens_s",ratios("output_tokens_s_pct"))
                for key, size in (("short","64"),("medium","128"),("all","all")):
                    metric = "ready_latency_ms_"+size+"_p95"
                    values = [latency[job,case,r["repeat"],"wave"][metric] /
                              latency[job,case,r["repeat"],"span"][metric] for r in group]
                    yield test("mixed_"+key+"_p95_max",metric,values)
                yield test("mixed_preemptions_max","preemptions",
                           [r["new_preemptions"] for r in group],total=True)


def build(rows, out, source, design="refinement"):
    validate_design(rows, design)
    pairs = pair(rows)
    require(all(p["comparable"] or p["reason"] == "natural" for p in pairs),
            "fixed workload changed")
    summary = list(conditions(rows))
    csv_file(out/"windows.csv", rows)
    csv_file(out/"conditions.csv", summary)
    csv_file(out/"pairs.csv", pairs)
    csv_file(out/"aggregate.csv", list(aggregate(pairs)))
    csv_file(out/"termination.csv", list(termination(source, rows)))
    csv_file(out/"history-cost.csv", list(history_cost(source, rows)))
    if design=="release":
        latencies = list(wave_latency(rows,source))
        csv_file(out/"latency.csv",latencies)
        csv_file(out/"targets.csv",list(wave_goals(pairs,latencies)))
    else:
        csv_file(out/"targets.csv", list(goals(pairs)))
    second = "span" if design=="release" else "affinity"
    (out/"tables.md").write_text(tables(summary, pairs, extra=True, second=second),
                                 encoding="utf-8", newline="\n")


def archive(source, publish=None, decode=False, design="refinement"):
    require(json.loads((source/"protocol.json").read_bytes()) == protocol(design), "changed protocol")
    rows = []
    for job in jobs(design):
        batch = audit(source/job["job"], write=bool(publish), tokenizer_check=decode)
        rows.extend(batch)
        print("Verified", job["job"], len(batch), flush=True)
    if publish:
        publish.mkdir(parents=True, exist_ok=False)
        for job in jobs(design):
            for path in files(source/job["job"]):
                dest = publish/path.relative_to(source)
                dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(path, dest)
        shutil.copyfile(source/"protocol.json", publish/"protocol.json")
        build(rows, publish, publish, design)
        (publish/"checksums.sha256").write_text(checksums(publish), encoding="utf-8", newline="\n")
    else:
        require((source/"checksums.sha256").read_bytes() == checksums(source).encode(), "checksum")
        with tempfile.TemporaryDirectory() as tmp:
            build(rows, Path(tmp), source, design)
            for path in Path(tmp).iterdir():
                require(path.read_bytes() == (source/path.name).read_bytes(), "changed " + path.name)
    print("Windows, trajectories, calls, generated tokens:", len(rows),
          *(sum(r[k] for r in rows) for k in ("completed_trajectories", "requests", "output_tokens")))
    return rows
