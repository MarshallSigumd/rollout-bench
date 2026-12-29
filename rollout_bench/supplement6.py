"""Separate round-six experiment on admission and free-block reclamation.

Freeze with --freeze CONFIG ROOT, continue with run ROOT, then use
--publish ROOT [--out ARCHIVE] or --check [--out ARCHIVE] to replay.
These tests never enter the main campaign or its acceptance criteria.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import json
from math import isfinite
from pathlib import Path
from statistics import median

from . import engine6, protection6, study6
from .analysis5 import SPEED, split, summary
from .archive5 import add, table
from .bench import json_file
from .evidence6 import Evidence
from .round3_audit import require
from .runner import percentile
from .study3 import ROOT, digest
from .study5 import sha
from .tables6 import uncertainty

PHASE = "supplement"
CONFIG = ROOT / "configs/round6_supplement.json"
PUBLIC = ROOT / "experiments/round6-supplement"
ARMS = ("affinity", "tide", "queue6", "keep_queue6", "root6", "keep_root6")
CASES = ("multi_eos", "long_tool")
REPEATS = range(166, 172)
COMPARISONS = ([(arm, "affinity") for arm in ARMS[1:]] +
               [("keep_root6", ref) for ref in ("root6", "keep_queue6", "tide", "queue6")] +
               [("root6", "queue6"), ("keep_queue6", "queue6")])
METRICS = ("first_p95", "first_queue_p95", "second_p95", "second_queue_p95",
           "last_first_issue_ms", "last_return_issue_ms", "first_no_inflight_ms",
           "history_miss", "history_refill_tokens", "block_replaced_miss_tokens",
           "block_resident_miss_tokens", "block_tail_miss_tokens", "kv_active_blocks_peak",
           "steps", "prefill", "scheduler_preemptions", "rescheduled_tokens",
           "length", "stop_at_cap", "output_tokens", "moved", "order_changed", "head_changed")


def inputs():
    files = ("roots6.py", "supplement6.py")
    return {**protection6.inputs(), **{f: sha(ROOT / "rollout_bench" / f) for f in files}}


def freeze(cfg, root):
    from . import roots6
    design = json.loads(cfg.read_bytes())
    require(design == json.loads(CONFIG.read_bytes()) and design["phase"] == PHASE
            and design["controls"]["root_displacement_blocks"] == roots6.DISPLACEMENT,
            "wrong supplemental protocol")
    study6.freeze(cfg, root / "frozen")
    path = root / "frozen/protocol.json"
    protocol = json.loads(path.read_bytes())
    protocol["jobs"] = roots6.schedule(protocol["design"])
    protocol["guard_sources"] = inputs()
    json_file(path, protocol)
    print("SUPPLEMENT FROZEN", digest(protocol), flush=True)


def run(root):
    from . import roots6
    from .audit6 import frozen
    protocol, plans = frozen(root, PHASE)
    jobs = protocol["jobs"]
    names = protocol["design"].get("sequence", list(jobs))
    require(set(names) == jobs.keys() and len(names) == len(jobs) == len(REPEATS),
            "invalid supplemental launches")

    # The server assigns a private directory to each launch. As in protection6,
    # switch only between fully drained windows, before the first new salt.
    switch = None

    @contextmanager
    def controlled(*args):
        nonlocal switch
        with protection6.server(*args) as conn:
            switch = conn[2].with_name("protect")
            yield conn

    def policy(arm, *args):
        if arm.startswith("keep_"):
            switch.touch()
        else:
            switch.unlink(missing_ok=True)
        return roots6.factory(arm, *args)

    original = engine6.server
    try:
        engine6.server = controlled
        for name in names:
            job, dest = jobs[name], root / name
            offset, attempt, done = study6.remaining(job, dest)
            if done:
                print("VERIFIED", name, flush=True)
                continue
            tests = [r for group in job["groups"][offset:] for r in group]
            model = job["model"]
            engine6.launch(protocol, plans[model], job, dest / f"attempt-{attempt:03d}",
                           engine6.bracket(model, tests), policy)
    finally:
        engine6.server = original


class RootEvidence(Evidence):
    def add(self, row, raw, case, plan, meta):
        super().add(row, raw, case, plan, meta)
        label = {k: row[k] for k in ("launch", "attempt", "window", "scenario",
                                     "strategy", "repeat", "flag", "pool")}
        for index, event in enumerate(raw["trace"]["decisions"]):
            d, i = event["detail"], event["index"]
            if "root_blocks" not in d:
                continue
            # A soft price may be ignored at drain. Full active charges cannot be.
            price, full = d.get("estimate"), d.get("full")
            unused = d["dormant_roots"][i] if i is not None else None
            discount = d.get("root_discount", 0)
            turn = event["ready"][i][1] if i is not None else None
            require(i is None or (full <= row["pool"] and price == full+unused-discount
                    and (not discount or (turn == 2 and d["fresh"]))
                    and (price <= row["pool"] or (d["drain"] and not event["active"]))),
                    "invalid root charge")
            crosses = bool(discount and not d["drain"] and price <= row["pool"] < price+discount)
            self.data["roots.csv"].append(dict(label, decision=index, at_s=event["at"],
                active=len(event["active"]), ready=len(event["ready"]), sleeping=len(event["sleeping"]),
                turn=turn, reason=d["reason"], fresh=d["fresh"], root_blocks=d["root_blocks"],
                dormant=unused, full=full, estimate=price, discount=discount,
                crosses_pool=int(crosses), drain=d["drain"]))


def timings(tests, calls):
    by = split(calls, ["launch", "window", "turn"])
    for r in tests:
        first, second = (by[r["launch"], r["window"], turn] for turn in (1, 2))
        require(len(first) == len(second) == 8 and
                {x["trajectory"] for x in first} == {x["trajectory"] for x in second},
                "incomplete two-turn timing")
        r.update(last_first_issue_ms=1000*max(x["start_s"] for x in first),
                 last_return_issue_ms=1000*max(x["start_s"] for x in second),
                 second_queue_p95=percentile([x["client_queue_ms"] for x in second], .95))


def _stats(values, prefix=""):
    result = dict(median=median(values) if values and None not in values else None,
                  **uncertainty(values))
    return {prefix+k: v for k, v in result.items()}


def comparisons(tests):
    """Pair entire six-arm groups. Keep undefined ratios and all flagged runs."""
    groups = split(tests, ["scenario", "repeat"])
    require(set(groups) == {(case, k) for case in CASES for k in REPEATS},
            "incomplete supplemental matrix")
    pairs, effects, interactions = [], [], []
    for (case, repeat), rows in sorted(groups.items()):
        arms = {r["strategy"]: r for r in rows}
        require(set(arms) == set(ARMS) and len(rows) == len(ARMS),
                "missing or duplicate supplemental arm")
        fixed = case == "long_tool"
        for k in ("launch", "attempt", "plan_hash", "flag") + (("input_tokens",) if fixed else ()):
            require(len({r[k] for r in rows}) == 1, "unmatched supplemental group: "+k)
        for arm, r in arms.items():
            require(r["phase"] == PHASE and r["role"] == "test" and r["fixed"] == fixed
                    and r["guarded"] == arm.startswith("keep_") and (r["guarded"] or not r["moved"])
                    and r["requests"] == r["successful_requests"] == r["planned_requests"] == 16
                    and r["planned_trajectories"] == r["completed_trajectories"] == 8
                    and r["output_tokens"] <= r["budget_tokens"] == 2048
                    and r["length"]+r["stop_at_cap"] <= r["requests"]
                    and (not fixed or (r["length"] == 16 and r["output_tokens"] == 2048)),
                    "supplemental assignment or work mismatch")
        meta = dict(scenario=case, repeat=repeat, fixed=fixed, launch=rows[0]["launch"],
                    attempt=rows[0]["attempt"], flagged=rows[0]["flag"])
        for metric in METRICS + ((SPEED,) if fixed else ()):
            require(all(isfinite(v[metric]) for v in rows), "nonfinite metric: "+metric)
            # Paired difference of differences in the original metric's units.
            delta = {name: arms["keep_"+name][metric]-arms[name][metric]
                     for name in ("root6", "queue6")}
            interactions.append(dict(meta, metric=metric, **delta,
                                     interaction=delta["root6"]-delta["queue6"]))
            for name, ref in COMPARISONS:
                a, b = arms[name], arms[ref]
                x, y = a[metric], b[metric]
                ratio = x/y if y else None
                adjusted = None
                if metric == SPEED and a["ref_speed"] and b["ref_speed"]:
                    adjusted = ratio*b["ref_speed"]/a["ref_speed"]
                pairs.append(dict(meta, strategy=name, reference=ref, metric=metric,
                                  candidate=x, control=y, delta=x-y, ratio=ratio,
                                  adjusted_ratio=adjusted, candidate_first=a["position"] < b["position"]))
    for (case, name, ref, metric), g in split(pairs, ["scenario","strategy","reference","metric"]).items():
        clean = [r["ratio"] for r in g if not r["flagged"]]
        adj = [r["adjusted_ratio"] for r in g if r["adjusted_ratio"] is not None]
        x, y = ([r[k] for r in g] for k in ("candidate", "control"))
        stats = _stats([r["ratio"] for r in g])
        point = stats.pop("median")
        effects.append(dict(scenario=case, strategy=name, reference=ref, metric=metric,
                            n=len(g), flagged=len(g)-len(clean), clean_n=len(clean), adjusted_n=len(adj),
                            candidate_median=median(x), reference_median=median(y),
                            candidate_sum=sum(x), reference_sum=sum(y),
                            paired_median=point, **stats,
                            **_stats(clean, "clean_"), **_stats(adj, "adjusted_")))
    return {"pairs.csv": pairs, "effects.csv": effects, "interactions.csv": interactions}


def targets(effects):
    """Report the four exploratory checks independently of the 39 formal gates."""
    cfg = json.loads(CONFIG.read_bytes())["controls"]
    limits = {("multi_eos", k): v for k, v in cfg["natural_upper_ratios"].items()}
    limits["long_tool", SPEED] = cfg["fixed_min_speed"]
    checks = []
    for r in effects:
        key = (r["scenario"], r["metric"])
        if r["strategy"] != "keep_root6" or r["reference"] != "affinity" or key not in limits:
            continue
        limit, higher = limits[key], r["metric"] == SPEED
        value, bound = r["paired_median"], r["low" if higher else "high"]
        passed = value is not None and (value >= limit if higher else value <= limit)
        stable = None if bound is None else passed and (bound >= limit if higher else bound <= limit)
        checks.append(dict(r, relation=">=" if higher else "<=", threshold=limit,
                           passed=passed, stable=stable))
    require(len(checks) == len(limits) == 4, "missing exploratory criterion")
    return checks


def collect(source, out):
    """Copy only this experiment's captures and optional host telemetry."""
    for name in ("protocol.json", "qwen.json.gz"):
        add(out/"frozen"/name, (source/"frozen"/name).read_bytes())
    for attempt in sorted(source.glob("roots-??/attempt-*")):
        for p in sorted(attempt.rglob("*")):
            if p.is_file() and (p.name in {"manifest.json", "interrupted.json", "finished.json"}
                                or (p.parent.name == "raw" and p.name.endswith(".json.gz"))):
                add(out/p.relative_to(source), p.read_bytes())
    for p in source.glob("host*.csv"):
        if p.stem == "host" or p.stem[4:].isdigit():
            add(out/p.name, p.read_bytes())


def archive(out, *, source=None, decode=False):
    from .archive6 import checksum, restart_pairs, work
    from .audit6 import phase_rows
    from .device6 import host_windows
    check = source is None
    if check:
        checksum(out, True)
    else:
        require(source.resolve() != out.resolve(), "archive separately from the working data")
        collect(source, out)
    evidence, excluded, salts = RootEvidence(), [], set()
    rows, starts, failed = phase_rows(out, PHASE, salts, evidence, decode, excluded_rows=excluded)
    tests = [r for r in rows if r["role"] == "test"]
    artifacts = evidence.tables()
    timings(tests, artifacts["requests.csv"])
    artifacts.update(comparisons(tests))
    artifacts["targets.csv"] = targets(artifacts["effects.csv"])
    stats = summary(tests)
    for row in stats:
        if not row["fixed"]:
            row.pop(SPEED, None)
    artifacts.update({"summary.csv": stats, "launches.csv": starts, "work.csv": list(work(rows)),
                      "windows.csv": rows})
    if failed:
        artifacts["interruptions.csv"] = failed
    if excluded:
        artifacts["excluded.csv"] = excluded
        restarts = list(restart_pairs(excluded, rows))
        if restarts:
            artifacts["restart.csv"] = restarts
    if (out/"host.csv").is_file():
        artifacts["host_windows.csv"] = list(host_windows(out/"host.csv", rows+excluded))
    for row in rows+excluded:
        if not row["fixed"]:
            for key in (SPEED, "requests_s", "trajectories_s"):
                row.pop(key, None)
    for name, data in artifacts.items():
        table(out/name, data, check)
    if not check:
        checksum(out, False)
    print("Verified", len(tests), "supplemental tests,", len(rows)-len(tests),
          "references,", len(salts), "unique salts")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    mode = cli.add_mutually_exclusive_group()
    mode.add_argument("--freeze", type=Path, metavar="CONFIG")
    mode.add_argument("--publish", type=Path, metavar="ROOT")
    mode.add_argument("--check", action="store_true")
    cli.add_argument("--decode", action="store_true")
    cli.add_argument("--out", type=Path, metavar="ARCHIVE")
    cli.add_argument("args", nargs="*", metavar="ARG")
    a = cli.parse_args()
    if a.publish or a.check:
        if a.args:
            cli.error("use --out ARCHIVE for publication or verification")
        archive(a.out or PUBLIC, source=a.publish, decode=a.decode)
    elif a.out or a.decode:
        cli.error("--out and --decode require --publish or --check")
    elif a.freeze and len(a.args) == 1:
        freeze(a.freeze, Path(a.args[0]))
    elif not a.freeze and len(a.args) == 2 and a.args[0] == "run":
        run(Path(a.args[1]))
    else:
        cli.error("expected --freeze CONFIG ROOT, run ROOT, --publish ROOT or --check")


if __name__ == "__main__":
    main()
