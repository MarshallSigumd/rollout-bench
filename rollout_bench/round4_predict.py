"""Forward-only length reservation stress test on immutable Round 3 captures.

No scheduler or service is started here. Actual output lengths are only used
as labels, or by the explicitly retrospective full-overlap limit calculation.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
from collections import defaultdict
from pathlib import Path

from .admission import Admission
from .decision_check import check_decisions
from .round3_audit import joined, realized_plan, require, verify_plan
from .round3_stats import read_records
from .study3 import digest, load

ROOT = Path(__file__).resolve().parents[1] / "experiments"
CORE = ("four", "random", "grouped", "fanout")
POLICIES = ("kv", "span", "affinity")
METHODS = ("cap", "p50", "p75", "p90", "p95")


def _inputs(folder):
    meta = json.loads((folder / "manifest.json").read_bytes())
    plans = load(folder / "plans.json.gz")
    require(meta["plans_hash"] == digest(plans), "historical input hash")
    flags = meta["flags"]
    require(flags[flags.index("--block-size")+1] == "16", "historical block size")
    return meta, plans


def check_core(meta, case, plan, root=ROOT / "round3"):
    """Check one model's old task. Pool and APC may differ for controls."""
    name = case["name"]
    require(name in CORE and meta["model"] in ("qwen", "smol"), "unsupported control")
    old, plans = _inputs(Path(root) / (meta["model"] + "-core"))
    for key in ("model", "model_revision", "seed", "temperature", "top_p"):
        require(meta[key] == old[key], "control " + key)
    prior = next(c for c in old["cases"] if c["name"] == name)
    for key, value in prior.items():
        if key != "description":
            require(value == case[key], "control " + key)
    verify_plan(case, plan, meta["seed"])
    require(digest(plan) == digest(plans[name]), "control IDs, seed or budget changed")
    return digest(plan)


def fingerprints(root):
    for model in ("qwen", "smol"):
        meta, plans = _inputs(root / (model + "-core"))
        cases = {c["name"]: c for c in meta["cases"]}
        for name in CORE:
            plan, case = plans[name], cases[name]
            h = check_core(meta, case, plan, root)
            yield dict(model=model, revision=meta["model_revision"], scenario=name,
                       seed=meta["seed"], temperature=meta["temperature"], top_p=meta["top_p"],
                       pool=meta["pool"], block_size=16, apc=meta["apc"],
                       concurrency=case["concurrency"], fixed=case["fixed"], calls=len(plan),
                       input_tokens=sum(len(p["prompt_ids"]) for p in plan),
                       output_budget=sum(sum(p["budgets"]) for p in plan), plan_hash=h)


def forecast(history, cap, method):
    """Linear empirical quantile (n - 1) p, rounded up to whole tokens."""
    if method not in METHODS or type(cap) is not int or cap <= 0:
        raise ValueError("Unknown method or invalid cap")
    if method == "cap" or not history:
        return cap
    ordered = sorted(history)
    if any(type(v) is not int or not 0 < v <= cap for v in ordered):
        raise ValueError("Invalid history")
    i, part = divmod((len(ordered) - 1) * int(method[1:]), 100)
    delta = ordered[i + 1] - ordered[i] if part else 0
    return ordered[i] + (part * delta + 99) // 100


def blocks(prompt, output):
    # Last sampled ID does not require another forward pass.
    return (prompt + output + 14) // 16


def _shortages(steps, estimates):
    """Use free *after* the crossing allocation, not after the window drains."""
    shortages = {}
    for step in steps:
        for seed, start, n in step["tasks"]:
            if start + n > 16 * estimates[seed]:
                shortages.setdefault(seed, (step["step"], step["free"]))
    return shortages


def _queues(raw, plan):
    """Rebuild exactly the ready candidates at each recorded deferral.

    One or two turns. Resolve tool wake-ups by deadline order plus the
    captured ready count, as in decision_check. Do not consider sleeping
    replies, next turns of in-flight tasks, or already admitted requests.
    """
    calls = {(r["trajectory"], r["turn"]): r for r in raw["requests"]}
    first = [p["id"] for p in plan]
    issued = {}
    for d in raw["trace"]["decisions"]:
        if d["chosen"] is not None:
            issued[d["chosen"]] = d["turn"]
            continue
        active = [calls[tr, issued[tr]]["seed"] for tr in d["active"]]
        untouched = [tr for tr in first if tr not in issued]
        # Same tool delay for every trajectory, therefore the order by
        # completion time is identical to the deadline order.
        completed = sorted((calls[tr, 1]["end_s"], tr) for tr, t in issued.items()
                           if t == 1 and tr not in d["active"] and (tr, 2) in calls)
        woke = d["waiting"] - len(untouched)
        require(0 <= woke <= len(completed) and active, "wake count")
        candidates = [calls[tr, 2]["seed"] for _, tr in completed[:woke]]
        candidates.extend(calls[tr, 1]["seed"] for tr in untouched)
        yield d["ns"] - d["cost_ns"], active, candidates


def _decisions(raw, plan, steps, prompts, pool, costs, common):
    """One possible extra admission per unchanged logged decision, no rollout."""
    prefix = Admission(pool, 16, True)
    cursor = 0
    observed = defaultdict(int)
    for i, (when, active, waiting) in enumerate(_queues(raw, plan), 1):
        # Grant the predictor knowledge of blocks already scheduled, never
        # of future growth. Renew to at least the last observed block.
        while cursor < len(steps) and steps[cursor]["ns"] < when:
            for seed, start, n in steps[cursor]["tasks"]:
                observed[seed] = (start + n + 15) // 16
            cursor += 1
        tree = {}
        shared = sum(prefix._shared(tree, prompts[s], True) for s in active)
        hits = {s: prefix._shared(tree, prompts[s], False) for s in waiting}
        usage = {}
        for method, sizes in costs.items():
            live = sum(max(sizes[s], observed[s]) for s in active) - shared
            usage[method] = {s: live + sizes[s] - hits[s] for s in waiting}
        require(min(usage["cap"].values()) > pool, "full budget candidate fits")
        for method, options in usage.items():
            # One deterministic best-fit probe. Ties follow stable order.
            pick = min(options, key=options.get)
            yield dict(**common, decision=i, active=len(active), waiting=len(waiting),
                       method=method, pool=pool, predicted_min=options[pick], seed=pick,
                       fits=int(options[pick] <= pool),
                       overlap_blocks=usage["actual"][pick],
                       conflict=int(options[pick] <= pool < usage["actual"][pick]))


def _replay(meta, case, plan, folder, arm, hashes):
    history = defaultdict(list)
    for rep in (1, 2):
        window = f"{rep:02d}-{case['name']}-{arm}"
        path = folder / "raw" / (window + ".json.gz")
        require(hashlib.sha256(path.read_bytes()).hexdigest() == hashes[window], "raw hash")
        raw = load(path)
        require(raw["window"] == window and raw["plan_hash"] == digest(plan), "arm or plan")
        steps, done = read_records(raw["steps"].encode())
        require(steps[0]["usable"] == meta["pool"] and not any(r["preemptions"] for r in done),
                "pool or preemptions")
        observed_plan = realized_plan(raw, plan) if case["kind"] == "feedback" else plan
        check_decisions(observed_plan, case, rep, arm, meta["pool"], meta["apc"], raw)
        prompts, _ = joined(raw, case, observed_plan, done)
        if rep == 1:
            for r in raw["requests"]:
                history[r["turn"], r["budget"]].append(r["output_tokens"])
    common = dict(batch=folder.name, model=meta["model"], scenario=case["name"],
                  arm=arm, repeat=2)
    calls = raw["requests"]
    sizes = {"actual": {r["seed"]: blocks(r["input_tokens"], r["output_tokens"]) for r in calls}}
    errors = []
    for method in METHODS:
        preds = {r["seed"]: forecast(history[r["turn"], r["budget"]], r["budget"], method)
                 for r in calls}
        sizes[method] = {s: blocks(len(prompts[s]), v) for s, v in preds.items()}
        under = _shortages(steps, sizes[method])
        for r in calls:
            s = r["seed"]
            shortage = max(0, sizes["actual"][s] - sizes[method][s])
            require((s in under) == bool(shortage), "physical crossing disagrees with length")
            crossing, free = under.get(s, ("", ""))
            errors.append(dict(**common, method=method, seed=s, turn=r["turn"],
                               history_n=len(history[r["turn"], r["budget"]]),
                               prompt=r["input_tokens"], budget=r["budget"], estimate=preds[s],
                               output=r["output_tokens"], error=abs(preds[s]-r["output_tokens"]),
                               under_tokens=max(0, r["output_tokens"]-preds[s]),
                               released_blocks=sizes["cap"][s]-sizes[method][s],
                               missing_blocks=shortage, crossing_step=crossing,
                               free_after=free))
    decisions = list(_decisions(raw, plan, steps, prompts, meta["pool"], sizes, common))
    require(len(decisions) == len(sizes)*raw["policy"]["admission_deferrals"],
            "missing deferral records")
    return errors, decisions


def tables(root=ROOT / "round3"):
    rows, probes = [], []
    for folder in sorted(p.parent for p in root.glob("*/manifest.json")):
        meta, plans = _inputs(folder)
        hashes = {s["window"]: s["raw_sha256"]
                  for s in json.loads((folder / "summary.json").read_bytes())}
        for case in meta["cases"]:
            if case["fixed"]:
                continue
            require(meta["repeats"] == 2 and meta["apc"] == "on", "invalid history split")
            plan = plans[case["name"]]
            verify_plan(case, plan, meta["seed"])
            for arm in POLICIES:
                errors, decisions = _replay(meta, case, plan, folder, arm, hashes)
                rows.extend(errors)
                probes.extend(decisions)
    summary, margins = [], []
    for m in METHODS + ("actual",):
        a = [r for r in rows if r["method"] == m]
        b = [r for r in probes if r["method"] == m]
        free = [r["free_after"] for r in a if r["missing_blocks"]]
        errors = dict(calls=len(a),
                      mae=round(sum(r["error"] for r in a)/len(a), 3) if a else "",
                      underestimated=sum(r["under_tokens"] > 0 for r in a),
                      under_tokens=sum(r["under_tokens"] for r in a),
                      released_blocks=sum(r["released_blocks"] for r in a),
                      short_calls=len(free), missing_blocks=sum(r["missing_blocks"] for r in a),
                      min_free_after=min(free, default=""))
        if m == "actual":
            errors = dict.fromkeys(errors, "")
        summary.append(dict(method=m, **errors, deferrals=len(b),
                            fits=sum(r["fits"] for r in b), conflicts=sum(r["conflict"] for r in b)))
        for extra in (0, 2, 4, 8, 12, 16):
            fits = [r for r in b if r["predicted_min"] + extra <= r["pool"]]
            deficits = [r["overlap_blocks"] - r["pool"] for r in fits if r["conflict"]]
            margins.append(dict(method=m, margin=extra, deferrals=len(b), fits=len(fits),
                                conflicts=len(deficits), peak_deficit=max(deficits, default=0)))
    return dict(core=list(fingerprints(root)), forecast=rows, deferrals=probes,
                margins=margins, summary=summary)


def encoded(rows):
    buf = io.StringIO(newline="")
    writer = csv.DictWriter(buf, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return buf.getvalue().encode()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=ROOT / "round3")
    parser.add_argument("--out", type=Path, default=ROOT / "round4-predict")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    result = tables(args.source)
    if not args.check:
        args.out.mkdir(parents=True, exist_ok=False)
    for key, values in result.items():
        target = args.out / (key + ".csv")
        data = encoded(values)
        if args.check:
            require(target.read_bytes() == data, f"changed {target.name}")
        else:
            target.write_bytes(data)
    print(encoded(result["summary"]).decode(), end="")


if __name__ == "__main__":
    main()
