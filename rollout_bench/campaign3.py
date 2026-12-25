"""Run or fully audit the predeclared third-round matrix, one GPU at a time."""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import tempfile
from collections import defaultdict
from datetime import datetime, timezone
from decimal import Decimal
from pathlib import Path
from statistics import fmean, median

from .bench import csv_file
from .feedback import judge
from .local import HOME, MODELS
from .round3_audit import rebuild, require
from .round3_view import build
from .runner import percentile
from .study3 import ROOT, digest, load, scenario

CONFIG = ROOT / "configs" / "round3_campaign.json"
CASES = ROOT / "configs" / "round3.json"
TABLES = ("pairs.csv", "aggregate.csv", "tables.md", "index.html", "diagnostics.csv")


def matrix():
    jobs = json.loads(CONFIG.read_text(encoding="utf-8"))["runs"]
    cases = json.loads(CASES.read_text(encoding="utf-8"))["cases"]
    require(len({j["id"] for j in jobs}) == len(jobs), "duplicate job")
    require(len({c["name"] for c in cases}) == len(cases), "duplicate case")
    for c in cases:
        scenario(c)
    for job in jobs:
        job["cases"] = [c for c in cases if c["name"] in job["only"]]
        require(0 < len(job["only"]) == len(job["cases"]) and
                job["repeats"] >= 1 and job["pool"] >= 128 and job["apc"] in ("on", "off")
                and job["model"] in MODELS, "invalid campaign entry")
    return jobs


def final_line_number(text):
    """Exploratory format audit, never a replacement for exact-match reward.

    Accept only one number in the last line. Avoid partially reading fractions,
    percentages and arithmetic expressions as a standalone answer.
    """
    if not text.strip():
        return None
    line = text.strip().splitlines()[-1]
    if any(op in line for op in ("/", "%", "^", "=", "frac", "sqrt", "times")):
        return None
    numbers = re.findall(r"[-+]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?", line)
    if len(numbers) == 1:
        return Decimal(numbers[0].replace(",", ""))
    return None


def diagnose(folder, rows):
    """Prequential length error and group completion. Never used for dispatch."""
    history = defaultdict(list)
    plans = load(folder/"plans.json.gz")
    answers = load(folder/"answers.json.gz")
    result = []
    for r in rows:
        raw = load(folder/"raw"/(r["window"]+".json.gz"))
        verdicts = [judge(answers[r["window"]][p["id"]]["text"], p["reference"])
                    for p in plans[r["scenario"]] if p["reference"] is not None]
        complete = defaultdict(list)
        calls = raw["requests"]
        relaxed = defaultdict(list)
        for p in plans[r["scenario"]]:
            if r["fixed"] or p["reference"] is None:
                continue
            end = next(c for c in calls if c["trajectory"] == p["id"] and c["turn"] == r["turns"])
            if end["finish_reason"] != "stop":
                continue
            number = final_line_number(answers[r["window"]][p["id"]]["text"])
            relaxed["stops"].append(p["id"])
            if number is not None:
                relaxed["parsed"].append(p["id"])
                if number == Decimal(p["reference"].replace(",", "")):
                    relaxed["equal"].append(p["id"])
        for c in calls:
            complete[c["group"]].append(c["end_s"]*1000)
        done = [max(t) for t in complete.values()]
        spreads = [max(t)-min(t) for t in complete.values()]
        predicted, actual, underestimate, overshoot = [], [], [], []
        for c in calls:
            # Previous repetitions only: do not learn from siblings or the
            # outcome of any other policy on this repetition. Caps are fixed.
            key = r["scenario"], r["strategy"], c["turn"], c["budget"]
            if history[key] and not r["fixed"]:
                guess = median(history[key])
                predicted.append(guess)
                actual.append(c["output_tokens"])
                underestimate.append(max(0, c["output_tokens"]-guess))
                overshoot.append(max(0, guess-c["output_tokens"]))
        for c in calls:
            key = r["scenario"], r["strategy"], c["turn"], c["budget"]
            history[key].append(c["output_tokens"])
        result.append(dict(
            run=folder.name, window=r["window"], scenario=r["scenario"], strategy=r["strategy"],
            repeat=r["repeat"], group_done_p50_ms=median(done), group_done_p95_ms=percentile(done, .95),
            group_spread_mean_ms=fmean(spreads), group_spread_max_ms=max(spreads),
            max_client_wait_ms=max(c["client_queue_ms"] for c in calls),
            cap_mae=r["cap_mae"], predictions=len(actual),
            historical_mae=fmean(abs(x-y) for x,y in zip(predicted,actual)) if actual else None,
            historical_under=sum(v > 0 for v in underestimate) if actual else None,
            historical_under_tokens=sum(underestimate) if actual else None,
            historical_over_tokens=sum(overshoot) if actual else None,
            unused_blocks_mean=r["pool"]-r["actual_mean"],
            reservation_gap_mean=r["reserved_mean"]-r["actual_mean"],
            memory_stall_fraction=r["memory_stall_fraction"],
            gradable_count=len(verdicts)-verdicts.count("format") if verdicts else None,
            final_correct=verdicts.count("correct") if verdicts else None,
            final_wrong=verdicts.count("incorrect") if verdicts else None,
            final_format_errors=verdicts.count("format") if verdicts else None,
            final_natural_stops=len(relaxed["stops"]) if not r["fixed"] else None,
            one_number_on_last_line=len(relaxed["parsed"]) if not r["fixed"] else None,
            one_number_matches_reference=len(relaxed["equal"]) if not r["fixed"] else None,
            **{k: r.get(k) for k in ("sibling_yield", "first_shareable_tokens",
                                      "sibling_possible_tokens", "sibling_hit_tokens",
                                      "informative_groups", "first_reward_mean", "reward_mean",
                                      "corrected_count", "regressed_count", "first_format_errors")}))
    return result


def assemble(root, jobs, out, decode=False):
    sources, diagnostics, totals = [], [], [0]*3
    namespaces, matched = set(), {}
    for job in jobs:
        folder = root / job["id"]
        meta = json.loads((folder/"manifest.json").read_bytes())
        require(all(job[k] == meta[k] for k in ("cases", "model", "repeats", "pool", "apc"))
                and meta["seed"] == 42 and meta["temperature"] == .8 and meta["top_p"] == .95
                and meta["warmups"] == 4 and meta["max_context"] == 2048 and
                meta["packages"]["vllm"] == "0.12.0", "campaign differs from manifest")
        model_dir = HOME/"models"/meta["service_model"] if decode else None
        size = rebuild(folder, model_dir=model_dir)
        totals = [a+b for a,b in zip(totals,size)]
        print("Verified", job["id"], size, flush=True)
        plans = load(folder/"plans.json.gz")
        for name, plan in plans.items():
            if name in ("four", "random", "grouped", "four_repeat", "grouped_repeat"):
                key = (job["model"], "matched")
                h = digest(sorted(plan, key=lambda item: item["id"]))
                require(matched.setdefault(key, h) == h, "changed tasks in ordering controls")
            if name in ("four", "grouped", "four_repeat", "grouped_repeat"):
                key = (job["model"], name.removesuffix("_repeat"))
                h = digest(plan)
                require(matched.setdefault(key, h) == h, "control order or prompts changed")
        rows = json.loads((folder/"summary.json").read_bytes())
        for r in rows:
            require(r["cache_salt"] not in namespaces, "reused namespace across jobs")
            namespaces.add(r["cache_salt"])
        diagnostics.extend(diagnose(folder, rows))
        sources.append(folder)
    out.mkdir(parents=True, exist_ok=True)
    csv_file(out/"diagnostics.csv", diagnostics)
    pairs, cases = build(sources, out)
    print(f"{len(pairs)} quartets, {len(cases)} conditions, {totals[0]} windows, "
          f"{totals[1]} requests, {totals[2]} output tokens", flush=True)
    return totals


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check", type=Path, help="offline verification of an existing campaign")
    cli.add_argument("--decode", action="store_true", help="also re-tokenize using local models")
    cli.add_argument("--jobs", nargs="+", help="subset of ids in configs/round3_campaign.json")
    cli.add_argument("--out", type=Path, default=Path("results"), help="parent for a fresh run")
    args = cli.parse_args()
    jobs = [j for j in matrix() if not args.jobs or j["id"] in args.jobs]
    if not jobs or args.jobs and len(jobs) != len(args.jobs):
        cli.error("unknown or duplicate job")
    if args.check:
        with tempfile.TemporaryDirectory() as tmp:
            assemble(args.check, jobs, Path(tmp), args.decode)
            for name in TABLES:
                require((Path(tmp)/name).read_bytes() == (args.check/name).read_bytes(),
                        "published file differs: "+name)
        print("Archive and tables verified.")
        return
    args.out.mkdir(parents=True, exist_ok=True)
    prefix = datetime.now(timezone.utc).strftime("round3-%Y%m%dT%H%M%SZ-")
    root = Path(tempfile.mkdtemp(prefix=prefix, dir=args.out))
    print("Fresh campaign", root, flush=True)
    for j in jobs:
        subprocess.run([sys.executable, "-m", "rollout_bench.study3",
                        "--model", j["model"], "--pool", str(j["pool"]), "--apc", j["apc"],
                        "--repeat", str(j["repeats"]), "--out", str(root/j["id"]),
                        "--only", *j["only"]], check=True)
    assemble(root, jobs, root, args.decode)
    print("Report:", root/"index.html")


if __name__ == "__main__":
    main()
