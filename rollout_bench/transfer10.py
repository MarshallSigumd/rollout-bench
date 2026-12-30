"""Post hoc R10 version audit from sealed derived records only.

Run python -B -m rollout_bench.transfer10 to compare, or --publish for a new
archive. This script was written after the factor results had been read. It
cannot change any preregistered metric, policy, denominator or gate.
"""
from __future__ import annotations

import argparse
from collections import Counter
import csv
import gzip
from hashlib import sha256
import io
import json
from pathlib import Path

from .lock10 import OUT, FROZEN, encoded, publish, require, sha, verify


SRC = OUT / "factor"
DEST = OUT / "exploration"
PAIRS = (("depth", "coverage"), ("depth_time", "original"))
SOURCES = ("measured_people.csv", "comparisons.jsonl.gz", "events.jsonl.gz")


def load():
    verify("factor")
    inventory = {k:h for h, k in (line.split("  ", 1)
                 for line in (SRC/"sha256.txt").read_text("ascii").splitlines())}
    for name in SOURCES:
        require(sha(SRC/name) == inventory[name], "changed input " + name)
    with (SRC/"measured_people.csv").open(encoding="utf-8", newline="") as stream:
        groups = {(r["window"], int(r["seed"])):r["group"] for r in csv.DictReader(stream)}
    with gzip.open(SRC/"comparisons.jsonl.gz", "rb") as stream:
        contrasts = [x for x in map(json.loads, stream) if
                     (x["baseline"], x["variant"]) in PAIRS]
    require(len({(p["window"],p["baseline"]) for p in contrasts}) == len(contrasts) == 144 and
            all(p["error"] is None and len(p["identities"]) == 8 for p in contrasts),
            "incomplete two-factor coverage")
    windows = {x["window"] for x in contrasts if x["changed"]}
    ledgers = {}
    with gzip.open(SRC/"events.jsonl.gz", "rb") as stream:
        for line in stream:
            entry = json.loads(line)
            if entry["window"] in windows and entry["mode"] in {m for p in PAIRS for m in p}:
                k = entry["window"], entry["mode"]
                require(k not in ledgers, "duplicate ledger")
                ledgers[k] = entry
    return groups, contrasts, ledgers


class Ledger:
    def __init__(self, raw, comparison):
        require(raw["salt_sha256"] == comparison["salt_sha256"] and
                raw["group"] == comparison["group"] == 0 and
                raw["window"] == comparison["window"], "foreign version")
        self.entries = {x["seed"]:x for x in raw["lookups"]}
        self.published = {(s,g): (r["seed"],r["at"],depth,key) for r in raw["completions"]
                          for s,g,depth,key in r["full"]}
        self.evicted = {tuple(p):r["at"] for r in raw["allocations"]
                        for p in r["victims"] if p[1]}
        self.ranking = max((r for r in raw["releases"] if
                            r["at"] < comparison["first_victims"]["at"]), key=lambda r:r["at"])
        self.scores = {s:(c,d,t) for s,c,d,t in self.ranking["scores"]}

    def lookup(self, person):
        x = self.entries[person["seed"]]
        require(x["at"] == person["lookup"], "return changed")
        for d, (s,g,before,after) in enumerate(x["touched"]):
            require(self.published[s,g][2:] == (d,x["path"][d]) and after == before+1 and
                    [s,g] == x["copies"][d][0], "broken prefix, alias or touch")
        return [tuple(y[:2]) for y in x["touched"]]


def validate_five(kept, lost, person, start, stop, c):
    live = kept.lookup(person)
    miss = lost.lookup(person)
    require((len(live), len(miss)) == (stop, start) and stop-start == 5, "unexpected hit lengths")
    require(not lost.entries[person["seed"]]["copies"][start], "other copy at first gap")
    versions = []
    for d in range(start, stop):
        p = live[d]
        score = kept.scores[p[0]]
        require(score == lost.scores[p[0]] and score[:2] == (c, d), "coverage or depth")
        w, full, depth, key = kept.published[p]
        require(kept.published[p] == lost.published[p] and depth == d and
                full < kept.ranking["at"] == lost.ranking["at"] < lost.evicted[p] <
                person["lookup"] and (p not in kept.evicted or kept.evicted[p] > person["lookup"]),
                "invalid lifetime")
        versions.append(dict(slot=p[0], generation=p[1], writer=w, published=full,
                             depth=d, key=key, coverage=c, lost_at=lost.evicted[p]))
    return versions


def audit(x, groups, ledgers):
    window = x["window"]
    people = x["identities"]
    positive = [p for p in people if p["saved"] > 0]
    negative = [p for p in people if p["saved"] < 0]
    require(len(positive) == len(negative) == 1 and x["G"] == x["C"] == 80 and
            positive[0]["strict"] and negative[0]["strict"], "unequal or unlinked transfers")
    winner, harmed = positive[0], negative[0]
    partners = [p for p in people if p is not winner and
                groups[window, p["seed"]] == groups[window, winner["seed"]]]
    require(len(partners) == 1, "same-topic identity")
    mate = partners[0]
    require(mate["lookup"] > winner["lookup"] and
            mate["before_hits"] == mate["after_hits"] == 30, "mate timing or reuse")
    left, right = (Ledger(ledgers[window, x[k]], x) for k in ("baseline", "variant"))
    gain = validate_five(right, left, winner, 25, 30, 2)
    cost = validate_five(left, right, harmed, harmed["after_hits"], harmed["before_hits"], 1)
    old = right.lookup(winner)[25:30]
    renewed = left.lookup(mate)[25:30]
    require(old == right.lookup(mate)[25:30] and len(renewed) == 5,
            "mismatched retained versions")
    republished = []
    for p, prev in zip(renewed, old):
        seed, at, d, key = left.published[p]
        require(seed == winner["seed"] and (d, key) == right.published[prev][2:] and
                at[0] == winner["lookup"][0] and p != prev,
                "the first return did not republish the same logical depth")
        republished.append(dict(slot=p[0], generation=p[1], writer=seed,
                                published=at, depth=d, key=key))
    row = dict(index=x["index"], window=window, source=x["source"], condition=x["condition"],
               baseline=x["baseline"], variant=x["variant"], first_queue=x["first_queue"]["at"],
               ranked_at=left.ranking["at"], first_victims=x["first_victims"]["at"],
               gain_id=winner["identity"], gain_at=winner["lookup"], gain_hits=[25, 30],
               harmed_id=harmed["identity"], harmed_at=harmed["lookup"],
               harmed_hits=[harmed["before_hits"], harmed["after_hits"]],
               mate_id=mate["identity"], mate_at=mate["lookup"], mate_hits=[30,30],
               lag_steps=mate["lookup"][0]-winner["lookup"][0],
               G=x["G"], C=x["C"], net=x["net"])
    return row, dict(**row, group=x["group"], salt_sha256=x["salt_sha256"],
                     coverage_two_kept=gain, coverage_one_lost=cost,
                     without_coverage_mate_touched=republished)


def build():
    groups, comparisons, ledgers = load()
    report, details = [], []
    for x in comparisons:
        if x["changed"]:
            row, proof = audit(x, groups, ledgers)
            report.append(row)
            details.append(proof)
    first, second = ([r for r in report if r["baseline"] == m] for m in ("depth", "depth_time"))
    def fixed(rows):
        return [{k:r[k] for k in ("window", "gain_id", "harmed_id", "mate_id", "gain_hits",
                                  "harmed_hits", "mate_hits", "lag_steps")} for r in rows]
    require(first and fixed(first) == fixed(second), "timing affected coverage transfers")
    status = dict(scope="post hoc diagnostic, reads R10 factor outputs only",
                  registered_endpoint=False, new_trials=0, new_model_calls=0,
                  pairs_checked=len(comparisons), distinct_windows=len(comparisons)//2,
                  pair_rows=len(report), distinct_transfers=len(first),
                  by_condition=Counter(r["condition"] for r in first),
                  by_source=Counter(r["source"] for r in first),
                  lag_steps=Counter(str(r["lag_steps"]) for r in first),
                  harmed_start=Counter(str(r["harmed_hits"][0]) for r in first),
                  same_topic_republished_five=len(first),
                  code=sha(Path(__file__)), frozen_factor=sha(FROZEN/"factor.json"),
                  inputs={name:sha(SRC/name) for name in (*SOURCES, "sha256.txt")})
    fp = io.StringIO(newline="")
    writer = csv.DictWriter(fp, list(report[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(report)
    files = {"cases.csv":fp.getvalue().encode(), "events.json":encoded(details),
             "summary.json":encoded(status)}
    files["sha256.txt"] = "".join(sha256(data).hexdigest()+"  "+name+"\n"
                                    for name,data in sorted(files.items())).encode("ascii")
    return files


def main():
    parser = argparse.ArgumentParser(description="Check R10's post hoc transfer records")
    parser.add_argument("--publish", action="store_true", help="create a new archive only")
    args = parser.parse_args()
    files = build()
    if args.publish:
        require(not any((DEST/k).exists() for k in files), "already published")
        for name, data in files.items():
            publish(DEST/name, data)
    else:
        for name, data in files.items():
            require((DEST/name).read_bytes() == data, "post hoc check failed: " + name)
    print(files["summary.json"].decode())


if __name__ == "__main__":
    main()
