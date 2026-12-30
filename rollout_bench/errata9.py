"""Recalculate the R8 erratum from archived captures and both reading tables.

python -B -m rollout_bench.errata9          # create missing R9 artifacts
python -B -m rollout_bench.errata9 --check  # verify without writing
"""
from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import io
import json
from collections import Counter
from statistics import median

from . import feedback8
from .archive5 import add, table
from .round3_audit import require
from .study3 import ROOT, digest, packed

R8 = ROOT/"experiments"/"round8"
DEST = R8.parent/"round9"/"errata"
LABELS = ("correct", "wrong", "ambiguous")


class Archive:
    def __init__(self):
        manifest = (R8/"sha256.txt").read_text(encoding="utf-8-sig").splitlines()
        self.hashes = {path: sha for sha, path in (s.split("  ", 1) for s in manifest)}
        self.used = {}
        self.p = self.read("frozen/protocol.json")
        lock = self.read("frozen/lock.json")
        require(digest(self.p) == lock["protocol"] and
                all(self.hashes["frozen/"+name] == val for name, val in lock["files"].items()),
                "R8 protocol, frozen files or manifest changed")
        self.plans = json.loads(gzip.decompress(self.data("frozen/qwen.json.gz")))

    def data(self, name):
        payload = (R8/name).read_bytes()
        sha = hashlib.sha256(payload).hexdigest()
        require(self.hashes[name] == sha, "R8 digest "+name)
        self.used[name] = sha
        return payload

    def read(self, name):
        return json.loads(self.data(name))

    def windows(self, stage):
        gate = self.read(f"gates/{stage}.json")
        require(gate["safe"] and gate["starts"] == 4, "incomplete stage "+stage)
        names = set()
        for j in range(4):
            job = f"{stage}-{j:02d}"
            base = job+"/attempt-000/"
            meta = self.read(base+"manifest.json")
            receipt = self.read(base+"finished.json")["rows"]
            order = [r for r in meta["order"] if r[-1] == "test"]
            require(meta["protocol"] == digest(self.p) and
                    order == sum(self.p["jobs"][job]["groups"], []) and
                    [r["window"] for r in receipt] == [r[3] for r in meta["order"]],
                    "service order "+job)
            for pos, (rep, case, arm, name, role) in enumerate(order, 1):
                require(name not in names, "duplicate window")
                names.add(name)
                if stage == "dev" and not case.startswith("fixed"):
                    continue
                path = base+"raw/"+name+".json.gz"
                raw = json.loads(gzip.decompress(self.data(path)))
                require([self.hashes[path]] == [r["sha"] for r in receipt if r["window"] == name]
                        and [raw[k] for k in ("job", "repeat", "case", "strategy", "window", "role")]
                        == [job, rep, case, arm, name, role] and
                        raw["plan_hash"] == self.p["plans"]["qwen"][case] == digest(self.plans[case]),
                        "raw or plan mismatch "+name)
                yield pos, raw
        require(len(names) == gate["tests"], "R8 window count")


def _fixed_window(raw):
    """Cross-check history lengths and first scheduled offsets against the client."""
    starts = {}
    steps = 0
    for row in map(json.loads, raw["steps"].splitlines()):
        if row["event"] == "step":
            require(row["tasks"] and row["scheduled"] > 0 and not row["preemptions"], "engine step")
            steps += 1
            for seed, offset, count in row["tasks"]:
                if count:
                    starts.setdefault(seed, offset)
    calls = {(r["trajectory"], r["turn"]): r for r in raw["requests"]}
    require(len(calls) == len(raw["requests"]) == len(starts) == 16 and
            all(not r["error"] and r["output_tokens"] == r["budget"] ==
                (64 if r["turn"] == 1 else 192) for r in calls.values()), "R8 fixed calls")
    miss = []
    for (tr, turn), r in calls.items():
        if turn == 2:
            first = calls[tr, 1]
            n = first["input_tokens"] + first["output_tokens"]
            hits = starts[r["seed"]]
            require(n == 576 == r["history_tokens"] and hits == r["cached_tokens"] and
                    n-min(hits, n) == r["history_refill_tokens"], "history count")
            miss.append(n-min(hits, n))
    require(len(miss) == 8, "missing returns")
    return steps, sum(miss)


def fixed(archive):
    jobs = {}
    for pos, raw in archive.windows("dev"):
        steps, miss = _fixed_window(raw)
        jobs.setdefault(raw["repeat"], {})[raw["strategy"]] = (pos, steps, miss)
    pairs = []
    for rep, rows in sorted(jobs.items()):
        h, hs, hm = rows["hard"]
        a, ast, am = rows["affinity"]
        s, ss, _ = rows["S18"]
        d, ds, _ = rows["D18"]
        require(len(rows) == 8 and max(x[0] for x in rows.values()) -
                min(x[0] for x in rows.values()) == 7, "fixed group")
        pairs.append(dict(repeat=rep, fixed_first=h <= 8, hard_first=h < a, hard_pos=h,
                          affinity_pos=a, hard_refill=hm, affinity_refill=am, saved=am-hm,
                          refill_ratio=hm/am, hard_steps=hs, affinity_steps=ast, added_steps=hs-ast,
                          S18_first=s < d, S18_pos=s, D18_pos=d, S18_steps=ss, D18_steps=ds,
                          D18_minus_S18=ds-ss))
    require([r["saved"] for r in pairs] == [128, 448, 576, 560] and
            all(r["fixed_first"] == r["hard_first"] == r["S18_first"] for r in pairs),
            "R8 fixed order or counts")
    by_order = []
    for scope in ("all", "fixed_and_hard_first", "rotate_and_affinity_first"):
        group = [r for r in pairs if scope == "all" or r["hard_first"] ==
                 (scope == "fixed_and_hard_first")]
        med = {k: median(r[k] for r in group) for k in
               ("hard_refill", "affinity_refill", "saved", "refill_ratio", "added_steps",
                "D18_minus_S18")}
        by_order.append(dict(scope=scope, n=len(group), **med,
                             diff_of_medians=med["affinity_refill"]-med["hard_refill"]))
    return pairs, by_order


def _link(archive):
    # Recreate the blind inputs and retain both existing readings, including uncertainty.
    raws = [raw for _, raw in archive.windows("p4")]
    gate = archive.read("feedback/eligibility.json")
    summary = archive.read("feedback/last-results.json")
    for stage in ("first", "last"):
        public, keys = (feedback8.first_set(raws, archive.plans) if stage == "first"
                        else feedback8.last_set(raws, archive.plans, gate))
        expected = dict(distinct=len(public), identities=len(keys), passages=digest(public),
                        key=digest(keys))
        require(public == archive.read(f"feedback/{stage}-public.json") and
                keys == archive.read(f"feedback/{stage}-key.json") and
                expected == archive.read(f"feedback/{stage}-seal.json"), "blind input "+stage)
        labels = [list(csv.DictReader(io.StringIO(
            archive.data(f"feedback/{stage}-{side}.csv").decode("utf-8-sig"), newline="")))
                  for side in ("A", "B")]
        if stage == "first":
            require(gate == feedback8.eligibility(public, keys, *labels, gate["sources"]) and
                    not gate["ok"] and not gate["n"], "R8 eligibility")
        else:
            require(summary == feedback8.summarize(gate, public, keys, *labels, summary["sources"]),
                    "R8 reader or identity mismatch")
    return summary["trajectories"]


def _counts(scope, rows):
    matrix = Counter((r["first_label"], r["last_label"]) for r in rows)
    out = dict(scope=scope, n=len(rows), questions=len({r["question_id"] for r in rows}))
    for t in ("first", "last"):
        for label in LABELS:
            out[t+"_"+label] = sum(r[t+"_label"] == label for r in rows)
        out[t+"_at_cap"] = sum(r[t+"_at_cap"] for r in rows)
        out[t+"_stop_at_cap"] = sum(r[t+"_stop_at_cap"] for r in rows)
        out[t+"_parsed"] = sum(r[t+"_strict"] != "format" for r in rows)
        out[t+"_reward"] = sum(r[t+"_reward"] for r in rows)
    out["both_known"] = sum(n for pair, n in matrix.items() if "ambiguous" not in pair)
    out["first_only_known"] = out["last_ambiguous"]-matrix["ambiguous", "ambiguous"]
    out["last_only_known"] = out["first_ambiguous"]-matrix["ambiguous", "ambiguous"]
    out["neither_known"] = matrix["ambiguous", "ambiguous"]
    out["any_unknown"] = len(rows)-out["both_known"]
    out["net_correct"] = out["last_correct"]-out["first_correct"]
    out["wrong_below_cap"] = sum(r["first_label"] == "wrong" and not r["first_at_cap"]
                                 for r in rows)
    out["wrong_questions"] = len({r["question_id"] for r in rows if r["first_label"] == "wrong"})
    out["numeric_cue"] = sum(r["feedback"] == "incorrect" for r in rows)
    out["format_cue"] = sum(r["feedback"] == "format" for r in rows)
    out["eligible"] = sum(r["eligible"] for r in rows)
    for x in LABELS:
        for y in LABELS:
            out[x+"_to_"+y] = matrix[x, y]
    return out


def feedback(archive):
    rows = _link(archive)
    groups = dict(all=rows, new=[r for r in rows if not r["old"]],
                  old=[r for r in rows if r["old"]],
                  O04_only=[r for r in rows if r["question_id"] == "O04"],
                  without_O04=[r for r in rows if r["question_id"] != "O04"])
    summaries = [_counts(k, v) for k, v in groups.items()]
    cells = [_counts("new_cell_"+str(k), [r for r in groups["new"] if r["cell"] == k])
             for k in range(4)]
    wrong = [r for r in groups["new"] if r["first_label"] == "wrong"]
    below = [r for r in wrong if not r["first_at_cap"]]
    require(len(rows) == 160 and len(wrong) == 6 and
            [r["identity"] for r in below] == ["N04-0-0", "N04-2-0"] and
            len({r["first_seed"] for r in below}) == 1 and
            [c["first_at_cap"] for c in cells] == [31, 32, 30, 32] and
            summaries[0]["format_cue"] == 160, "R8 identities or truncation")
    keys = ("identity", "question_id", "old", "cell", "sample", "first_seed", "first_index",
            "first_label", "first_strict", "first_at_cap", "first_reason", "feedback", "last_seed",
            "last_index", "last_label", "last_strict", "last_at_cap", "last_reason", "eligible")
    ids = [{k: r[k] for k in keys} for r in rows]
    geometry = []
    for name, case in sorted(archive.p["cases"].items()):
        if not name.startswith("p8_n"):
            continue
        for item in archive.plans[name]:
            if not item["sample_id"]:
                geometry.append(dict(question_id=item["question_id"], cell=case["cell8"],
                                     format=case["format8"], step=case["step8"],
                                     sentences=len(item["background8"]), indices=item["background8"],
                                     alignment=item["alignment_tokens"], length=len(item["prompt_ids"])))
    require(len(geometry) == 64 and all(len({tuple(x["indices"]) for x in geometry
            if x["question_id"] == q}) == 1 for q in {x["question_id"] for x in geometry}),
            "R8 background exposure")
    return summaries, ids, cells, geometry


def run(check=False):
    archive = Archive()
    pairs, by_order = fixed(archive)
    summaries, ids, cells, geometry = feedback(archive)
    aa = archive.read("gates/aa.json")
    dev = archive.read("gates/dev.json")
    follow = archive.read("gates/entry-follow.json")
    require(dev["passed"] and dev["success"] == 4 and not aa["passed"] and
            not follow["allowed"], "inconsistent R8 decision")
    artifacts = {"fixed": pairs, "order": by_order, "feedback": summaries,
                 "identities": ids, "new-cells": cells, "new-templates": geometry}
    for key, rows in artifacts.items():
        table(DEST/(key+".csv"), rows, check)
    receipt = dict(protocol=digest(archive.p), inputs=archive.used, outputs={
        k+".csv": hashlib.sha256((DEST/(k+".csv")).read_bytes()).hexdigest() for k in artifacts},
        aa_passed=aa["passed"], dev_success=dev["success"], follow=follow["allowed"],
        paired=by_order[0], full=summaries[0], without_O04=summaries[-1])
    add(DEST/"receipt.json", packed(receipt)+b"\n", check)
    return receipt


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--check", action="store_true")
    result = run(cli.parse_args().check)
    print("R8", len(result["inputs"]), "archived files, paired median", result["paired"]["saved"],
          "both known", result["full"]["both_known"], "without O04", result["without_O04"]["n"])
