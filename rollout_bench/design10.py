"""Audit only the already sealed CPU design. No service or assignment entry point."""
from __future__ import annotations

import argparse
import hashlib

from . import design10_matrix as matrix, design10_rules as rules, design10_work as work
from .lock10 import FROZEN, OUT, ROOT, encoded, publish, read, require, sha, verify


SOURCES = ("rollout_bench/__init__.py", "rollout_bench/lock10.py", "rollout_bench/feedback.py",
           "rollout_bench/round3_data.py", "rollout_bench/feedback8.py", "rollout_bench/feedback9.py",
           "rollout_bench/matrix8.py", "data/round3/fetch_gsm8k.py", "docs/round10-protocol.md")


def build():
    seal = verify("design")
    base = read(FROZEN / "base.json")
    for path in SOURCES:
        require(sha(ROOT / path) == base["files"][path], "source drift " + path)
    require(len(seal["files"]) == 5, "unexpected design lock")
    frozen = base["counts"]
    m, w, r = matrix.audit(), work.audit(), rules.audit()
    dev, confirm = m["development"], m["confirmation"]
    actual = dict(templates=dev["templates"], maps=len(dev["row_maps"]),
                  strata=confirm["fixed_first_subsets"], independent_bits=len(confirm["arm_slots"]),
                  draws=confirm["sampled_bits"], services=sum(x["started"] for x in r["measured"].values()),
                  warmups=0, new_windows=0)
    require(all(v == frozen[k] for k, v in actual.items()), "predeclared counts")
    outputs = {"matrix.json": encoded(m), "work.json": encoded(w), "rules.json": encoded(r)}
    outputs["receipt.json"] = encoded(dict(
        scope="locked design only, synthetic fixtures, no live assignments or model outputs",
        seal=sha(FROZEN / "design.json"), base=seal["base"], counts=actual,
        selected_questions=w["eligibility"]["selected"],
        files={name: hashlib.sha256(blob).hexdigest() for name, blob in outputs.items()}))
    return outputs


def run(write=False):
    outputs = build()
    folder = OUT / "design"
    if write:
        require(not any((folder / name).exists() for name in outputs), "existing design output")
        for name, data in outputs.items():
            publish(folder / name, data)
    for name, data in outputs.items():
        require((folder / name).read_bytes() == data, "design mismatch " + name)
    return read(folder / "receipt.json")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--check", action="store_true", help="rebuild and compare without writing")
    modes.add_argument("--write", action="store_true", help="publish once after the CPU design seal")
    print("R10 design", run(parser.parse_args().write)["counts"])
