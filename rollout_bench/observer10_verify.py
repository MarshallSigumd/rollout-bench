"""Read-only R10 qualification verifier, retaining v1 data and the u118 veto.

An interrupted intent breaks the consecutive call namespace. audit() counts
only the verified prefix up to this gap. A raw return after the gap still
exists and must be checked, without granting authority to that return.
"""
from __future__ import annotations

from collections import Counter
import gzip
import json
import sys

from . import fault10 as f, lock10
from .observe10 import _read, digest, require
from .supervise10 import timing


def calls(row):
    """Check every portable raw interval and the complete call-number partition."""
    raw = row["raw"]
    ids = [r["call"] for r in raw]
    require(all(type(n) is int and n > 0 for n in ids + row["unknown"]), "identifier")
    require(len(ids) == len(set(ids)) and
            all(0 <= x["start_ns"] <= x["end_ns"] for x in raw), "raw_time_or_duplicate")
    if "call_gap" in row["errors"]:
        require(row["case"] == "write_intent" and row["expected"] == row["observed"] == "stop"
                and row["errors"] == ["call_gap"] and row["reason"] == "storage/ready/intent"
                and not row["sent"] and row["first_durable"], "call_gap_scope")
        require(row["calls"] == row["returned"] == 5 and not row["unknown"], "prefix")
        require([(r["call"], r["phase"], r["source"]) for r in raw] == [
                (1, "idle", "before"), (2, "idle", "owner"), (3, "idle", "after"),
                (4, "startup", "launch"), (5, "board", "board"), (7, "exit", "reap"),
                (8, "post", "before"), (9, "post", "owner"), (10, "post", "after")],
                "unexpected_gap_or_tail")
        require(all(not r["status"] for r in raw), "tail_failure")
        return {"prefix": 5, "absent_intent": 6, "diagnostic_tail": 4, "total_returns": len(raw)}
    require(row["case"] != "write_intent", "missing_gap")
    require(row["returned"] == len(raw) and
            sorted(ids + row["unknown"]) == list(range(1, row["calls"] + 1)), "accounting")
    return None


def _private(plan, rows):
    require(f._local_recheck(plan) == rows, "private replay differs")
    gap = next(r for r in rows if r["case"] == "write_intent")
    events, first, issues = _read(f.LOCAL / "matrix" / gap["number"])
    require(not issues and first["reason"] == gap["reason"] and
            digest(events[-1]) == gap["raw_chain"], "private chain")
    intents = {e["data"]["call"]: e for e in events if e["kind"] == "intent"}
    raw = {e["data"]["call"]: e for e in events if e["kind"] == "raw"}
    require(list(intents) == list(raw) == [r["call"] for r in gap["raw"]], "call partition")
    for row in gap["raw"]:
        i = row["call"]
        a, b = intents[i], raw[i]
        require(a["seq"] < b["seq"] and a["phase"] == b["phase"] == row["phase"] and
                a["data"]["source"] == b["data"]["source"] == row["source"] and
                a["at_ns"] <= b["data"]["start_ns"] <= b["data"]["end_ns"] <= b["at_ns"] and
                digest(b["data"]) == row["raw"], "private interval")
    require(raw[5]["seq"] <= first["through"] < intents[7]["seq"] and
            raw[7]["data"]["reaped"] is True and not raw[7]["data"]["early"] and
            not raw[9]["data"]["stdout"] and events[-1]["kind"] == "close" and
            events[-1]["data"]["calls"] == 10, "private tail")


def verify(local=False):
    """Same verify(local=False) entry as v1. No writes, subprocesses or queries."""
    lock10.verify("observer")
    lock10.verify("observer-v2")
    plan = f.expectations()
    require(lock10.read(f.PUBLIC / "expectations.json") == plan, "expectations")
    rows = json.loads(gzip.decompress((f.PUBLIC / "receipts.json.gz").read_bytes()))
    require(len(rows) == len(plan["cases"]) == 191, "count")
    gaps, v1_mismatch = {}, []
    for i, (row, spec) in enumerate(zip(rows, plan["cases"]), 1):
        number = row["number"]
        require(number == f"u{i:03}" and all(spec[k] == row[k] for k in
                ("case", "group", "clock", "expected")), "case")
        if row["returned"] != len(row["raw"]) or any(
                x["start_ns"] > x["end_ns"] for x in row["raw"]):
            v1_mismatch.append(number)
        gap = calls(row)
        if gap:
            gaps[number] = gap
        require(row["observed"] == row["expected"] and len(row["sent"]) == spec["sent"]
                and row["matched"] and row["stable"] and row["prefix_ok"] and row["cleanup_ok"]
                and row["send_ok"] and row["fallback_ok"] and row["reason_ok"] and
                (row["reason"] in spec["reasons"] if spec["reasons"] else not row["reason"]),
                "frozen result " + number)
        if row["observed"] != "stop":
            samples = [s for s in row["samples"] if s["phase"] not in ("idle", "post")]
            require(timing(samples) == row["scheduled"]["envelope_ns"] and row["final_seal"]
                    and not row["first_durable"] and not row["unknown"] and not row["errors"], "pass")
        elif row["cut"]:
            require(not row["final_seal"] and "missing_close" in row["errors"], "cut")
        else:
            require(row["first_durable"], "veto")
    require(v1_mismatch == ["u118"] and list(gaps) == v1_mismatch, "v1 failure scope")
    if local:
        _private(plan, rows)
    for name, data in f._products(rows, plan).items():
        require((f.PUBLIC / name).read_bytes() == data, "derivative " + name)
    report = lock10.read(f.PUBLIC / "summary.json")
    require(report["all_edges"] and not report["failed"] and not report["false_sends"] and
            not report["restart_disagreements"] and report["matched"] == len(rows), "summary")
    print(json.dumps(dict(matched=report["matched"], local=local, v1_only=v1_mismatch,
                          counters=gaps, observations=dict(Counter(r["observed"] for r in rows)),
                          raw_returns=sum(len(r["raw"]) for r in rows),
                          prefix_returns=sum(r["returned"] for r in rows),
                          unreturned=sum(len(r["unknown"]) for r in rows),
                          false_sends=report["false_sends"]), sort_keys=True))
    return report


if __name__ == "__main__":
    if sys.argv[1:] not in ([], ["verify"], ["verify-local"]):
        raise SystemExit("verify | verify-local")
    verify(sys.argv[1:] == ["verify-local"])
