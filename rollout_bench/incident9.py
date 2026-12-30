"""Post-stop reconstruction, with no launcher. Never supplies a missing historical PID."""
from __future__ import annotations
from datetime import datetime
from unittest.mock import patch
from pathlib import Path
from tempfile import TemporaryDirectory
import json
import subprocess

from . import study9, engine9, audit9, protect9, study6
from .client9 import BASE
from .study7 import require, read, load, digest, sha, write
from .archive5 import add, table

BAD = BASE/"cal-01"/"attempt-000"
GOOD = BASE/"cal-00"/"attempt-000"
GATES = audit9.GATES


def first_query_record(path,query,root):
    """Offline failure drill. Write the evidence BEFORE applying the frozen predicate.

    Not imported by study9, never called against a device. The persisted row
    contains no command lines, machine names or error output.
    """
    row = query(root)
    write(path,row)
    return engine9.check_tree(row,root)


def drill():
    examples = []
    def fake(fields,ancestry,code):
        root = 100
        with TemporaryDirectory() as tmp, patch.object(engine9,"lineage",return_value=ancestry), \
             patch.object(engine9.subprocess,"check_output",side_effect=fields), \
             patch.object(engine9.time,"perf_counter_ns",side_effect=[21,35]), \
             patch.object(engine9.engine6,"utc",return_value="synthetic"):
            path = Path(tmp)/"observation.json"
            reason = None
            try:
                first_query_record(path,engine9.measure,root)
            except ValueError as e:
                reason = str(e)
            row = read(path)
            examples.append(dict(scenario=code,observed=row,accepted=reason is None,diagnostic=reason))
    ok = [[101,100,30],[100,10,20]]
    fake(["101, 540\n"],ok,"complete")
    fake(["101, [N/A]\n"],ok,"no_mib")
    fake([subprocess.CalledProcessError(1,"stub"),"101\n"],ok,"pid_only")
    fake([""],[],"empty")
    fake(["101, 540\n102, 1024\n"],ok,"multiple")
    fake(["101, 540\n"],[],"unmapped")
    fake(["[N/A], 540\n"],[],"invalid_pid")
    fake([OSError("stub")],[],"query_error")
    fake(["101, 540\n"],[[101,102,30],[100,10,20]],"broken_tree")
    fake(["101, 540\n"],[[101,100,15],[100,10,20]],"start_time_inversion")
    require([r["accepted"] for r in examples]==[True]*3+[False]*7,"lost distinction")
    require(len({r["diagnostic"] for r in examples[3:]})==1,"different failure path")
    return dict(synthetic=True,post_stop=True,historical_replacement=False,examples=examples)


def local_checkpoint():
    fault = BAD/"fault"
    require(not (BAD/"owners.json").exists() and not (BAD/"published.json").exists() and
            not list((BAD/"raw").glob("*")) and not (BAD/"finished.json").exists(),"unexpected capture")
    require(not (fault/"steps.jsonl").stat().st_size and not (fault/"scheduler.jsonl").stat().st_size,
            "requests in stopped service")
    files = ["steps.jsonl","scheduler.jsonl","live.bin"]
    write(GATES/"stopped-probe.json",dict(
        local_only={name:dict(size=(fault/name).stat().st_size,sha256=sha(fault/name)) for name in files},
        capture_phase="initial_owner_check_before_first_warmup",error_class="ValueError",
        observed_message="Invalid capture: CUDA owner unknown or shared",
        evidence="command exit and empty step logs; no serialized first query",
        owners_record=None,external_cause_established=False))


def elapsed(q,r):
    return (datetime.fromisoformat(r)-datetime.fromisoformat(q)).total_seconds()


def recover(p,q,create=False):
    failure = read(BAD/"failure.json")
    attempt = read(BAD/"manifest.json")
    server = read(BAD/"server9.json")
    pre = read(BAD/"preflight.json")
    require(attempt["protocol"]==digest(p) and failure["captured"]==[] and
            failure["kind"]=="ValueError" and "flags" not in attempt and not pre["compute"] and
            server["start_ns"]<server["ready_ns"]<server["exit_ns"] and not (BAD/"owners.json").exists()
            and not (BAD/"finished.json").exists() and not list((BAD/"raw").glob("*")),"incident evidence")
    note = read(GATES/"stopped-probe.json")
    require(note["owners_record"] is None and not note["external_cause_established"],"unverified override")
    for name,rec in note["local_only"].items():
        x = BAD/"fault"/name
        if x.exists():
            require(sha(x)==rec["sha256"] and x.stat().st_size==rec["size"],"local receipt drift")
    actual = audit9.validated(p,q,p["jobs"]["cal-00"],GOOD)
    info = actual["services"][0]
    require(info["safe"] and abs(info["drift"])<=.10 and abs(info["mid"])>.10,"calibration tags")
    elapsed_bad = elapsed(pre["utc"],failure["at"])
    warm = load(GOOD/"warmups.json.gz")
    counts = [json.loads(s)["output"] for w in warm for s in w["steps"].splitlines()
              if json.loads(s)["event"]=="done"]
    require(counts==[24]*4 and not list(BASE.glob("*/attempt-001")),"attempt budget")
    cal = dict(stage="cal",passed=False,safe=False,reason="initial_owner_unverified",planned=3,
               attempted=2,complete=1,eligible=1,tests=0,references=3,warmups=len(counts),
               warmup_tokens=sum(counts),references_calls=sum(w["requests"] for w in actual["windows"]),
               reference_tokens=sum(w["output_tokens"] for w in actual["windows"]),
               elapsed_complete=info["duration"],elapsed_incomplete=elapsed_bad,
               elapsed=info["duration"]+elapsed_bad,finished=info,
               stopped=dict(job=attempt["job"],attempt=BAD.name,pre=pre["utc"],failure=failure,
                            ready_to_exit_s=(server["exit_ns"]-server["ready_ns"])/1e9,
                            attestation=digest(note),restarted=False),eligible_for_reopen=False,
               not_started=["cal-02"])
    def store(path,data):
        if create:
            write(path,data)
        else:
            require(read(path)==data,"receipt "+path.name)
    require(read(GATES/"entry-cal.json")==study9.entry("cal"),"calibration entry")
    store(GATES/"cal.json",cal)
    for stage in ("aa","dev","p4","confirm"):
        gate = study9.entry(stage)
        require("cal" in gate["denied"] and not gate["allowed"] and not list(BASE.glob(stage+"-*/attempt-*")),
                "ineligible measurement")
        store(GATES/("entry-"+stage+".json"),gate)
        store(GATES/(stage+".json"),dict(stage=stage,passed=False,measured=False,
              attempted=0,tests=0,references=0,calls=0,success=None,entry=digest(gate),reason="calibration_closed"))
    store(BASE/"analysis"/"observer-diagnostic.json",drill())
    return cal,actual


if __name__=="__main__":
    p,q = study9.verify()
    local_checkpoint()
    result,parts = recover(p,q,True)
    table(BASE/"analysis"/"calibration.csv",parts["windows"])
    print(result["attempted"],result["complete"],result["references_calls"],result["elapsed"])
