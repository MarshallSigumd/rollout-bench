"""One unladen read-only capability snapshot. Private journal never enters the archive.

No training or inference libraries. No user service controls. Existing distribution only.
Two interfaces to the same telemetry are not independent coverage.
"""
from __future__ import annotations
from base64 import b64decode
from collections import Counter
import os
import re
import sys
import time
from .lock10 import ROOT, OUT, FROZEN, encoded, verify, publish, require, sha, read
from .observe10 import Journal, audit, command, parse_table, digest, _read

LOCAL = ROOT/"results/r10-local/idle-00"
PUBLIC = OUT/"observer/capability.json"
DIST = "Ubuntu-24.04"
GUEST = ("wsl.exe","-d",DIST,"--exec","/usr/lib/wsl/lib/nvidia-smi")
FORMAT = "--format=csv,noheader,nounits"
IDS = ("host","guest")


def running(row):
    if row["error"] or row["stderr"] or row["rc"]!=0:
        return False
    data = b64decode(row["stdout_b64"] or "")
    try:
        listing = data.decode("utf-16-le" if b"\0" in data else "utf-8-sig")
    except UnicodeError:
        return False
    return DIST in {s.strip().lstrip("\ufeff") for s in listing.splitlines()}


def device(row, side):
    if row["error"] or row["stderr"] or row["rc"] or row["lines"]!=1 or row.get("stdout_invalid"):
        return None, {"valid":False}
    parts = [s.strip() for s in row["stdout"].split(",")]
    if (len(parts)!=(5 if side=="host" else 4) or
        not re.fullmatch(r"GPU-[a-fA-F0-9-]{36}",parts[0]) or
        not re.fullmatch(r"NVIDIA [A-Za-z0-9 .()-]{1,80}",parts[1]) or
        not parts[2].isdigit() or not re.fullmatch(r"[0-9.]+",parts[3]) or
        side=="host" and parts[4] not in ("WDDM","TCC","MCDM")):
        return None, {"valid":False}
    return parts[0], dict(valid=True,model=parts[1],mib=int(parts[2]),driver=parts[3],
                         driver_mode=parts[4] if side=="host" else None)


def process(row, memory):
    result = parse_table(row,mib=memory)
    return result, dict(parse_error=result["error"], count=len(result["pids"]),
                         duplicate_count=len(result["duplicates"]), missing=dict(Counter(
                             item for item in result["missing"] if item)),
                         memory_fields=sum(v is not None for v in result["mib"]))


def plan():
    return dict(kind="capability", domains=IDS, target="single physical adapter",
                external_load_created=False, supported_domain=False, independent_identity=False,
                service_attempts=0, timeout_s=5, stop_on_unknown=True, lock=sha(FROZEN/"capability.json"))


def measure():
    verify("base")
    verify("capability")
    require(sys.platform=="win32" and not PUBLIC.exists(), "single Windows capture")
    start, cpu = time.monotonic_ns(), time.process_time_ns()
    j = Journal(LOCAL,"idle-00",plan())
    id_map = {}
    for side in IDS:
        prefix = ("nvidia-smi.exe",) if side=="host" else GUEST
        for kind in ("device","owners","memory"):
            if side=="guest":
                cmd = ["wsl.exe","--list","--running","--quiet"]
                r = j.capture(side,"running",lambda:command(cmd,5),meta={"argv":cmd})
                decision = j.append("parse",side,call=r["call"],running=running(r))
                if not decision["running"]:
                    j.stop("distribution-not-confirmed-running")
                    break
            if kind=="device":
                opt = "--query-gpu=uuid,name,memory.total,driver_version"
                args = [opt+(",driver_model.current" if side=="host" else "")]
            else:
                if not id_map.get(side):
                    break
                args = ["--id="+id_map[side],"--query-compute-apps=pid"+(",used_memory" if kind=="memory" else "")]
            cmd = [*prefix,*args,FORMAT]
            r = j.capture(side,kind,lambda:command(cmd,5),meta={"argv":cmd})
            if kind=="device":
                uid, spec = device(r,side)
                parsed = j.append("parse", side,call=r["call"],uuid=uid,**spec)
                id_map[side] = parsed["uuid"]
                if not parsed["valid"]:
                    j.stop("unresolved-device")
            else:
                result, _ = process(r,kind=="memory")
                parsed = j.append("parse",side,call=r["call"],**result)
                if parsed["error"]:
                    j.stop("query-error")
            # Each read is diagnostic, never a fallback authorizing a workload.
            j.append("verdict",side,call=r["call"],status="capability-only",grant=False)
            j.stop("coverage-and-cross-domain-identity-unproven")
    j.append("cost","outer",elapsed_ns=time.monotonic_ns()-start,
             controller_cpu_ns=time.process_time_ns()-cpu)
    j.close()
    public = rebuild(LOCAL)
    publish(PUBLIC,encoded(public))
    print(encoded(public).decode())


def rebuild(folder):
    result = audit(folder)
    require(result["valid"] and not result["passed"] and result["calls"]==result["returned"]
            and result["unknown"]==[], "missing raw or veto")
    events, _, _ = _read(folder)
    require(digest(events[0]["data"]["plan"])==digest(plan()),"idle version")
    start = events[0]["at_ns"]
    ids, pids, rows = {}, {}, []
    parsed = {e["data"]["call"]:e["data"] for e in events if e["kind"]=="parse"}
    for ev in events:
        if ev["kind"]!="raw":
            continue
        r = ev["data"]
        kind, side = r["source"], ev["phase"]
        check = parsed[r["call"]]
        info = {}
        if kind=="device":
            uid,info = device(r,side)
            ids[side] = uid
            require(uid==check["uuid"] and info["valid"]==check["valid"], "device replay")
        elif kind=="running":
            info = dict(running=running(r))
            require(info["running"]==check["running"], "running replay")
        else:
            p,info = process(r,kind=="memory")
            require(all(check[k]==v for k,v in p.items()), "table replay")
            pids[side,kind]=None if p["error"] else sorted(p["pids"])
        rows.append(dict(number=r["call"], side=side, kind=kind, rc=r["rc"], error=r["error"],
                         lines=r["lines"], diagnostic=bool(r["stderr"]), raw_digest=digest(r),
                         start_ns=r["start_ns"]-start, end_ns=r["end_ns"]-start,**info))
    close = events[-1]["data"]
    cost = next(e["data"] for e in events if e["kind"]=="cost")
    require(len(rows)==len(parsed) and not any(e["data"].get("grant") for e in events),"diagnostic only")
    return dict(capture="idle-00", source_seal=sha(FROZEN/"capability.json"),
                journal=result, calls=rows, cost_before_close=dict(cost, io_ns=close["io_ns"],
                    io_cpu_ns=close["io_cpu_ns"]), supported_enumeration=False, bridge_verified=False,
                device_equal=(ids["host"]==ids["guest"]) if all(ids.get(s) for s in IDS) else None,
                same_lists_within_domain={s:(pids[s,"owners"]==pids[s,"memory"] if
                    all(pids.get((s,k)) is not None for k in ("owners","memory")) else None) for s in IDS},
                extra_context_control="not admitted", exclusive=None, new_services=0,
                status="not admitted", continuous_coverage=False)


def check():
    verify("capability")
    rec = read(PUBLIC)
    j = rec["journal"]
    require(rec["source_seal"]==sha(FROZEN/"capability.json") and j["valid"] and not j["passed"]
            and j["returned"]==j["calls"]==len(rec["calls"]) and j["reason"] and not j["unknown"]
            and not rec["supported_enumeration"] and not rec["bridge_verified"] and rec["exclusive"] is None
            and not rec["continuous_coverage"] and rec["new_services"]==0 and rec["status"]=="not admitted",
            "invalid capability summary")
    for i,c in enumerate(rec["calls"],1):
        require(i==c["number"] and 0<=c["start_ns"]<=c["end_ns"] and len(c["raw_digest"])==64,
                "position or interval")
    return rec


if __name__=="__main__":
    if sys.argv[1:]==["--capture"]:
        measure()
    elif sys.argv[1:]==["--private-check"]:
        require(check()==rebuild(LOCAL),"private playback")
        print("Private chain and sanitized result match")
    elif not sys.argv[1:]:
        print(check()["status"])
    else:
        raise SystemExit("Use without arguments for archived evidence")
