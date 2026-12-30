"""Complete only the two skipped guest reads. Diagnostic stdout never repairs a veto."""
from __future__ import annotations
from .idle10 import (ROOT, OUT, LOCAL, PUBLIC, IDS, GUEST, FORMAT, verify, FROZEN, sha, read,
                     require, device, check, running, process, audit, _read, command, Journal,
                     rebuild, encoded, publish, digest)
import sys
import time

DEST = OUT/"observer/guest-diagnostic.json"
PRIVATE = LOCAL.with_name("idle-guest-00")


def selector():
    record = check()
    require(record==rebuild(LOCAL) and not any(c["kind"] in ("owners","memory") and
            c["side"]=="guest" for c in record["calls"]), "no duplicate reads")
    rows = [e["data"] for e in _read(LOCAL)[0] if e["kind"]=="raw" and e["data"]["source"]=="device"]
    host, guest = rows
    require(guest["error"] is None and guest["rc"]==0 and guest["stderr"] and
            guest["phase"]=="guest" and not device(guest,"guest")[1]["valid"], "original negative")
    uid, shape = device(dict(guest,stderr=""),"guest")
    require(shape["valid"] and uid==device(host,"host")[0],"stdout not suitable as a query selector")
    return uid


def collect():
    verify("base")
    verify("guest")
    require(sys.platform=="win32" and not DEST.exists(),"one diagnostic only")
    uid = selector()
    start, cpu = time.monotonic_ns(), time.process_time_ns()
    j = Journal(PRIVATE,"idle-guest-00",dict(kind="skipped-fields", prior=sha(PUBLIC),
                coverage=False, services=0, status="not admitted", selector=uid))
    j.stop("prior-device-diagnostic-and-missing-coverage")
    for kind in ("owners","memory"):
        test = ["wsl.exe","--list","--running","--quiet"]
        r = j.capture("guest","running",lambda:command(test,5),meta={"argv":test})
        if not j.append("parse","guest",call=r["call"],running=running(r))["running"]:
            break
        args = [*GUEST,"--id="+uid,"--query-compute-apps=pid"+(",used_memory" if kind=="memory" else ""),FORMAT]
        r = j.capture("guest",kind,lambda:command(args,5),meta={"argv":args})
        p, _ = process(r,kind=="memory")
        j.append("parse","guest",call=r["call"],**p)
        j.append("verdict","guest",call=r["call"],grant=False,status="diagnostic-only")
    j.append("cost","outer",elapsed_ns=time.monotonic_ns()-start,controller_cpu_ns=time.process_time_ns()-cpu)
    j.close()
    result = local()
    publish(DEST,encoded(result))
    print(encoded(result).decode())


def local():
    report = audit(PRIVATE)
    evs, _, _ = _read(PRIVATE)
    require(report["valid"] and not report["passed"] and evs[0]["data"]["plan"]["selector"]==selector()
            and evs[0]["data"]["plan"]["prior"]==sha(PUBLIC), "veto or selector")
    start = evs[0]["at_ns"]
    parsed = {e["data"]["call"]:e["data"] for e in evs if e["kind"]=="parse"}
    out = []
    for ev in evs:
        if ev["kind"]!="raw":
            continue
        r = ev["data"]
        kind = r["source"]
        if kind!="running":
            p,info = process(r,kind=="memory")
            require(all(parsed[r["call"]][k]==v for k,v in p.items()),"parser difference")
        else:
            info = dict(running=running(r))
        out.append(dict(number=r["call"],kind=kind,rc=r["rc"],error=r["error"],lines=r["lines"],
                    diagnostic=bool(r["stderr"]), raw_digest=digest(r),
                    start_ns=r["start_ns"]-start,end_ns=r["end_ns"]-start,**info))
    cost = next(e["data"] for e in evs if e["kind"]=="cost")
    close = evs[-1]["data"]
    return dict(journal=report,prior=sha(PUBLIC),source_seal=sha(FROZEN/"guest.json"),calls=out,
                cost_before_close=dict(cost,io_ns=close["io_ns"],io_cpu_ns=close["io_cpu_ns"]),
                selector_matches_stdout_only=True, independent_domain=False, exclusive=None,
                status="not admitted", new_services=0)


def recorded():
    verify("guest")
    check()
    r = read(DEST)
    j = r["journal"]
    require(r["prior"]==sha(PUBLIC) and r["source_seal"]==sha(FROZEN/"guest.json")
            and j["valid"] and not j["passed"] and j["calls"]==j["returned"]==len(r["calls"])
            and not j["unknown"] and not r["independent_domain"] and r["exclusive"] is None
            and r["status"]=="not admitted" and not r["new_services"],"untrusted guest result")
    return r


if __name__=="__main__":
    if sys.argv[1:]==["--capture"]:
        collect()
    elif sys.argv[1:]==["--private-check"]:
        require(local()==recorded(),"guest record")
        print("Both private journals match public summaries")
    elif not sys.argv[1:]:
        print(recorded()["status"])
    else:
        raise SystemExit("No arguments for offline verification")
