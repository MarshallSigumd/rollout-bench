"""Offline-only R10 verification. No commands for live probes, model work or drawing lots."""
from __future__ import annotations
import argparse
from collections import Counter
import gzip
import json
from pathlib import Path
import sys
from .lock10 import ROOT, OUT, FROZEN, read, encoded, verify, sha, publish, require, rel
from . import figures10, page10, verify10, idle10, idle10_guest

INVENTORY = OUT/"sha256.txt"
DELIVERY = OUT/"delivery.json"
GATES = OUT/"admission.json"


def seals():
    n = 0
    for file in FROZEN.glob("*.json"):
        verify(file.stem)
        n+=1
    require(n==9,"seals")
    print("verified",n,"implementation, input and errata seals")


def decision():
    from .observer10_verify import verify as check_observer
    seal = read(OUT/"design/receipt.json")
    measured = read(OUT/"design/rules.json")["measured"]
    factor = read(OUT/"factor/summary.json")
    host,guest = idle10.check(),idle10_guest.recorded()
    report=check_observer(False)
    rows=json.loads(gzip.decompress((OUT/"observer/receipts.json.gz").read_bytes()))
    require(report["total"]==report["matched"]==len(rows)==191 and not report["device_qualified"],
            "observer classification")
    require(not seal["counts"]["draws"] and not seal["counts"]["services"]
            and seal["selected_questions"] is None,"design only")
    require(not host["bridge_verified"] and not host["supported_enumeration"] and
            not guest["independent_domain"] and not host["continuous_coverage"],"capability")
    trials = {}
    prerequisites = dict(cal=["device","authority"],aa=["cal"],dev=["aa","cal"],
                         p4=["cal","real_template_check"],confirm=["clean_aa","dev","new_questions",
                         "process_memory","device"])
    budget=dict(cal=(3,0),aa=(4,16),dev=(4,48),p4=(4,16),confirm=(16,64))
    for name,(n,tests) in budget.items():
        m=measured[name]
        require(m["started"]==0 and m["rate"] is None and m["total"]==n,"measured state")
        trials[name]=dict(status="not_admitted",missing=prerequisites[name],
            conditional_ceiling=dict(services=n,tests=tests,references=n*3,warmups=n*4),
            actual=dict(services=0,tests=0,references=0,warmups=0),rate=None,effect=None)
    require(all(sum(s["conditional_ceiling"][k] for s in trials.values())==v for k,v in
             dict(services=31,tests=144,references=93,warmups=124).items()),"ceiling")
    qualified={k:v["qualified"] for k,v in factor["fixed"].items()}
    return dict(scope="offline and idle telemetry only", evidence=read(OUT/"crosscheck.json")["observed"],
                mechanism_only=dict(qualified=qualified,min_per_source=2,
                                    retained=all(n>=2 for n in qualified.values())),
                workflow=dict(official_draws=0,selected_confirmation_questions=0,model_calls=0,
                    defaults_changed=False,gpu_load_control="not_admitted",extra_runs=0),
                cpu_fixture=dict(cases=len(rows),outcomes=dict(Counter(r["observed"] for r in rows)),
                    restarts_disagree=report["restart_disagreements"],false_sends=report["false_sends"],
                    raw_returns=sum(len(r["raw"]) for r in rows),
                    unknown=sum(len(r["unknown"]) for r in rows),
                    retained_verification_failure="observer/verification-v1.json"),
                device=dict(qualified=False, bridge_verified=False,
                    supported_complete_enumeration=False,exclusive=None, continuous_proof=False,
                    attempts=[host["journal"]["digest"], guest["journal"]["digest"]]),
                stages=trials, recommendation="no live claims or deployment; review new evidence separately")


def compare(folder, data):
    for k,b in data.items():
        require((folder/k).read_bytes()==b, "difference "+str(folder.name)+"/"+k)
    print(folder.name,len(data),"artifacts match")


def check(full=False):
    from . import design10
    seals()
    if full:
        from . import actual10_refs, actual10, factor10, transfer10
        compare(OUT/"actual",actual10_refs.run(actual10.build))
        compare(OUT/"factor",factor10.build())
        compare(OUT/"exploration",transfer10.build())
    require(read(OUT/"crosscheck.json")==verify10.receipt(),"client and physical join")
    print("80 observed windows, 640 returns, 1008 contrasts and 252 strata matched")
    design10.run(False)
    require(encoded(decision())==GATES.read_bytes(),"admission drift")
    figures10.run()
    page10.run()
    print("all GPU-dependent outcomes remain undefined")


def files():
    return sorted(p for p in OUT.rglob("*") if p.is_file() and p!=INVENTORY)


def verify_delivery():
    idx={k:h for h,k in (s.split("  ",1) for s in INVENTORY.read_text("utf8").splitlines())}
    require(len(idx)==len(INVENTORY.read_text("utf8").splitlines()) and set(idx)=={
        p.relative_to(OUT).as_posix() for p in files()},"output membership")
    for name,h in idx.items():
        require(sha(OUT/name)==h,name)
    bundle=read(DELIVERY)
    require(rel(Path(__file__)) in bundle["files"],"reader missing")
    for name,h in bundle["files"].items():
        require(sha(ROOT/name)==h, name)
    print(len(idx),"archive hashes and",len(bundle["files"]),"code, test and document hashes")


def seal_delivery():
    sources=[ROOT/"tests/round10-view.cjs",ROOT/"docs/round11-plan.md",ROOT/"docs/round10.md"]
    for pattern in ("rollout_bench/*10*.py","tests/test_*10*.py","docs/round10-*.md"):
        sources.extend(p for p in ROOT.glob(pattern) if p.name!="round10-plan.md")
    require(not DELIVERY.exists() and not INVENTORY.exists(),"archive already sealed")
    publish(DELIVERY,encoded(dict(scope="R10 CPU-only",base=sha(FROZEN/"base.json"),
        python=sys.version.split()[0],files={rel(p):sha(p) for p in sorted(sources)})))
    publish(INVENTORY,"".join(sha(p)+"  "+p.relative_to(OUT).as_posix()+"\n" for p in files()).encode())
    verify_delivery()


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--full",action="store_true",help="also regenerate archived histories in RAM")
    opts=parser.parse_args()
    verify_delivery()
    check(opts.full)
