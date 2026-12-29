"""Summarize the executed, stopped and gated R7 arms. No model imports or network."""
from collections import Counter, defaultdict
from datetime import datetime
from statistics import median
import argparse

from .archive5 import add, table
from .audit7 import OUT
from .comparisons7 import read_csv
from .study7 import DEST, ROOT, digest, read, require, sha, verify, write

GATES = DEST/"gates"
ORDER = ("cal base early observation scope first width cross predict unequal wait "
         "group group_off arrival negative feedback pool128 pool212 pool511 apc_off cal_smol smol").split()
SECONDARY = set("group group_off arrival negative pool128 pool212 pool511 apc_off smol".split())
BOUNDARIES = "early observation scope first width cross unequal wait".split()


def summarize(stage):
    directory = OUT/stage
    counts = read(directory/"audit.json")
    windows = read_csv(directory/"windows.csv")
    trials = [w for w in windows if w["role"]=="test"]
    launches = read_csv(directory/"launches.csv")
    gate = read(GATES/(stage+".json"))
    flags = Counter(f for l in launches for f in l["flags"].split("|") if f)
    require(len(launches)==counts["launches"] and len(windows)==counts["windows"] and
            len(trials)==counts["tests"] and len(windows)-len(trials)==3*len(launches),"coverage")
    require(all(int(w["planned_requests"])==int(w["successful_requests"])==int(w["requests"])
                and int(w["failed_requests"])==int(w["skipped_requests"])==0
                and int(w["planned_trajectories"])==int(w["completed_trajectories"])
                and (w["fixed"]=="False" or w["output_tokens"]==w["budget_tokens"])
                for w in windows),"budget or completion failure")
    if trials:
        require(gate["passed"] and all(gate[k]==counts[j] for k,j in
                (("tests","tests"),("calls","calls"),("tokens","outputs"))),"stage receipt")
        require(sum(int(t["requests"]) for t in trials)==counts["calls"] and
                sum(int(t["output_tokens"]) for t in trials)==counts["outputs"],"window totals")
        permit = read(GATES/("permit-"+stage+".json"))
        require(permit["passed"] and len(launches)==len(gate["proofs"])
                and all(gate["proofs"][r["job"]+"/"+r["attempt"]]==
                        sha(DEST/r["job"]/r["attempt"]/"checked.json") for r in launches),
                "start permission or checked receipts")
        if "driver" in permit:
            require(sha(ROOT/"rollout_bench"/"campaign7.py")==permit["driver"],"driver changed")
    else:
        require(stage.startswith("cal") and len(launches)==3 and
                [float(l["drift"]) for l in launches]==gate["drift"] and
                gate["passed"]==(sum(abs(v)<=0.1 for v in gate["drift"])>=2),"calibration")
    require(all(len(list((DEST/l["job"]).glob("attempt-*")))==1 and
                l["attempt"]=="attempt-000" for l in launches),"check interrupted attempts separately")
    return dict(counts,model=windows[0]["model"],pool=windows[0]["pool"],apc=windows[0]["apc"],
                references=len(windows)-len(trials),fixed=sum(w["fixed"]=="True" for w in trials),
                fixed_calls=sum(int(w["requests"]) for w in trials if w["fixed"]=="True"),
                fixed_outputs=sum(int(w["output_tokens"]) for w in trials if w["fixed"]=="True"),
                reference_calls=sum(int(w["requests"]) for w in windows if w["role"]!="test"),
                reference_outputs=sum(int(w["output_tokens"]) for w in windows if w["role"]!="test"),
                budget=sum(int(w["budget_tokens"]) for w in trials),
                length=sum(int(w["length"]) for w in trials),
                stop_at_cap=sum(int(w["stop_at_cap"]) for w in trials),
                preempt=sum(int(w["scheduler_preemptions"]) for w in trials),
                replay=sum(int(w["rescheduled_tokens"]) for w in trials),
                unmarked=sum(not r["flags"] for r in launches),flags=dict(sorted(flags.items())),
                external=sum(int(r["external"]) for r in launches),
                unknown=sum(int(r["unknown"]) for r in launches),
                checks=sum(int(r["checks"]) for r in launches),
                missing_process_mib=sum(int(r["missing_proc"]) for r in launches),
                warning_windows=sum(w["warnings"]!="[]" for w in windows),
                begin=min(l["utc"] for l in launches),end=max(l["end"] for l in launches),
                test_s=sum(float(w["makespan_s"]) for w in trials),
                reference_s=sum(float(w["makespan_s"]) for w in windows if w["role"]!="test"),
                run_s=sum(float(l["duration"]) for l in launches))


def targets(stage):
    groups = defaultdict(list)
    for row in read_csv(OUT/stage/"targets.csv"):
        groups[row["arm"]].append(row)
    return {k:dict(total=len(g),passed=sum(r["point"]=="True" for r in g),
                   interval=sum(r["interval"]=="True" for r in g),
                   missed=[[r["case"],r["control"],r["metric"]] for r in g if r["point"]!="True"])
            for k,g in groups.items()}


def route_checks(stages):
    comparisons = []
    for stage in stages:
        if stage not in SECONDARY-{"group","group_off","arrival"}:
            continue
        routes = read_csv(OUT/stage/"route.csv")
        pairs = read_csv(OUT/stage/"route_pairs.csv")
        windows = read_csv(OUT/stage/"windows.csv")
        for effect in read_csv(OUT/stage/"effects.csv"):
            if effect["metric"]!="output_tokens_s":
                continue
            c,a,b = (effect[k] for k in ("case","arm","control"))
            tests = [r for r in windows if r["case"]==c and r["role"]=="test"]
            matches = [r for r in pairs if r["case"]==c and r["arm"]==a and r["control"]==b]
            require(len(matches)==int(effect["n"])==4,"route matches")
            row = {k:effect[k] for k in ("stage","case","arm","control","n","estimate","lo","hi",
                   "worst","clean_n","clean","forward","reverse","corrected")}
            for tag,arm in (("arm",a),("control",b)):
                samples = [r for r in tests if r["strategy"]==arm]
                require(len(samples)==4,"unbalanced controls")
                row[tag+"_routes"] = sorted({r["route"] or arm for r in routes
                                            if r["case"]==c and r["arm"]==arm})
                for key in ("steps","output_tokens_s","makespan_s","decisions_ms"):
                    row[tag+"_"+key] = median(float(r[key]) for r in samples)
                for key in ("scheduler_preemptions","rescheduled_tokens"):
                    row[tag+"_"+key] = sum(int(r[key]) for r in samples)
            for key in ("same_submissions","same_first_schedule","identical_engine_work"):
                row[key] = sum(int(r[key]) for r in matches)
            for key in ("decision_ms","makespan_ms"):
                row[key+"_delta"] = median(float(r[key]) for r in matches)
            comparisons.append(row)
    return comparisons


def total(rows):
    sums = {k:sum(r[k] for r in rows)
            for k in rows[0] if isinstance(rows[0][k],(float,int)) and k!="pool"}
    sums["span_s"] = (datetime.fromisoformat(max(r["end"] for r in rows))-
                      datetime.fromisoformat(min(r["begin"] for r in rows))).total_seconds()
    return sums


def finish():
    p = verify()
    order = ORDER if read(GATES/"cal_smol.json")["passed"] else ORDER[:-1]
    rows = [summarize(stage) for stage in order]
    require(set(order)=={f.parent.name for f in OUT.glob("*/audit.json")},"unexpected stage")
    require(sum(r["launches"] for r in rows)==len(list(DEST.glob("*/attempt-*"))),"attempt count")
    require(sum(r["windows"] for r in rows)==len(list(DEST.glob("*/attempt-*/raw/*.json.gz"))),"raw count")
    dev = read(GATES/"development.json")
    require(not dev["passed"] and not any((DEST/(s+"-00")).exists()
            for s in ("confirm","matched","heldout","cal_large","large","extra")),"development stop")
    p2,p3 = targets("group"),targets("arrival")
    require(len(p3)==5 and all(v["total"]==9 for v in p3.values()),"arrival criteria")
    large = read_csv(OUT/"large-routes.csv")
    require(len(large)==8 and not any(x["branches_reachable"]=="True" for x in large),"3B routes")
    tests = [r for r in rows if r["tests"]]
    require(len(read_csv(OUT/"feedback"/"reviewed_identity.csv"))==64,"feedback review")
    decode = read(DEST/"analysis"/"tokenizers.json")
    require(len(decode["windows"])==sum(r["windows"] for r in rows) and
            sum(decode["calls"].values())==sum(r["calls"]+r["reference_calls"] for r in rows),
            "tokenizer coverage")
    stops = {s:"P1 development failed" for s in ("confirm","matched","heldout")}
    stops.update({s:"no confirmed 0.5B winner or reachable new return route"
                  for s in ("cal_large","large","extra")})
    for stage in ("morder","mreverse"):
        gate = read(GATES/("permit-"+stage+".json"))
        require(not gate["passed"] and not (DEST/(stage+"-00")).exists(),"prediction gate")
        stops[stage]="M cannot be distinguished from every simple control"
    if order[-1]!="smol":
        stops["smol"]="calibration failed"
    table(OUT/"overview.csv",rows)
    table(OUT/"controls.csv",route_checks(order))
    write(OUT/"verdict.json",dict(protocol=digest(p),all=total(rows),measurement=total(tests),
          candidate=dev["candidate"],strongest=dev["strongest"],promote=dev["passed"],
          failed_development_checks=[x for x in dev["criteria"] if not x["passed"]],
          grouped=p2,arrival=p3,stopped=stops,aborted_attempts=0,
          limits="Exploratory comparison within launches only. All attempts and flagged starts retained."))


def inventory():
    files = sorted((p for p in DEST.rglob("*") if p.is_file() and p.suffix!=".log"
                    and p!=DEST/"sha256.txt"),key=lambda p:p.relative_to(DEST).as_posix())
    data = "".join(sha(f)+"  "+f.relative_to(DEST).as_posix()+"\n" for f in files)
    add(DEST/"sha256.txt",data.encode("utf8"))
    print("Fingerprinted",len(files),"experiment files")


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inventory",action="store_true")
    args = parser.parse_args()
    finish()
    if args.inventory:
        inventory()
