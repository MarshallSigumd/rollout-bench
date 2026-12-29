"""One-shot stage driver. Never crosses a research gate on elapsed time."""
from collections import Counter
from datetime import datetime
from pathlib import Path
import argparse
import json
import subprocess
import threading
from . import study7 as run
from .offline7 import BASE,DEST,reconstruct
from .round3_audit import require
from .round3_stats import read_records
from .study3 import digest,load
from .study5 import sha

GATES = DEST/"gates"
AUX = run.ROOT/"configs"/"round7_mechanisms.json"


def freeze_aux(p):
    spec = run.read(AUX)
    require(spec["parent"]==digest(p) and not (DEST/"base-00").exists(),"aux timing")
    run.write(GATES/"mechanisms.json",dict(at=now(),jobs=run.design(spec),config=sha(AUX),
        parent=digest(p),sources={k:sha(run.ROOT/"rollout_bench"/(k+".py"))
                                 for k in ("campaign7","feedback7","replay6")}))


def separate(p,stage):
    info = run.read(GATES/"mechanisms.json")
    require(info["config"]==sha(AUX) and info["parent"]==digest(p) and
            info["jobs"]==run.design(run.read(AUX)),"aux lock")
    q = dict(p,jobs=info["jobs"])
    require((GATES/"development.json").is_file() and run.read(GATES/"cal.json")["passed"],"protocol")
    proof = (run.read(DEST/"offline"/"pass.json")["changed_windows"]["Z"]
             if stage=="cross" else min(run.read(GATES/"prediction.json")[
                 "long160" if stage=="morder" else "long224"].values()))
    run.write(GATES/("permit-"+stage+".json"),dict(passed=proof>=2,support=proof,lock=digest(info)))
    if proof<2:
        return
    for j in info["jobs"].values():
        if j["series"]==stage:
            start(p,j)
    result = summarize(q,stage)
    require(result["tests"]==(32 if stage=="cross" else 16),"cross-over group")
    run.write(GATES/(stage+".json"),dict(result,passed=True,scope="diagnostic"))


def prediction(p):
    out = {}
    for case in ("long160","long224"):
        changed = {a:set() for a in ("L","S","T")}
        for path in sorted(DEST.glob("predict-*/attempt-*/raw/*-"+case+"-*.json.gz")):
            if not (path.parents[1]/"checked.json").exists():
                continue
            raw = load(path)
            for e in raw["trace"]["decisions"]:
                v = e["detail"].get("v7")
                if not v or raw["strategy"]!="M":
                    continue
                for a in changed:
                    if v["shadow"][a]!=e["index"]:
                        changed[a].add(raw["job"])
        out[case]={a:len(v) for a,v in changed.items()}
    run.write(GATES/"prediction.json",out)


def now():
    return run.engine6.utc()


def seconds(a,b):
    return (datetime.fromisoformat(b)-datetime.fromisoformat(a)).total_seconds()


def monitor(records,stop):
    # No process names, arguments or account data are stored.
    while not stop.is_set():
        try:
            output = subprocess.check_output(["nvidia-smi","--query-compute-apps=pid",
                                  "--format=csv,noheader,nounits"],text=True,timeout=4)
            external,unknown,count = 0,0,0
            for v in output.splitlines():
                if not v.strip():
                    continue
                count += 1
                f = Path("/proc")/v.strip()/"comm"
                if f.is_file():
                    external += int("VLLM" not in f.read_text().upper())
                else:
                    unknown += 1
            records.append([now(),count,external,unknown])
        except (OSError,subprocess.SubprocessError):
            records.append([now(),None,None,None])
        stop.wait(4)


def start(p,j):
    dest = DEST/j["id"]
    evidence = []
    stop = threading.Event()
    thread = threading.Thread(target=monitor,args=(evidence,stop),daemon=True)
    if not run.study6.remaining(j,dest)[-1]:
        thread.start()
        try:
            run.run(p,j)
        finally:
            stop.set()
            thread.join()
            if dest.exists():
                run.write(dest/f"overlap-{len(list(dest.glob('overlap-*.json'))):03d}.json",evidence)
    attempts = sorted(dest.glob("attempt-*"))
    q = attempts[-1]
    if not (q/"checked.json").exists():
        run.check_attempt(p,q)
    return q


def summarize(p,stage):
    all_rows,starts,proofs = [],[],{}
    for key,j in p["jobs"].items():
        if j["series"]!=stage:
            continue
        for folder in sorted((DEST/key).glob("attempt-*")):
            if not (folder/"finished.json").exists():
                continue
            rec = run.study6.record(folder)
            check = run.read(folder/"checked.json")
            rows = [r for r in check["rows"] if r["role"]=="test"]
            meta = run.read(folder/"manifest.json")
            starts.append(dict(id=key,attempt=folder.name,tests=len(rows),drift=rec["drift"],
                         start=meta["created_utc"],end=rec["end"],
                         elapsed=seconds(run.read(folder/"preflight.json")["utc"],rec["end"]),
                         ref_s=sum(x["duration"] for x in check["rows"] if x["role"]!="test"),
                         test_s=sum(x["duration"] for x in rows)))
            all_rows.extend(rows)
            proofs[str(folder.relative_to(DEST).as_posix())]=sha(folder/"checked.json")
    return dict(series=stage,starts=starts,tests=len(all_rows),total_s=sum(s["elapsed"] for s in starts),
                calls=sum(v["calls"] for v in all_rows),tokens=sum(v["tokens"] for v in all_rows),
                altered=sum(v["changed"] for v in all_rows),proofs=proofs)


def examine_base(p,first=False):
    result = summarize(p,"base")
    require(result["tests"]==8*(1 if first else 4) and result["tokens"]==2048*result["tests"]
            and result["calls"]==16*result["tests"],"missing baseline groups")
    windows = []
    for key in result["starts"]:
        parent = DEST/key["id"]/key["attempt"]
        q = run.read(parent/"checked.json")
        rows = {v["window"].split("-")[-1]:v for v in q["rows"] if v["role"]=="test"}
        f = parent/"raw"/(rows["L"]["window"]+".json.gz")
        raw = load(f)
        steps,done = read_records(raw["steps"].encode())
        ds = raw["trace"]["decisions"]
        change = next(((i,d) for i,d in enumerate(ds) if "v7" in d["detail"] and
                       d["detail"]["v7"]["validated"]!=d["index"]),None)
        info = dict(window=raw["window"],steps=len(steps),actual_change=bool(change),
                    original=rows["keep_root6"]["steps"],affinity=rows["affinity"]["steps"],
                    replay=rows["L"]["replay"],preempt=rows["L"]["preemptions"],
                    at_least_four=rows["L"]["four"],time=raw["duration"])
        if change:
            i,e = change
            pos = e["index"]
            require(pos is not None and e["detail"]["full"]<=148 and
                    not e["detail"]["v7"]["old_fit"] and len(e["active"])==3,"late guard")
            k = e["sample"]["step"]-steps[0]["step"]+1
            info.update(decision=i,prefix_steps=k,conditional_remaining=384,
                        conditional_floor=k+384,remaining=len(steps)-k,hard=e["detail"]["full"],
                        quote=e["detail"]["estimate"],live=e["active"],chosen=e["ready"][pos])
        windows.append(info)
    require(not any(r["preempt"] or r["replay"] for r in windows),"safety")
    result.update(windows=windows,decision="finish frozen baseline; do not expand late-only route",
                  passed=True,justification="full work, no unsafe releases; earlier legal third evaluated independently")
    return result


def flip_diagnostic():
    plans = load(run.FROZEN/"qwen.json.gz")
    results = {}
    for name in ("long160","long224"):
        first,delta = [],Counter()
        for path in sorted(BASE.glob("roots-*/attempt-000/raw/*-long_tool-*root6.json.gz")):
            raw = dict(load(path),case=name)
            common = {v["trajectory"]:v["output_ids"] for v in raw["tokens"] if v["turn"]==1}
            for r in reconstruct(raw,plans[name],common=common):
                s = r["shadow"]
                if len(r["live"])==3 and any(s[n]!=s["V"] for n in ("H","L","S","T","M")):
                    first.append(dict(source=raw["window"],decision=r["decision"],
                                 choices={k:s[k] for k in ("V","L","G","H","M","S","T")}))
                    delta.update(n for n in ("L","S","T") if s[n]!=s["M"])
                    break
        results[name] = dict(first=first,M_vs=dict(delta))
    return results


def permit(p,stage):
    j = next(j for j in p["jobs"].values() if j["series"]==stage)
    cal = {"qwen":"cal","smol":"cal_smol"}[j["model"]]
    cal_result = run.read(GATES/(cal+".json"))
    require(cal_result["passed"],"not calibrated")
    evidence = run.read(DEST/"offline"/"pass.json")
    require(evidence["unit"] and min(evidence["reachable"].values())>0,"no offline eligibility")
    reason = {"base":"supported late intervention with early fallback not needed",
              "early":"earlier supported intervention tested separately from late",
              "observation":"strict missing and third-only isolation",
              "scope":"protection extent, allowance and independent ordering",
              "first":"history scope and first-turn width",
              "width":"return caps and strict report policy in natural traffic",
              "predict":"late distributions: do not infer a prediction benefit from pooled data",
              "unequal":"test symmetry and prefix boundaries",
              "wait":"tool delay sensitivity"}.get(stage,"independent P2/P3/P4 route, not a substitute for P1")
    info = dict(series=stage,calibration=cal_result,decision=reason,passed=True,
                protocol=digest(p),driver=sha(Path(__file__)),offline=evidence,
                planned_windows=sum(len(g) for j in p["jobs"].values() if j["series"]==stage for g in j["groups"]))
    if stage=="early":
        require(run.read(GATES/"base.json")["passed"],"base unfinished")
    if stage in ("observation","scope","first","width","unequal","wait","predict"):
        require((GATES/"development.json").exists(),"freeze selection first")
    if stage=="predict":
        info["swap_offline"] = flip_diagnostic()
        require(all(v["first"] for v in info["swap_offline"].values()),"no support under swapped budgets")
    if stage in ("confirm","heldout","matched","large","extra"):
        raise ValueError("requires separate locked controller")
    run.write(GATES/("permit-"+stage+".json"),info)
    print("OPEN",stage,info["planned_windows"],reason,flush=True)


def execute(p,stage):
    if (GATES/(stage+".json")).exists():
        require(run.read(GATES/(stage+".json"))["passed"],"closed stage")
        return
    permit(p,stage)
    for name,j in p["jobs"].items():
        if j["series"]!=stage:
            continue
        start(p,j)
        if name=="base-00" and not (GATES/"base-first.json").exists():
            data = examine_base(p,True)
            run.write(GATES/"base-first.json",data)
            print("REVIEW",data["windows"],data["total_s"],flush=True)
    result = examine_base(p) if stage=="base" else summarize(p,stage)
    require(result["tests"]==run.read(GATES/("permit-"+stage+".json"))["planned_windows"],"missing paired rows")
    result.update(passed=True,scope="acquisition and safety; no recommendation")
    run.write(GATES/(stage+".json"),result)
    print("STAGE",stage,result["tests"],round(result["total_s"],1),flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("stages",nargs="+")
    args=cli.parse_args()
    protocol=run.verify()
    for stage in args.stages:
        if stage=="freeze_aux":
            freeze_aux(protocol)
        elif stage in ("cross","morder","mreverse"):
            separate(protocol,stage)
        elif stage=="cal_smol":
            run.calibrate(protocol,stage)
        else:
            execute(protocol,stage)
            if stage=="predict":
                prediction(protocol)
