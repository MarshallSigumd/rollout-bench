"""Independent CPU reconstruction of the fourth-round inputs, dispatch and cache history."""
from __future__ import annotations

import argparse
import hashlib
import json
import tempfile
from collections import defaultdict
from pathlib import Path

from .bench import csv_file, json_file
from .decision_check import check_decisions
from .execute4 import matrix
from .local import HOME, MODELS
from .round3_audit import analyze, decode, realized_plan, require, verify_plan
from .round4_data import freeze4
from .round4_predict import CORE, check_core
from .round4_probe import analyze_blocks
from .runner import percentile, summarize
from .scheduler_stats import read_stats
from .study3 import ROOT, digest, load, save, scenario
from .study4 import cases4, windows4


def validate_protocol(path):
    item = json.loads((path/"protocol.json").read_bytes())
    expected = digest((ROOT/"rollout_bench"/"adaptive.py").read_text(encoding="utf-8"))
    require(item == dict(campaign=matrix(), cases=cases4(), scheduler=expected),
            "campaign or adaptive code differs from frozen protocol")


def preflight(folder, meta, plans):
    if meta["design"] in ("refinement", "release"):
        from .round4_followup import jobs, workloads
        specs, definitions = jobs(meta["design"]), workloads(meta["design"])
    else:
        specs, definitions = matrix()["jobs"], cases4()
    spec = next(job for job in specs if job["job"] == folder.name)
    for k,v in dict(model="qwen", pool=148, apc="on", probe="block").items():
        require(meta[k] == spec.get(k, v), "changed "+k)
    require(all(meta[k] == spec[k] for k in ("design","repeats")) and
            meta["cases"] == [definitions[c] for c in spec["cases"]], "schedule")
    require(meta["seed"] == 42 and meta["temperature"] == .8 and meta["top_p"] == .95
            and meta["warmups"] == 4 and meta["packages"]["vllm"] == "0.12.0" and
            (meta["service_model"],meta["model_revision"]) == MODELS[meta["model"]],
            "sampling or model")
    flags = meta["flags"]
    for k,v in {"--block-size":"16", "--max-model-len":"2048", "--dtype":"half",
                "--kv-cache-memory-bytes":str(meta["kv_budget_bytes"]), "--swap-space":"0",
                "--max-num-seqs":"16", "--max-num-batched-tokens":"2048"}.items():
        require(flags[flags.index(k)+1] == v, "engine flags: "+k)
    require(("--enable-prefix-caching" in flags) == (meta["apc"] == "on") and
            "--no-async-scheduling" in flags, "APC or scheduler")
    cls = flags[flags.index("--scheduler-cls")+1] if "--scheduler-cls" in flags else None
    require(cls == {"block":"rollout_bench.round4_probe.BlockScheduler",
                    "end":"rollout_bench.scheduler.MeasuredScheduler","stock":None}[meta["probe"]],
            "probe selection")
    require(digest(plans) == meta["plans_hash"] and set(plans) == set(spec["cases"]),
            "changed plans")
    for case in meta["cases"]:
        plan = plans[case["name"]]
        verify_plan(case, plan, meta["seed"])
        if case["name"] in CORE:
            check_core(meta, case, plan)


def light(meta, case, plan, raw):
    """Uninstrumented/end-only controls cannot expose step or block metrics."""
    check_decisions(plan, case, raw["repeat"], raw["strategy"], meta["pool"], meta["apc"], raw)
    calls = raw["requests"]
    _, row = summarize(scenario(case), calls, raw["duration"])
    require(all(c["finish_reason"] == "length" and c["budget"] == c["output_tokens"]
                for c in calls) and raw["duration"] == max(c["end_s"] for c in calls),
            "calibration work")
    require(not raw["steps"] and bool(raw["scheduler"]) == (meta["probe"] == "end"),
            "calibration log")
    if raw["scheduler"]:
        counts = read_stats(raw["scheduler"].encode(), 0, len(calls))
        require(not counts.pop("scheduler_warnings") and
                counts["scheduler_preemptions"] == raw["server"]["preemptions"], "end-only counts")
        row.update(counts)
    row.update(raw["server"])
    row.update({k:raw[k] for k in ("repeat","strategy","plan_hash","window","cache_salt")})
    row.update(audit_pass=True, fixed=True, budget_tokens=sum(sum(s["budgets"]) for s in plan),
               capped=len(calls), stopped=0, model=meta["model"], pool=meta["pool"], apc=meta["apc"],
               memory_stall_fraction=raw["pressure"].get("memory_full_us",0)/1e6/raw["duration"])
    return row, [], calls


def derive(folder, meta, case, plan, raw, answers):
    require(raw.get("overlap", False) == (meta["design"] in ("main", "ablation", "refinement", "release"))
            or meta["design"] == "calibration", "history policy")
    if meta["probe"] == "block":
        row, series, calls = analyze(meta, case, plan, raw, answers)
        blocks, history = analyze_blocks(raw)
        row.update(blocks)
        require(sum(b["tokens"] for b in history if b["outcome"].endswith("_miss")) ==
                (row["history_refill_tokens"] or 0), "unexplained refill")
        require(row["block_history_hit_tokens"] + (row["history_refill_tokens"] or 0) ==
                row["history_tokens"], "incomplete history")
        require(row["kv_active_blocks_peak"] <= meta["pool"], "physical peak")
        row.update(output_per_step=row["output_tokens"]/row["scheduled_steps"],
                   steps_s=row["scheduled_steps"]/row["makespan_s"])
    else:
        row, series, calls = light(meta, case, plan, raw)
        history = []
    require(row["requests"] == row["planned_requests"] == row["successful_requests"]
            and row["completed_trajectories"] == len(plan)
            and row["generation_tokens"] == row["output_tokens"]
            and row["prompt_tokens"] == row["input_tokens"] and
            row["kv_blocks_per_engine"] == meta["pool"]+1, "service totals")
    if case["fixed"]:
        require(row["output_tokens"] == row["budget_tokens"] and row["capped"] == len(calls),
                "incomplete budget")
    device = raw["device_before"]
    row.update(job=folder.name, design=meta["design"], probe=meta["probe"],
               client_cpu_ms=raw["client_cpu_ns"]/1e6,
               gpu_clock_mhz=device.get("clocks.sm"), gpu_temperature_c=device.get("temperature.gpu"),
               gpu_power_w=device.get("power.draw"))
    row.setdefault("reasons", {})
    row.setdefault("route", None)
    row.setdefault("max_bypassed", None)
    # Record first- and final-turn format copying separately from correctness.
    if case["kind"] == "feedback":
        from .feedback import judge
        def copy17(s):
            return int(judge(s,"17") == "correct")
        row["first_copy17"] = sum(copy17(r["first_text"]) for r in calls if r["turn"] == 1)
        row["last_copy17"] = sum(copy17(a["text"]) for a in answers.values())
        row["last_format_errors"] = sum(judge(answers[p["id"]]["text"],p["reference"]) == "format"
                                       for p in plan)
    selections = {}
    decisions = []
    for i, d in enumerate(raw["trace"]["decisions"]):
        detail = d.get("detail", {})
        if d["chosen"] is not None:
            selections[d["chosen"], d["turn"]] = detail
        decisions.append(dict(window=raw["window"], number=i+1, waiting=d["waiting"],
                              active=len(d["active"]), selected=d["chosen"], turn=d["turn"],
                              at_ms=round(1000*(d["ns"]/1e9-raw["trace"]["zero"]),4),
                              cost_us=d["cost_ns"]/1000, **detail))
    groups = defaultdict(list)
    for c in calls:
        c.update(window=raw["window"], bypassed=selections[c["trajectory"],c["turn"]].get("bypassed"))
        if c["turn"] == scenario(case).turns:
            groups[c["group"]].append(c["end_s"])
    finish = [dict(window=raw["window"], group=g, last_s=max(t), spread_s=max(t)-min(t))
              for g,t in sorted(groups.items())]
    row["group_span_p95_ms"] = percentile([g["spread_s"]*1000 for g in finish], .95)
    row["max_queue_ms"] = max(r["client_queue_ms"] for r in calls)
    if case["kind"] == "synthetic":
        short = min(c["budget"] for c in calls)
        row["short_queue_p95_ms"] = percentile([c["client_queue_ms"] for c in calls
                                                 if c["budget"] == short], .95)
    return row, series, calls, [dict(window=raw["window"],**b) for b in history], decisions, finish


def audit(folder, *, write=False, tokenizer_check=False):
    folder = Path(folder)
    meta = json.loads((folder/"manifest.json").read_bytes())
    plans = load(folder/"plans.json.gz")
    preflight(folder, meta, plans)
    tokenizer = None
    if write or tokenizer_check:
        from tokenizers import Tokenizer
        args = argparse.Namespace(model_dir=HOME/"models"/meta["service_model"], seed=meta["seed"])
        require(digest(freeze4(args, meta["cases"])) == meta["plans_hash"], "native tokenizer mismatch")
        tokenizer = Tokenizer.from_file(str(args.model_dir/"tokenizer.json"))
    full = meta["probe"] == "block"
    wanted = list(windows4(meta))
    require({name+".json.gz" for *_,name in wanted} == {p.name for p in (folder/"raw").iterdir()},
            "missing or extra captures")
    answers = {} if write or not full else load(folder/"answers.json.gz")
    series, rows, calls, blocks, decisions, groups = {}, [], [], [], [], []
    salts = set()
    for case, repeat, arm, name in wanted:
        path = folder/"raw"/(name+".json.gz")
        try:
            raw = load(path)
            plan = plans[case["name"]]
            require((raw["window"],raw["repeat"],raw["strategy"]) == (name,repeat,arm)
                    and raw["plan_hash"] == digest(plan) and raw["cache_salt"] not in salts,
                    "capture, arm, plan or cache isolation")
            salts.add(raw["cache_salt"])
            if full and tokenizer:
                if case["kind"] == "feedback":
                    realized_plan(raw, plan, tokenizer)
                actual = decode(raw, plan, tokenizer)
                if write:
                    answers[name] = actual
                else:
                    require(actual == answers[name], "decoded answers")
            row, series[name], req, hist, dec, grp = derive(folder,meta,case,plan,raw,answers.get(name))
            row["raw_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
            rows.append(row)
            calls.extend(req)
            blocks.extend(hist)
            decisions.extend(dec)
            groups.extend(grp)
        except Exception as ex:
            raise ValueError(f"{path}: {ex}") from ex
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        for filename, items in (("requests",calls), ("decisions",decisions),
                                ("groups",groups), ("history",blocks)):
            if items:
                csv_file(tmp/(filename+".csv"),items)
        json_file(tmp/"summary.json",rows)
        if full:
            require(set(answers) == set(series), "answer keys")
            save(tmp/"answers.json.gz",answers)
            save(tmp/"timeline.json.gz",series)
        for src in tmp.iterdir():
            dest = folder/src.name
            if write and not dest.exists():
                with dest.open("xb") as f:
                    f.write(src.read_bytes())
            elif src.suffix == ".gz":
                require(load(src)==load(dest), "archive mismatch "+src.name)
            else:
                require(dest.read_bytes()==src.read_bytes(), "table mismatch "+src.name)
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folders", nargs="+", type=Path)
    p.add_argument("--write", action="store_true")
    p.add_argument("--decode", action="store_true")
    args = p.parse_args()
    for folder in args.folders:
        rows = audit(folder,write=args.write,tokenizer_check=args.decode)
        print("Verified",folder.name,len(rows),sum(r["requests"] for r in rows),
              sum(r["output_tokens"] for r in rows),flush=True)


if __name__ == "__main__":
    main()
