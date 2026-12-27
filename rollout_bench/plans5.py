"""Frozen task catalog. Fixed workload sizes never depend on admission decisions."""
from __future__ import annotations

import json
import random
from dataclasses import asdict

from .round3_data import build_task, _align, _records
from .round4_data import plan_for4
from .study3 import ROOT
from .study4 import cases4
from .workloads import Scenario, build_workload, observation_ids

CONFIG = ROOT/"configs"
MODELS5 = json.loads((CONFIG/"round5_models.json").read_text())
BIG = "qwen3b"


def catalog():
    cases = cases4()
    def extra(k, base, **changes):
        cases[k] = dict(cases[base], **changes, name=k, description=k)
    extra("long_tool", "multi_eos", fixed=True)
    extra("wait80", "tool_wait", tool_wait_ms=80)
    extra("wait1000", "tool_wait", tool_wait_ms=1000)
    extra("jitter", "tool_wait", waits=[0,80,250,1000,250,80,1000,0])
    extra("stream_front", "mixed_c8", arrivals=[0,0,0,0,50,100,150,250],
          output_tokens=[256,192,64,192,64,128,64,64])
    extra("stream_tail", "stream_front", output_tokens=[64,64,128,64,192,64,192,256])
    extra("mixed_odd", "mixed_c8", output_tokens=[256,64,192,128,256,64,128,64],
          lengths=[256,288,240,304,240,304,272,272])
    for name in ("plain", "arith_dev", "arith_eval"):
        extra(name, "verify", format5=name)
    for s in json.loads((CONFIG/"scale-qwen15.json").read_text())["scenarios"]:
        cases[s["name"]] = dict(s, kind="scale", fixed=True, ordering="grouped")
    extra("gsm_c32", "shared_c32", kind="gsm", ordering="interleaved")
    return cases


def spec5(c):
    return Scenario(c["name"], c["groups"], c["samples_per_prompt"], c["concurrency"],
                    c["prompt_tokens"] or 1, c["output_tokens"],
                    c.get("turns", 2 if c["kind"] in ("tool","feedback") else 1),
                    c.get("tool_wait_ms",0), c.get("shared_prefix_tokens",0))


def plan5(c, tok, context, seed=42):
    spec = spec5(c)
    encode = lambda text: list(tok.encode(text, add_special_tokens=False))
    if c["kind"] == "scale":
        plan = [dict(**asdict(t), observations=[observation_ids(t,j,encode)
                     for j in range(1, spec.turns)], reference=None, source="inventory")
                for t in build_workload(spec, seed, encode)]
    elif c["kind"] == "gsm":
        plan = []
        for i in range(spec.groups):
            task = build_task(tok, "math", i, spec.prompt_tokens)
            task.pop("observation_ids")
            for j in range(spec.samples_per_prompt):
                plan.append(dict(task, group_id=f"g{i:04d}", id=f"g{i:04d}-s{j:03d}",
                            sample_id=j, budgets=spec.output_tokens, seed=seed+len(plan),
                            observations=[]))
        plan.sort(key=lambda p: (p["sample_id"],p["group_id"]))
    else:
        plan = plan_for4(c,tok,seed)
    if c.get("lengths"):
        for p, n in zip(plan,c["lengths"],strict=True):
            variant = Scenario(spec.name,spec.groups,spec.samples_per_prompt,
                               spec.concurrency,n,spec.output_tokens)
            p["prompt_ids"] = next(t.prompt_ids for t in build_workload(variant,seed,encode)
                                    if t.id==p["id"])
    if "format5" in c:
        for p in plan:
            i = int(p["group_id"][1:])
            if c["format5"] == "plain":
                prompt = _records("test")[i]["question"]
            else:
                index = i + (4 if c["format5"]=="arith_eval" else 0)
                rng = random.Random(9011+index)
                a,b,d = rng.randrange(11,50),rng.randrange(5,15),rng.randrange(6,20)
                prompt = (f"There are {a} boxes with {b} pencils in each. "
                          f"After selling {d} pencils, how many remain?")
                p.update(source="procedural/inventory",source_line=index+1,reference=str(a*b-d))
            query = ("Q: "+prompt+"\nSolve the problem. On the final line write four hash signs "
                     "followed by a space and the numeric answer only. Use this format: #### <number>.")
            ids, demos, pad = _align(tok,query,spec.prompt_tokens,i)
            p.update(prompt_ids=ids,demonstration_lines=demos,alignment_tokens=pad)
    if len(plan)!=spec.groups*spec.samples_per_prompt:
        raise ValueError("Wrong sample count")
    for i,p in enumerate(plan):
        p.update(arrival_ms=c.get("arrivals",[0]*len(plan))[i],
                 wait_ms=c.get("waits",[spec.tool_wait_ms]*len(plan))[i])
        required=len(p["prompt_ids"])+sum(p["budgets"])+sum(map(len,p["observations"]))
        if required>context or len(p["budgets"])!=spec.turns:
            raise ValueError(f"{spec.name} requires {required} positions. No truncation.")
    return plan
