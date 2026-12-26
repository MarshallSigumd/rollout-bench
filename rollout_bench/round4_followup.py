"""Separately frozen follow-up for the two fourth-round trade-offs."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from .bench import json_file
from .round3_audit import require
from .study3 import ROOT, digest
from .study4 import cases4, run


def settings(design="refinement"):
    name = {"refinement":"round4_followup.json", "release":"round4_wave.json"}[design]
    return json.loads((ROOT/"configs"/name).read_bytes())


def jobs(design="refinement"):
    return settings(design)["jobs"]


def workloads(design="refinement"):
    c = cases4()
    names = {k for job in jobs(design) for k in job["cases"]}
    c["mixed_reverse"] = dict(c["mixed_c8"], name="mixed_reverse",
                              description="相同预算集合，反向分配长度档",
                              output_tokens=c["mixed_c8"]["output_tokens"][::-1])
    c["tool_long"] = dict(c["multi_eos"], name="tool_long", fixed=True,
                          description="计算器两轮，生成上限 64 和 192，固定长度")
    return {k:c[k] for k in sorted(names)}


def protocol(design="refinement"):
    return dict(settings=settings(design), cases=workloads(design), **{
        name:digest((ROOT/"rollout_bench"/(name+".py")).read_text(encoding="utf-8"))
        for name in ("adaptive","wave" if design=="release" else "balanced")})


def collect(path, design="refinement"):
    path.mkdir(parents=True,exist_ok=False)
    frozen = protocol(design)
    json_file(path/"protocol.json",frozen)
    for item in jobs(design):
        cfg = item.copy()
        name = cfg.pop("job")
        cases = [frozen["cases"][k] for k in cfg.pop("cases")]
        print("START",name,flush=True)
        run(path/name,cases=cases,**cfg)
        print("END",name,flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("path",type=Path)
    p.add_argument("--collect",action="store_true")
    p.add_argument("--wave",action="store_true",help="Separate release-time validation")
    p.add_argument("--publish",type=Path)
    p.add_argument("--decode",action="store_true")
    args = p.parse_args()
    design = "release" if args.wave else "refinement"
    if args.collect:
        collect(args.path, design)
    if args.publish or not args.collect:
        from .round4_extra_stats import archive
        require(json.loads((args.path/"protocol.json").read_bytes())==protocol(design),"changed protocol")
        archive(args.path,args.publish,args.decode,design)


if __name__ == "__main__":
    main()
