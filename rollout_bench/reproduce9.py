"""Verify the published round from local bytes. No network, model or inference."""
from __future__ import annotations
import argparse
import gzip
import json
import os
from pathlib import Path
from collections import Counter

from . import study8, study9, matrix9, feedback9, incident9, errata9, client9, replay9_r8, exhibit9
from .study7 import require, load, read, digest, sha
from .client9 import BASE

MANIFEST = BASE/"sha256.txt"


def inventory(base):
    lines = (base/"sha256.txt").read_text(encoding="utf-8").splitlines()
    entries = {}
    for line in lines:
        checksum,k = line.split("  ",1)
        path = base/k
        require(len(checksum)==64 and k not in entries and path.resolve().is_relative_to(base.resolve())
                and not path.is_symlink() and sha(path)==checksum,"archived bytes "+k)
        entries[k] = checksum
    return entries


def inputs(p,q):
    for c,case in p["cases"].items():
        data = q[c]
        if case["kind"]=="feedback":
            require(feedback9._lengths(case,data)==p["geometry"][c]["lengths"],"P4 lengths")
        elif c not in ("four","long_tool"):
            require(matrix9.matrix8.geometry(data,480)==p["geometry"][c],"geometry")
    source = read(study9.PLAN/"selection.json")
    new = [json.loads(b) for b in study9.HELD.read_bytes().splitlines()]
    require([v[0] for v in source["log"] if v[1]=="accepted"]==[z["line"] for z in new]
            and len(new)==64 and source["accepted"]==64,"new items")
    for k in range(16):
        group = new[4*k:4*k+4]
        for prefix in ("fixed","rotate"):
            c = f"{prefix}_new{k:02d}"
            require(Counter(t["source_line"] for t in q[c])==Counter([z["line"] for z in group]*2),
                    "locked problem allocation")
    require(digest(p["jobs"])==digest(matrix9.design(read(study9.PLAN/"draw.json"))),"draw")
    return len(new)


def full():
    errata9.run(True)
    client9.r8()
    for name,data in replay9_r8.build().items():
        original = (replay9_r8.TARGET/name).read_bytes()
        if name.endswith(".gz"):
            # Different zlib versions can encode the same ordered trace differently.
            require(gzip.decompress(original)==gzip.decompress(data),"physical events "+name)
        elif name!="sha256.txt":
            require(original==data,"physical evidence "+name)
    require(len(inventory(replay9_r8.TARGET))==8,"offline recovery inventory")
    print("R8 replay OK | 80 windows, 72 bounds, 8 duplicate-path controls, 3402 enumerations")
    exhibit9.build(check=True)
    print("R9 receipts, per-step observations, paired tables, chart and interactive page OK")


def tokenizer_check(p,q):
    os.environ["USE_TORCH"]="0"
    from transformers import AutoTokenizer
    path = study9.engine6.HOME/"models"/p["models"]["qwen"]["name"]
    require(sha(path/"tokenizer.json")==p["models"]["qwen"]["files"]["tokenizer.json"],"tokenizer")
    tok = AutoTokenizer.from_pretrained(path,local_files_only=True)
    calls = [json.loads(b) for b in study9.HELD.read_bytes().splitlines()]
    c,plans,geo = matrix9.inputs(tok,calls)
    require(digest(c)==digest(p["cases"]) and digest(plans)==digest(q)
            and digest(geo)==digest(p["geometry"]),"tokenization")
    print("R9 exact tokenizer OK | 59 plans, no model load")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--full",action="store_true",help="also rerun R8 state and physical replays")
    cli.add_argument("--tokenizer",action="store_true",help="rebuild prompts using the installed local tokenizer")
    args = cli.parse_args()
    names = inventory(BASE)
    files = {x.relative_to(BASE).as_posix() for x in BASE.rglob("*") if x.is_file() and x!=MANIFEST
             and x.suffix!=".log" and "fault" not in x.relative_to(BASE).parts}
    require(files==set(names),"R9 inventory coverage")
    p,q = study9.verify()
    require(digest(study8.verify()[0])==p["old"],"predecessor lock")
    count = inputs(p,q)
    cal,actual = incident9.recover(p,q)
    require(cal["references"]==3 and not cal["passed"] and cal["tests"]==0,"stopped sample")
    print("R9",digest(p),len(names),"files",count,"unused confirmation questions")
    print("Services attempted / complete:",cal["attempted"],cal["complete"],
          "| references / tests:",cal["references"],cal["tests"],"| gate CLOSED")
    if args.full:
        require(len(inventory(study8.ROOT8))==344,"R8 archive")
        full()
    if args.tokenizer:
        tokenizer_check(p,q)


if __name__=="__main__":
    main()
