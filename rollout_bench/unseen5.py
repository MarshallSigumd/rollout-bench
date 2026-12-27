"""Paired transfer to four new word problems, separate from every primary gate."""
from datetime import datetime, timezone
import argparse
import json
import os
from pathlib import Path

from .bench import json_file
from .local import HOME
from .round3_audit import require
from .round3_data import _align
from .study3 import ROOT, digest, save, load
from .study5 import run, sources, windows, sha


def freeze_new(original, out):
    os.environ["USE_TORCH"]="0"
    from transformers import AutoTokenizer
    original_protocol=json.loads((original/"protocol.json").read_bytes())
    require(original_protocol["sources"]==sources(),"main policy changed")
    cfg=json.loads((ROOT/"configs"/"round5_new.json").read_bytes())
    job=cfg["jobs"][0]
    geometry=dict(original_protocol["cases"]["four"],name="unseen",
                  description="Four unseen word problems, interleaved")
    model=original_protocol["models"]["qwen"]
    tok=AutoTokenizer.from_pretrained(HOME/"models"/model["name"],local_files_only=True)
    plan=load(original/"qwen.json.gz")["four"]
    require(digest(plan)==original_protocol["plans"]["qwen"]["four"],"original inputs changed")
    for p in plan:
        i=int(p["group_id"][1:])
        question,answer=cfg["questions"][i]
        query=f"Q: {question}\nThink step by step. End with #### <number>."
        ids,demos,pad=_align(tok,query,geometry["prompt_tokens"],i)
        p.update(prompt_ids=ids,reference=answer,demonstration_lines=demos,
                 alignment_tokens=pad,source="round5_new",source_line=i+1)
    manifest=dict(original_protocol,config=cfg,cases={"unseen":geometry},
                  models={"qwen":model},plans={"qwen":{"unseen":digest(plan)}},
                  schedule={"novel":list(windows(job))},created_utc=datetime.now(timezone.utc).isoformat(),
                  parent=digest(original_protocol),generator=sha(Path(__file__)))
    manifest.pop("arrival_checks",None)
    out.mkdir(parents=True,exist_ok=False)
    save(out/"qwen.json.gz",{"unseen":plan})
    json_file(out/"protocol.json",manifest)


def verify_new(root, original):
    from .archive5 import validate_frozen
    main=json.loads((original/"protocol.json").read_bytes())
    sub=validate_frozen(root,"round5_new.json")
    require(sub["parent"]==digest(main) and sub["generator"]==sha(Path(__file__)) and
            sub["models"]["qwen"]==main["models"]["qwen"],"transfer provenance")
    old=load(original/"qwen.json.gz")
    new=load(root/"frozen/qwen.json.gz")["unseen"]
    seen={tuple(p["prompt_ids"]) for group in old.values() for p in group}
    fields=("id","budgets","seed","sample_id","group_id","arrival_ms","wait_ms","observations")
    for p,o in zip(new,old["four"],strict=True):
        require(all(p[k]==o[k] for k in fields) and len(p["prompt_ids"])==len(o["prompt_ids"]) and
                tuple(p["prompt_ids"]) not in seen,"transfer changed geometry or copied prompt")
        require(p["reference"]==sub["config"]["questions"][int(p["group_id"][1:])][1],
                "wrong transfer answer")
    require(len({tuple(p["prompt_ids"]) for p in new})==4,"unexpected distinct prompt count")


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("original",type=Path)
    cli.add_argument("out",type=Path)
    a=cli.parse_args()
    freeze_new(a.original,a.out/"frozen")
    verify_new(a.out,a.original)
    run(a.out/"frozen",a.out,"novel")
