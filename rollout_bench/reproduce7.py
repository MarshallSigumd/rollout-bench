"""Read-only CPU audit of an R7 publication. Rebuild tables in a temporary directory."""
import argparse
from contextlib import ExitStack
import gzip
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from . import audit7, comparisons7, offline7, recheck7, dashboard7, selection7
from . import boundaries7, routes7, summary7, releases7
from . import figures7, readings7, cost7, natural7
from .study7 import DEST, ROOT, read, sha, digest, require, verify


def canonical(path):
    if path.suffix==".gz":
        return gzip.decompress(path.read_bytes())
    return path.read_bytes()


def check_tables(temp,base):
    checks = 0
    for path in sorted(temp.rglob("*")):
        if path.is_file():
            stored = base/path.relative_to(temp)
            require(stored.is_file() and canonical(stored)==canonical(path),"table drift "+str(stored))
            checks += 1
    print("Matched",checks,"published files",flush=True)


def audit(stages):
    p = verify()
    gates = DEST/"gates"
    require(read(gates/"selection-lock.json")["selection"]==sha(ROOT/"rollout_bench"/"selection7.py"),
            "selection source")
    extra = read(gates/"mechanisms.json")
    require(extra["parent"]==digest(p) and extra["config"]==sha(ROOT/"configs"/"round7_mechanisms.json")
            and all(sha(ROOT/"rollout_bench"/(k+".py"))==v for k,v in extra["sources"].items()),
            "auxiliary sources")
    for path in DEST.glob("*/attempt-*/finished.json"):
        folder = path.parent
        spec = read(folder/"manifest.json")
        require(digest(p)==spec["protocol"],"protocol")
        for item in read(path)["rows"]:
            require(sha(folder/"raw"/(item["window"]+".json.gz"))==item["sha"],"raw digest")
    inventory = DEST/"sha256.txt"
    if inventory.is_file():
        accounted = set()
        for line in inventory.read_text(encoding="utf8").splitlines():
            checksum,name = line.split("  ",1)
            require(name not in accounted and (DEST/name).resolve().is_relative_to(DEST.resolve()),
                    "bad inventory entry")
            accounted.add(name)
            require(sha(DEST/name)==checksum,"inventory "+name)
        require(accounted=={p.relative_to(DEST).as_posix() for p in DEST.rglob("*")
                if p.is_file() and p!=inventory and p.suffix!=".log"},"inventory coverage")
    with TemporaryDirectory() as work, ExitStack() as ctx:
        temp = Path(work)
        offline7.main(temp/"offline")
        actual = [f.parent.name for f in sorted((DEST/"analysis").glob("*/audit.json"))]
        if stages:
            require(set(stages)<=set(actual),"stage not in publication")
        out = temp/"analysis"
        for module in (audit7,recheck7,comparisons7,dashboard7,boundaries7,routes7,summary7,
                       releases7,figures7,readings7,cost7,natural7):
            ctx.enter_context(patch.object(module,"OUT",out))
        recheck7.large(p)
        for stage in (stages or actual):
            audit7.audit(p,stage)
            recheck7.check(stage)
            if not stage.startswith("cal"):
                comparisons7.make(stage)
            if stage in summary7.SECONDARY:
                routes7.analyze(stage)
            if stage in ("group","group_off"):
                releases7.analyze(stage)
            if stage in ("base","early","group","arrival"):
                cost7.analyze(stage)
            if stage in ("early","width","feedback"):
                natural7.analyze(stage)
            if stage=="feedback" and (DEST/"analysis"/"feedback"/"readings.csv").exists():
                readings7.main()
        if {"arrival","group","early"}<=set(stages or actual):
            figures7.main()
        if set(summary7.BOUNDARIES)<=set(stages or actual):
            boundaries7.summarize(summary7.BOUNDARIES)
        if "early" in (stages or actual):
            boundaries7.role_costs()
        if {"base","early"}<=set(stages or actual):
            boundaries7.after_pair()
            def redirect(name,data):
                from .study7 import write
                write(temp/"gates"/name.name,data)
            ctx.enter_context(patch.object(selection7,"write",redirect))
            selection7.choose(p)
            from .archive5 import add
            ctx.enter_context(patch.object(dashboard7,"add",lambda f,data:add(temp/f.name,data)))
            dashboard7.main()
        if not stages and (DEST/"analysis"/"verdict.json").exists():
            summary7.finish()
        check_tables(temp,DEST)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stages",nargs="*",help="Default is every published stage")
    audit(parser.parse_args().stages)
