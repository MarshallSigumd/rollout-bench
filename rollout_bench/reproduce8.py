"""CPU verification. Raw model text is not printed. No GPU or network calls."""
import argparse
import contextlib
import gzip
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from . import (audit8, blind8, contrasts8, dashboard8, errata8, exhibit8, mechanism8,
               offline8, paths8, peak8, proof8, secondary8, study8, timing8)
from .study8 import ROOT8, GATES, P4, verify, sha, digest, read, require
from .archive5 import add


def inventory(root=ROOT8):
    manifest = root/"sha256.txt"
    return {x.relative_to(root).as_posix():sha(x) for x in sorted(root.rglob("*"))
            if x.is_file() and x!=manifest and x.suffix!=".log"}


def checksums():
    listing = inventory()
    require(all(Path(k).suffix in (".txt",".csv",".json",".gz",".html",".svg",".md") for k in listing),
            "unexpected archive extension")
    add(ROOT8/"sha256.txt",("".join(v+"  "+k+"\n" for k,v in sorted(listing.items()))).encode())
    return len(listing)


def validate_tree():
    listing = {line[66:]:line[:64] for line in (ROOT8/"sha256.txt").read_text("utf8").splitlines()}
    require(listing==inventory(),"archive listing or bytes changed")
    return len(listing)


def compare(actual,expected):
    a = inventory(actual)
    b = inventory(expected)
    require(set(a)==set(b),"mismatched relative paths "+str(set(a)^set(b)))
    for k,d in a.items():
        if d!=b[k]:
            require(k.endswith(".gz") and gzip.decompress((actual/k).read_bytes())==
                    gzip.decompress((expected/k).read_bytes()),"derived data changed "+k)


def rebuild_stage(name,p,plans):
    if name=="follow":
        study8.follow(p,plans)
    require(study8.entry(name)==read(GATES/("entry-"+name+".json")) and
            study8.entry(name)["allowed"],"closed stage")
    with TemporaryDirectory() as folder:
        where = Path(folder)
        with patch.object(audit8,"OUT",where):
            result = audit8.summarize(p,plans,name)
        compare(where/name,ROOT8/"analysis"/name)
    require(result==read(GATES/(name+".json")),"gate changed "+name)
    return result


def reports(p,plans):
    with TemporaryDirectory() as folder:
        tmp = Path(folder)
        d = tmp/"summary"
        contrasts8.main(d)
        timing8.main(d)
        peak8.main(d)
        for stage in ("dev","confirm","bound"):
            if (GATES/(stage+".json")).exists():
                mechanism8.run(p,plans,stage,d)
                paths8.main(p,stage,d)
        dashboard8.main(tmp)
        exhibit8.main(tmp)
        if (GATES/"p4.json").exists():
            blind8.seal()
            blind8.report("last")
            if read(P4/"eligibility.json")["ok"]:
                blind8.report("replay")
        compare(d,audit8.OUT/"summary")
        for f in ("dispatch.svg","segments.svg","index.html"):
            ref = ROOT8 if f.endswith(".html") else audit8.OUT
            require(sha(tmp/f)==sha(ref/f),"figure changed "+f)


def main(rebuild=False):
    print("SHA-256 checked",validate_tree())
    p,plans = verify()
    print("protocol",digest(p))
    proof8.conditions()
    if not rebuild:
        return
    for name,module in (("offline",offline8),("secondary",secondary8),("errata",errata8)):
        with TemporaryDirectory() as folder:
            d = Path(folder)/name
            with contextlib.redirect_stdout(io.StringIO()):
                module.main(d)
            compare(d,ROOT8/name)
        print("original data verified",name,flush=True)
    for name in study8.STAGES:
        if (GATES/(name+".json")).exists():
            result = rebuild_stage(name,p,plans)
            print("replayed",name,result["tests"],result["calls"],"passed",result["passed"],flush=True)
        else:
            require(not list(ROOT8.glob(name+"-*/attempt-*/finished.json")),"unreported experiment")
    require(study8.entry("confirm")["allowed"]==(GATES/"confirm.json").exists(),"confirmation gate")
    with contextlib.redirect_stdout(io.StringIO()):
        reports(p,plans)
    print("All paired summaries, eligibility records and figures reproduced.")


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--full",action="store_true",help="rebuild the results in CPU-only mode")
    main(cli.parse_args().full)
