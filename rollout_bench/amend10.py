"""Explicit errata. Keep both the old source and the old seal reproducible."""
from datetime import datetime, timezone
from .lock10 import ROOT, FROZEN, verify, encoded, require, sha, publish, rel


def extend(part, old, files, failure, change, elapsed):
    verify("base")
    verify(old)
    paths = [ROOT/f for f in files]+[ROOT/"rollout_bench/amend10.py", FROZEN/(old+".json")]
    payload = dict(files={rel(f):sha(f) for f in paths}, previous=old, failure=failure,
                   change=change, failure_wall_s=elapsed, scope="cpu-only", part=part,
                   base=sha(FROZEN/"base.json"), utc=datetime.now(timezone.utc).isoformat())
    path = FROZEN/(part+".json")
    require(old!=part, "immutable")
    publish(path,encoded(payload))
    print(part,len(verify(part)["files"]),sha(path))
