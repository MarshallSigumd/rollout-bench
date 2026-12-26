"""Freeze campaign inputs before scheduling. One server at a time."""
from __future__ import annotations
import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

from .bench import json_file
from .study4 import ROOT, cases4, run
from .study3 import digest


def matrix():
    return json.loads((ROOT/"configs"/"round4_campaign.json").read_bytes())


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path)
    p.add_argument("--jobs", nargs="+")
    opts = p.parse_args()
    out = opts.out or ROOT/"results"/datetime.now(timezone.utc).strftime("round4-%Y%m%dT%H%M%SZ")
    jobs = {x["job"]: x for x in matrix()["jobs"]}
    selection = opts.jobs or list(jobs)
    if not set(selection) <= jobs.keys() or len(set(selection)) != len(selection):
        p.error("Unknown or duplicate job")
    if any((out/key).exists() for key in selection):
        p.error("Choose a new directory. Existing captures will not be overwritten.")
    out.mkdir(parents=True, exist_ok=True)
    frozen = dict(campaign=matrix(), cases=cases4(),
                  scheduler=digest((ROOT/"rollout_bench"/"adaptive.py").read_text(encoding="utf-8")))
    lock = out/"protocol.json"
    if lock.exists():
        if json.loads(lock.read_bytes()) != frozen:
            raise RuntimeError("Protocol changed since initial freeze")
    else:
        json_file(lock, frozen)
    for key in selection:
        job = jobs[key].copy()
        job.pop("job")
        cases = [frozen["cases"][n] for n in job.pop("cases")]
        print("START", key, datetime.now(timezone.utc).isoformat(), flush=True)
        run(out/key, cases=cases, **job)
        print("END", key, datetime.now(timezone.utc).isoformat(), flush=True)
    print("Saved raw data in", out, flush=True)


if __name__ == "__main__":
    main()
