"""Cross-publication accounting from per-call records, independent of the dashboard."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import Counter

from .campaign4 import campaign, checksums
from .round3_audit import require
from .round4_extra_stats import archive
from .round4_sensitivity import checked_calls
from .round4_stats import index_by
from .study3 import ROOT, digest, load
from .study4 import ARMS

DIRECTORIES = ("round4", "round4-followup", "round4-wave")


def account(root):
    """Bind the same sample and budget to every arm, even for natural EOS."""
    seen, fingerprints, total = set(), {}, Counter()
    for name in DIRECTORIES:
        folder = root/name
        require((folder/"checksums.sha256").read_bytes() == checksums(folder).encode(),name)
        with (folder/"windows.csv").open(encoding="utf-8-sig",newline="") as f:
            data = list(csv.DictReader(f))
        with (folder/"pairs.csv").open(encoding="utf-8-sig",newline="") as f:
            pairs = list(csv.DictReader(f))
        require(all((r["comparable"]=="True" and r["output_tokens_s_pct"]!="")
                    if not r["reason"] else
                    (r["reason"]=="natural" and r["comparable"]=="False" and
                     not r["output_tokens_s_pct"] and not r["makespan_s_pct"]) for r in pairs),
                "invalid relative speed")
        part = Counter()
        for (job,), batch in index_by(data,"job").items():
            local = folder/job
            plans = load(local/"plans.json.gz")
            meta = json.loads((local/"manifest.json").read_bytes())
            fixed = {c["name"]:c["fixed"] for c in meta["cases"]}
            for (case,rep), rows in index_by(batch,"scenario","repeat").items():
                expected = ARMS[meta["design"]]
                require(sorted(r["strategy"] for r in rows)==sorted(expected),"wrong arms")
                plan = plans[case]
                fingerprint = digest(plan)
                require(fingerprints.setdefault((meta["model"],case),fingerprint)==fingerprint,
                        "changed workload across publications")
                comparison = None
                for r in rows:
                    path = local/"raw"/(r["window"]+".json.gz")
                    raw = load(path)
                    require(hashlib.sha256(path.read_bytes()).hexdigest()==r["raw_sha256"]
                            and raw["plan_hash"]==fingerprint and raw["strategy"]==r["strategy"]
                            and int(rep)==raw["repeat"],"raw identity")
                    require(raw["cache_salt"] not in seen,"duplicate isolation salt")
                    seen.add(raw["cache_salt"])
                    calls = checked_calls(raw,plan,fixed[case])
                    identity = {(tr,t):(v["seed"],v["budget"],v["input_tokens"] if
                                         t==1 or fixed[case] else None) for (tr,t),v in calls.items()}
                    require(comparison is None or comparison==identity,"unmatched request")
                    comparison=identity
                    count = sum(len(r["ids"]) for r in calls.values())
                    budget = sum(r["budget"] for r in calls.values())
                    require(count==int(r["output_tokens"]) and budget==int(r["budget_tokens"]) and
                            len(calls)==int(r["requests"]) and len(plan)==int(r["completed_trajectories"]),
                            "request accounting")
                    part.update(windows=1,trajectories=len(plan),calls=len(calls),
                                generated=count,budget=budget)
                    if fixed[case]:
                        require(count==budget,"fixed length mismatch")
                        part.update(fixed_windows=1,fixed_calls=len(calls),fixed_output=count)
                    else:
                        part.update(natural_windows=1,natural_calls=len(calls),natural_output=count,
                                    natural_budget=budget)
        print(name,dict(part),flush=True)
        total.update(part)
    require(total["windows"]==len(seen),"window count")
    print("All publications",dict(total),flush=True)
    return total


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--all",action="store_true",help="Also replay each published archive")
    p.add_argument("--decode",action="store_true",help="Full replay plus model tokenizer checks")
    args = p.parse_args()
    root = ROOT/"experiments"
    if args.all or args.decode:
        campaign(root/"round4",decode=args.decode)
        archive(root/"round4-followup",decode=args.decode)
        archive(root/"round4-wave",decode=args.decode,design="release")
    account(root)


if __name__=="__main__":
    main()
