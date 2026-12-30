"""Reconstruct P4 in sealed order. Anonymous passages and the ID key are separate files."""
import argparse
import csv
from . import study8, feedback8
from .study8 import P4, GATES, ROOT8, verify, read, load, write, sha, digest, require
from .archive5 import table

SOURCES = ["独立模型判读 A · GPT-6","独立模型判读 B · GPT-6"]


def captures(p,stage):
    require(read(GATES/(stage+".json"))["safe"],"incomplete or unsafe")
    for job in p["jobs"].values():
        if job["series"]==stage:
            folder, = [f.parent for f in (ROOT8/job["id"]).glob("attempt-*/finished.json")]
            for group in job["groups"]:
                for row in group:
                    yield load(folder/"raw"/(row[3]+".json.gz"))


def labels(stage):
    out = []
    for arm in ("A","B"):
        with (P4/(stage+"-"+arm+".csv")).open(encoding="utf-8-sig",newline="") as f:
            a = list(csv.DictReader(f))
        require(a and set(a[0])=={"index","label","note"},"reader schema")
        out.append(a)
    return [*out,SOURCES]


def blind(stage):
    p,plans = verify()
    if stage=="first":
        passages,keys = feedback8.first_set(captures(p,"p4"),plans)
    else:
        gate = seal()
        if stage=="last":
            passages,keys = feedback8.last_set(captures(p,"p4"),plans,gate)
        else:
            study8.follow(p,plans)
            passages,keys = feedback8.replay_set(captures(p,"follow"),gate,plans)
    write(P4/(stage+"-public.json"),passages)
    write(P4/(stage+"-key.json"),keys)
    table(P4/(stage+"-public.csv"),passages)
    write(P4/(stage+"-seal.json"),dict(passages=digest(passages),key=digest(keys),
                                       identities=len(keys),distinct=len(passages)))
    return passages,keys


def seal():
    first,key = blind("first")
    g = feedback8.eligibility(first,key,*labels("first"))
    write(P4/"eligibility.json",g)
    return read(P4/"eligibility.json")


def report(stage):
    g = seal()
    public,keys = blind(stage)
    fn = feedback8.summarize if stage=="last" else feedback8.replay_summary
    out = fn(g,public,keys,*labels(stage))
    write(P4/(stage+"-results.json"),out)
    for k,rows in out.items():
        if type(rows) is list and rows and isinstance(rows[0],dict):
            table(P4/(stage+"-"+k+".csv"),rows)
    p,plans = verify()
    s = "p4" if stage=="last" else "follow"
    if s=="follow":
        study8.follow(p,plans)
    study8.finish(p,plans,s,save=True)
    return out


if __name__=="__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("step",choices=["first","seal","last","replay","closed","paired"])
    args = cli.parse_args()
    if args.step=="seal":
        g = seal()
        print("eligible",g["n"],g["ok"],g["seal"])
    elif args.step in ("closed","paired"):
        result = report("last" if args.step=="closed" else "replay")
        print("verified",list(result))
    else:
        a,b = blind(args.step)
        print("blind passages",len(a),"identities",len(b))
