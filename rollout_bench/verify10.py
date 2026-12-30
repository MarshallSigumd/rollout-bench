"""A second ledger: rebuild aggregates strictly from individual rows and independent clocks."""
from __future__ import annotations
from collections import defaultdict
import json
from pathlib import Path
from statistics import median
from .lock10 import OUT, FROZEN, verify, sha, require, encoded, publish
from .figures10 import F, table


def actual():
    base = verify("base")
    allwin = table(OUT/"actual","windows.csv")
    people = table(OUT/"actual","identities.csv")
    w = table(F,"measured.csv")
    ids = table(F,"measured_people.csv")
    require([x["source"] for x in allwin]==base["window_order"] and
            [x["source_path"] for x in w]==base["window_order"][:80],"source order")
    returns = {(x["window"],x["trajectory"]):x for x in people if x["turn"]=="2"}
    require(len(people)==1328 and len(w)==80 and len(ids)==len(returns)==640,"workload")
    for a,b in zip(allwin,w):
        require(all(a[i]==b[j] for i,j in (("calls","calls"),("output","output"),("steps","steps"),
                ("strategy","source"),("last_return_step","last_start"),("window","window"),
                ("peak_refill","max_actual"),("history_refill_tokens","refill"),("duration_s","duration_s")))
                and set(a["last_return_ids"].split("|"))==set(json.loads(b["last_ids"]))
                and set(a["slowest"].split("|"))==set(json.loads(b["slowest_topics"]))
                and abs(float(a["end_ms"])-1000*float(b["completion_s"]))<1e-6 and
                not any(b[k] for k in ("G","C","net","ratio","engine_receive_s")), "raw join")
    for r in ids:
        x=returns.pop((r["window"],r["identity"]))
        require(x["seed"]==r["seed"] and int(r["step"])==int(x["first_step"])
                and r["refill"]==x["history_refill_tokens"] and int(r["return_hit_blocks"])*16==
                min(576,int(x["cached_tokens"]))==576-int(r["refill"])
                and abs(float(x["end_ms"])-1000*float(r["end_s"]))<1e-6 and not x["receive_ms"],
                "return join")
    require(not returns and all(x["engine_receive_known"]=="16" and x["peak_refill"]==""
        and x["role"]!="test" for x in allwin[-3:]), "missing timestamps")
    return dict(actual_windows=len(w), returns=len(ids), references=len(allwin)-len(w))


def costs(v):
    require(len(v)==8,"eight identities")
    g=sum(max(x,0) for x in v)
    c=sum(max(-x,0) for x in v)
    return dict(G=g,C=c,net=g-c,worst=max(0,-min(v)),changed=sum(x!=0 for x in v),
                harmed=sum(x<0 for x in v))


def check_ratio(r,g,c):
    require((float(r["ratio"])==c/g if g else r["ratio"]==""), "ratio denominator")


def compare():
    indiv=defaultdict(dict)
    for r in table(F,"by_identity.csv"):
        key=(r["window"],r["baseline"],r["variant"])
        require(r["identity"] not in indiv[key] and int(r["before"])-int(r["after"])==int(r["saved"])
                and all(16*int(r[k+"_hits"])+int(r[k])==576 for k in ("before","after")),"individual")
        indiv[key][r["identity"]]=r
    modes={(r["window"],r["mode"]):int(r["refill"]) for r in table(F,"runs.csv") if r["valid"]=="True"}
    require(len(modes)==656 and len(indiv)==1008, "paths")
    groups=defaultdict(list)
    n_empty=n_cost_only=n_tie=n_changed=0
    for r in table(F,"shadow.csv")+table(F,"substitutions.csv"):
        w,u,v=r["window"],r["baseline"],r["variant"]
        rows=indiv.pop((w,u,v))
        delta={k:int(x["saved"]) for k,x in rows.items()}
        cost=costs(list(delta.values()))
        require(all(int(r[k])==x for k,x in cost.items()) and
                int(r["before"])==sum(int(a["before"]) for a in rows.values())==modes[w,u] and
                int(r["after"])==sum(int(a["after"]) for a in rows.values())==modes[w,v] and
                not r["shadow_duration_s"] and not r["shadow_end_s"], "pair "+w)
        for k, sign in (("linked_G",1),("linked_C",-1)):
            require(sum(max(0,sign*delta[i]) for i,x in rows.items() if x["strict"]=="True")==int(r[k]),
                    "strict contribution")
        require(set(json.loads(r["harmed_ids"]))=={i for i,d in delta.items() if d<0} and
                set(json.loads(r["worst_ids"]))=={i for i,d in delta.items() if d<0 and -d==cost["worst"]},
                "loss labels")
        check_ratio(r,cost["G"],cost["C"])
        groups[r["section"],r["source"],r["condition"],u,v].append(cost)
        n_empty+=cost["G"]==0
        n_cost_only+=cost["G"]==0 and cost["C"]>0
        n_tie+=cost["net"]==0 and cost["C"]>0
        n_changed+=cost["changed"]
    ng=len(groups)
    for r in table(F,"grouped.csv"):
        key=tuple(r[k] for k in ("section","source","condition","baseline","variant"))
        batch=groups.pop(key)
        g,c=[sum(x[k] for x in batch) for k in ("G","C")]
        require((g,c,g-c)==tuple(int(r[k]) for k in ("G","C","net")) and
                len(batch)==4 and max(x["worst"] for x in batch)==int(r["worst"]) and
                median(x["net"] for x in batch)==float(r["median_net"]), "stratum")
        check_ratio(r,g,c)
    require(ng==252 and not groups and not indiv,"coverage")
    rows=table(F,"factorial.csv")
    time=[]
    for r in rows:
        w=r["window"]
        a,b,c,d=[modes[w,key] for key in ("depth","coverage","depth_time","original")]
        require([a,b,c,d,a-b,c-d,a-c,b-d,a-b-c+d]==[int(r[k]) for k in
                ("B00","B10","B01","B11","coverage_without_time","coverage_with_time",
                 "time_without_coverage","time_with_coverage","interaction")],"factorial")
        require(a==b and c==d, "coverage conclusion")
        if r["section"]=="main":
            time.append(a-c)
    require(len(rows)==72 and len(time)==16,"strata")
    return dict(valid_comparisons=ng*4,transfers_on_ties=n_tie,changed_identity_rows=n_changed,
                zero_g=n_empty,zero_g_positive_c=n_cost_only,checked_groups=ng,
                factorial=len(rows),time_main=dict(positive=sum(a>0 for a in time),
                negative=sum(a<0 for a in time),zero=time.count(0)))


def receipt():
    return dict(inputs={name:sha(FROZEN/(name+".json")) for name in
                ("base","factor","actual","actual-v2","design","capability","guest","observer")},
                observed=actual(),paired=compare(),offline=True,new_gpu_samples=0,
                code=sha(Path(__file__)))


def run(write=False):
    path=OUT/"crosscheck.json"
    data=encoded(receipt())
    if write:
        publish(path,data)
    require(path.read_bytes()==data,"crosscheck receipt")
    print(data.decode())


if __name__ == "__main__":
    import sys
    run(sys.argv[1:]==["--write"])
