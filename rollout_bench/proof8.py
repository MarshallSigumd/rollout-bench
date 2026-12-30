"""Separate verification of the evidence behind the launch entry fields."""
from collections import Counter
from .study8 import verify, ROOT8, read, require, write, sha, digest, GATES, R7
from .matrix8 import geometry, design
from .contrasts8 import read_csv


def conditions():
    p,plans = verify()
    historical = read(ROOT8/"offline"/"original.json")
    a = [x for x in historical if x["case"]=="partial7"]
    h = [x for x in a if x["second"]["hit"] and len(set(x["second"]["trials"]))==2]
    v = [x for x in h if x["arm"]=="V"]
    inactive = Counter(x["case"] for x in historical if not x["second"] or not x["second"]["hit"])
    fourth = [sum(x["fourth"]["minima"][j]<=148 for x in a) for j in range(7)]
    old = read(ROOT8/"errata"/"summary.json")
    aux = read(ROOT8/"secondary"/"summary.json")
    jobs = p["jobs"]
    tests = Counter()
    for j in jobs.values():
        tests[j["series"]] += sum(map(len,j["groups"]))
    require(all(sha(R7/x["path"])==x["sha"] for x in historical)
            and len(a)==len(h)==20 and len(v)==4 and len(v)>=2 and
            all(x["fourth"]["valid"] and x["fourth"]["state"]==["new"] for x in a) and
            fourth==[11,11,15,20,20,20,20] and inactive==dict(long_tool=12,independent=20),
            "no offline support")
    require(old["raw_windows"]==960 and not old["promote"] and
            old["legacy_L_sources"]["early_4"]==11 and old["tables"]["joint"]==17
            and old["tables"]["legacy_L"]==68 and aux["p2"]["opened"]==11 and
            aux["p2"]["shared_steps"]==0 and aux["p3"]["opportunity"]==22
            and aux["p3"]["distinct_joint_vs_bands"]==0,"historical results")
    require(all(geometry(plans[k],p["cases"][k]["shared_pair7"])==v0
                for k,v0 in p["geometry"].items()) and
            len({r["source_line"] for k,a0 in plans.items() if k.startswith("hold") for r in a0})==48
            and p["jobs"]==design(p["lottery"]["bytes"])
            and tests==dict(cal=0,aa=16,dev=64,confirm=96,bound=64,p4=20),"sealed workload")
    gate = read(GATES/"offline.json")
    require(gate["opportunities"]==len(h) and gate["original_V"]==len(v),"entry drift")
    evidence = dict(source=digest(p),raw=len(historical),opportunities=len(h),V=len(v),
                    thresholds=fourth,controls=inactive,windows=tests,plans=len(plans),
                    hits=[x["window"] for x in h],hash_count=len(p["sources"]),
                    checked_tests=["test_choice8","test_errata8","test_feedback8","test_secondary8"],
                    before_sampling="24 Windows CPU tests and 24 WSL CPU tests passed",
                    scope="Independent cross-check of archived pre-run evidence. Not a new freeze.")
    write(GATES/"evidence.json",evidence)
    return evidence


if __name__=="__main__":
    print(conditions()["thresholds"])
