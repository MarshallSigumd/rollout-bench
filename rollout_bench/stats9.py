"""Fixed statistical units, success rules and sensitivity panels for R9."""
from itertools import product
from random import Random
from statistics import median
from math import comb

from .matrix9 import BOOT
from .runner import percentile
from .study7 import require


def ratio(x,y):
    return x/y if x is not None and y else None


def center(xs):
    xs = list(xs)
    return median(xs) if xs and None not in xs else None


def paired(a,b):
    # a is baseline, b is treatment. A missing observation cannot prove success.
    row = dict(job=a["job"],case=a["case"],base=a["strategy"],treatment=b["strategy"],
               order="first" if b["pos"]<a["pos"] else "last",clean=a["clean"] and b["clean"],
               flags=a["flags"],position=[a["pos"],b["pos"]],base_refill=a["refill"],
               treatment_refill=b["refill"],saved=a["refill"]-b["refill"],
               direct=b["direct"],shadow_ok=b["shadow_ok"],shadow_net=b["net_saved"],
               baseline_lost=a["lost"],treatment_lost=b["lost"],more_lost=b["lost"]-a["lost"],
               baseline_throughput=a["output_tokens_s"],treatment_throughput=b["output_tokens_s"])
    for k in ["refill","first_p95","second_p95","steps","last","last_ms","end_ms","makespan_s",
              "output_tokens_s","corrected","four_output_steps","four_decode_steps","prefill","peak_person"]:
        row[k+"_ratio"] = ratio(b[k],a[k])
        row[k+"_delta"] = b[k]-a[k]
    row.update(count=a["refill"]>0 and 5*b["refill"]<=4*a["refill"],
               same_implementation=a["mode"]==b["mode"] and a["client"]==b["client"])
    row["success"] = bool(row["count"] and a["safe"] and b["safe"] and
                         b["direct"] and b["shadow_ok"] and b["net_saved"]>0 and
                         a["mode"]=="off" and b["mode"]=="original" and
                         row["steps_delta"]<=8)
    return row


def comparisons(windows):
    rows,interactions = [],[]
    for c in sorted(set(w["case"] for w in windows if w["role"]=="test")):
        u = {w["strategy"]:w for w in windows if w["case"]==c}
        if "blind_A" in u:
            rows.append(paired(u["blind_B"],u["blind_A"]))
            require(not rows[-1]["success"] and all(not x["direct"] and x["net_saved"]==0 for x in u.values()),
                    "off vs off placebo")
        elif "A1" in u:
            rows.append(paired(u["A0"],u["A1"]))
            if "H1" in u:
                contrasts = [("H0","H1"),("H1","A1"),("AS","A1"),("AD","A1"),("AS","AD"),
                             ("A0","AS"),("A0","AD"),("A0","H0")]
                rows.extend(paired(u[a],u[b]) for a,b in contrasts)
                d = {k:w["refill"] for k,w in u.items()}
                interactions.append(dict(job=u["A1"]["job"],case=c,
                                         interaction=(d["A0"]-d["A1"])-(d["H0"]-d["H1"]),**d))
    return rows,interactions


def guards(pairs,rotate):
    out = {}
    for field in ("steps_delta","last_delta","first_p95_ratio","second_p95_ratio","refill_ratio"):
        vals = [r[field] for r in pairs]
        m = center(vals)
        worst = max(vals) if m is not None else None
        ok = m is not None
        if ok and field.endswith("delta"):
            ok = m<=2 and worst<=8
        elif ok:
            ok = (m<=1.05 if field!="refill_ratio" else not rotate or m<=1.)
        out[field] = dict(median=m,max=worst,ok=ok)
    return dict(metrics=out,passed=all(v["ok"] for v in out.values()))


def result(stage,services,windows,pairs,noise=None):
    tests = [w for w in windows if w["role"]=="test"]
    safe = all(l["safe"] for l in services) and all(x["safe"] for x in windows)
    total = len(services)
    refs = len(windows)-len(tests)
    expected = dict(cal=(3,0),aa=(4,16),dev=(4,48),p4=(4,16),confirm=(16,64))
    require((total,len(tests))==expected[stage] and refs==3*total and
            len({x["job"] for x in services})==total,"service denominator")
    out = dict(stage=stage,starts=total,tests=len(tests),references=refs,warmups=4*total,
               calls=sum(x["requests"] for x in tests),output=sum(x["output_tokens"] for x in tests),
               safe=safe,clean=sum(not x["flags"] for x in services),
               elapsed=sum(x["duration"] for x in services),passed=safe)
    if stage=="cal":
        good = [abs(x["drift"])<=.10 and x["safe"] for x in services]
        out.update(drift=[x["drift"] for x in services],good=sum(good),passed=safe and sum(good)>=2)
    elif stage=="aa":
        tp = {k:[r["output_tokens_s_ratio"] for r in pairs if r["case"]==k]
              for k in ("long_tool","partial7")}
        noise = [abs(r["saved"]) for r in pairs if r["case"]=="partial7"]
        require(len(noise)==4 and all(len(v)==4 for v in tp.values()),"AA complete pairs")
        out.update(ratios=tp,noise=noise,placebo=sum(r["success"] for r in pairs),
                   passed=safe and out["clean"]>=3 and all(.98<=median(v)<=1.02 for v in tp.values()))
    elif stage in ("dev","confirm"):
        need = 3 if stage=="dev" else 12
        main = [r for r in pairs if (r["base"],r["treatment"])==("A0","A1")]
        protect = {}
        for condition in ("fixed","rotate"):
            rows = [r for r in main if r["case"].startswith(condition)]
            require(len(rows)==len({r["job"] for r in rows})==total,"matched launches")
            protect[condition] = guards(rows,condition=="rotate")
        primary = [r for r in main if r["case"].startswith("fixed")]
        ok = sum(r["success"] for r in primary)
        directions = {k:center(r["saved"] for r in primary if r["order"]==k) for k in ("first","last")}
        gain = median(r["saved"] for r in primary)
        criterion = gain>noise if stage=="dev" else all(x is not None and x>0 for x in directions.values())
        out.update(success=ok,guard=protect,saved=gain,noise=noise,direction=directions,
                   passed=bool(safe and ok>=need and criterion and all(x["passed"] for x in protect.values())))
    return out


def resampling(n):
    if n==4:
        return list(product(range(n),repeat=n))
    require(n==16,"bootstrap units")
    rng = Random(BOOT)
    return [rng.choices(range(n),k=n) for i in range(20000)]


def exact(success,n):
    """Equal-tailed binomial limits. Only meaningful under IID sampling."""
    def endpoint(lo,hi,target):
        a,b = 0.,1.
        for i in range(65):
            p = (a+b)/2
            tail = sum(comb(n,j)*p**j*(1-p)**(n-j) for j in range(lo,hi))
            if tail<target:
                a=p
            else:
                b=p
        return (a+b)/2
    return [endpoint(success,n+1,.025) if success else 0.,
            endpoint(success+1,n+1,.975) if success<n else 1.]


def sensitivity(pairs):
    panels = []
    labels = sorted(set((r["case"].split("_new")[0].rstrip("0123") if r["case"].startswith(("fixed","rotate"))
                         else r["case"],r["base"],r["treatment"]) for r in pairs))
    for case,a,b in labels:
        rows = [r for r in pairs if r["case"].startswith(case) and (r["base"],r["treatment"])==(a,b)]
        n = len(rows)
        boot = resampling(n)
        fields = (["interaction"] if "interaction" in rows[0] else
                  ["saved","refill_ratio","steps_delta","last_delta","last_ms_delta","end_ms_delta",
                   "first_p95_ratio","second_p95_ratio","output_tokens_s_ratio","corrected_ratio",
                   "four_output_steps_delta","four_decode_steps_delta","peak_person_delta"])
        for f in fields:
            v = [r[f] for r in rows]
            m = center(v)
            dist = [median(v[j] for j in seq) for seq in boot] if m is not None else []
            lo = [center(v[:i]+v[i+1:]) for i in range(n)] if dist else []
            worst = None
            if dist:
                j = (min if f in ("saved","output_tokens_s_ratio","corrected_ratio","four_output_steps_delta",
                                 "four_decode_steps_delta") else max)(range(n),key=v.__getitem__)
                worst = rows[j]["job"]
            panels.append(dict(condition=case,base=a,treatment=b,field=f,n=n,values=v,median=m,
                               low=percentile(dist,.025),high=percentile(dist,.975),worst=worst,
                               clean=center(r[f] for r in rows if r["clean"]),
                               first=center(r[f] for r in rows if r["order"]=="first"),
                               last=center(r[f] for r in rows if r["order"]=="last"),
                               leave_one=lo))
    return panels
