"""Per-identity EOS, full-budget and scoring transitions. Never drop unmatched outputs."""
from collections import Counter,defaultdict
from .archive5 import table
from .audit7 import OUT
from .comparisons7 import read_csv
from .study7 import require


def label(r):
    reason = r["finish_reason"]
    require(reason in ("stop","length") and (reason=="stop" or r["full"]=="True"),"unexpected end")
    return "stop_at_cap" if reason=="stop" and r["full"]=="True" else reason


def analyze(stage):
    ref = "V" if stage=="width" else "affinity"
    cases = {w["case"] for w in read_csv(OUT/stage/"windows.csv")
             if w["role"]=="test" and w["fixed"]=="False"}
    calls = read_csv(OUT/stage/"calls.csv")
    pairs = defaultdict(dict)
    groups = defaultdict(list)
    matched = []
    for r in calls:
        if r["case"] in cases:
            pairs[r["job"],r["case"],r["trajectory"],r["turn"]][r["strategy"]] = r
    for key,arms in sorted(pairs.items()):
        b = arms[ref]
        for arm,a in sorted(arms.items()):
            require(all(a[k]==b[k] for k in ("seed","sample","group","budget","issued_budget")),
                    "different natural identities")
            row = {k:a[k] for k in ("job","case","trajectory","turn","seed","budget","strategy")}
            row.update(control=ref,reason=label(a),original=label(b),transition=label(b)+"->"+label(a),
                       same_input=int(a["input_hash"]==b["input_hash"]),
                       same_output=int(a["output_hash"]==b["output_hash"]),
                       tokens=int(a["output_tokens"]),ref_tokens=int(b["output_tokens"]),
                       reward=int(a["reward"]),ref_reward=int(b["reward"]),
                       verdict=a["verdict"],ref_verdict=b["verdict"])
            matched.append(row)
            groups[a["case"],arm,a["turn"]].append(row)
    totals = []
    for (case,arm,turn),r in sorted(groups.items()):
        ends = Counter(x["reason"] for x in r)
        transitions = Counter(x["transition"] for x in r)
        totals.append(dict(case=case,arm=arm,turn=turn,control=ref,calls=len(r),length=ends["length"],
                       stop=ends["stop"],stop_at_cap=ends["stop_at_cap"],
                       transitions=dict(sorted(transitions.items())),
                       **{k:sum(v[k] for v in r) for k in ("tokens","ref_tokens","reward",
                          "ref_reward","same_input","same_output")}))
    require(len(matched)==sum(x["case"] in cases for x in calls),"lost trajectory")
    table(OUT/stage/"natural_calls.csv",matched)
    table(OUT/stage/"natural_totals.csv",totals)


if __name__=="__main__":
    for name in ("early","width","feedback"):
        analyze(name)
