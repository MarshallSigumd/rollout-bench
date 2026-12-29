"""Development-only adjudication. No reference to held-out rows or future launches."""
from statistics import median
from .study7 import verify,DEST,load,read,write,FROZEN,validate,require
from .offline7 import ci
from .campaign7 import GATES


def choose(p):
    require(read(GATES/"early.json")["tests"]==64,"not complete")
    groups = {}
    choices = {a:set() for a in ("EH","EC","ER")}
    changed = {"E":set(),"EH":set()}
    plans = load(FROZEN/"qwen.json.gz")
    for key,j in p["jobs"].items():
        if j["series"]!="early":
            continue
        for folder in sorted((DEST/key).glob("attempt-*")):
            if not (folder/"checked.json").exists():
                continue
            meta = read(folder/"manifest.json")
            for _,case,arm,label,role in meta["order"]:
                if role!="test":
                    continue
                raw = load(folder/"raw"/(label+".json.gz"))
                w,_,_ = validate(meta,plans[case],p["cases"][case],raw)
                w["extra_ends"] = sum(x["finish_reason"]=="length" for x in raw["requests"])
                groups.setdefault((key,case),{})[arm]=w
                if case!="long_tool" or arm not in changed:
                    continue
                for ev in raw["trace"]["decisions"]:
                    detail = ev["detail"].get("v7")
                    if not detail:
                        continue
                    if ev["index"]!=detail["validated"]:
                        changed[arm].add(key)
                    if arm=="E":
                        for a in choices:
                            if detail["shadow"][a]!=ev["index"]:
                                choices[a].add(key)
    controls = p["rules"]["control_order"]
    require(len(groups)==8 and all(set(x)==set(controls+["affinity"]) for x in groups.values()),
            "all arms required")
    candidate = "E" if min(map(len,choices.values()))>=2 else "EH"
    safe = {a:all((x[a]["scheduler_preemptions"],x[a]["rescheduled_tokens"])==(0,0)
                  for x in groups.values()) for a in controls+["affinity"]}
    def values(case,metric,a,base,ratio=True):
        rows = []
        for (j,c),arms in sorted(groups.items()):
            if c!=case:
                continue
            x,y = arms[a][metric],arms[base][metric]
            require(None not in (x,y) and (not ratio or y>0),"missing denominator")
            rows.append(x/y if ratio else x-y)
        return rows
    def speed(a,base):
        return values("long_tool","output_tokens_s",a,base)
    ratios = {a:median(speed(a,"affinity")) for a in controls}
    pool = [a for a in controls if a!=candidate and safe[a]]
    require(pool,"no safe opponent")
    strongest = max(pool,key=ratios.get)
    launch_counts = {a:len(x) for a,x in choices.items()}
    crit = []
    def check(metric,base,direction,threshold,items):
        est,lo,hi = ci(items)
        passed = {">":est>threshold,"<":est<threshold,"<=":est<=threshold,">=":est>=threshold}[direction]
        crit.append(dict(metric=metric,control=base,operator=direction,threshold=threshold,items=items,
                         median=est,lo=lo,hi=hi,passed=passed))
    for metric in ("four_output_steps","four_decode_steps","steps","return_queue_p95"):
        check(metric,"keep_root6",">" if metric.startswith("four") else "<",0,
              values("long_tool",metric,candidate,"keep_root6",False))
    for base in ("affinity",strongest):
        check("output_tokens_s",base,">",1,speed(candidate,base))
    for metric,limit in (("first_p95",1.5),("second_p95",1),("history_miss",.30)):
        check(metric,"affinity","<=",limit,values("multi_eos",metric,candidate,"affinity"))
    ends = values("multi_eos","extra_ends",candidate,"affinity",False)
    ok = all(safe[a] for a in ("affinity",candidate,strongest)) and len(changed[candidate])>=2
    result = dict(candidate=candidate,strongest=strongest,ranking=ratios,safe=safe,
                  E_distinct=launch_counts,launches={a:sorted(x) for a,x in choices.items()},
                  real_vs_V={a:sorted(x) for a,x in changed.items()},
                  natural_length_count_delta=ends,criteria=crit,
                  passed=ok and all(c["passed"] for c in crit),
                  scope="Development only. EOS differences reported; full plan and stop reasons audited.")
    write(GATES/"development.json",result)
    print(candidate,strongest,result["passed"],launch_counts)
    for x in crit:
        print(x["metric"],x["control"],x["median"],x["passed"])


if __name__=="__main__":
    choose(verify())
