"""Build all post-stop plots and data from the preserved receipts. CPU only."""
from collections import Counter, defaultdict
from statistics import median
from itertools import product
import gzip
import json

from . import study9, incident9, audit9, protect9, stats9, study8, client9
from .archive5 import add, table
from .client9 import BASE
from .study7 import read, digest, require, load
from .round3_stats import read_records

OUT = BASE/"analysis"


def as_text(path,obj,check):
    add(path,(obj.strip()+"\n").encode(),check)


def reference(p,q,actual):
    lines,events,signals = [],[],[]
    for w in actual["windows"]:
        path = incident9.GOOD/"raw"/(w["window"]+".json.gz")
        raw = load(path)
        rs,done = read_records(raw["steps"].encode())
        w,cc,ss,rs = client9.validate(raw,read(incident9.GOOD/"manifest.json"),p["cases"]["four"],q["four"])
        signals.append(dict(window=raw["window"],**{k:v for k,v in protect9.assert_config9(raw,"A0").items()
                                                   if k!="config"}))
        receive = audit9.timeline(raw,rs,cc)
        for c in cc:
            lines.append(dict(window=raw["window"],id=c["trajectory"],seed=c["seed"],decision=c["decision"],
                    issue=c["issue_ms"],receive=c["receive_ms"],enqueue=c["enqueue_ms"],
                    lookup=c["lookup_ms"],touch=c["touch_ms"],allocation=c["allocate_ms"],
                    first=c["first_step"],execution=c["execution_ms"],release=c["release_ms"],
                    end=c["end_ms"],input=c["input_tokens"],budget=c["budget"],output=c["output_tokens"],
                    cached=c["cached_tokens"],commitment=c["full_blocks"],ready_to_end=c["ready_latency_ms"]))
        require(len(receive)==16,"incomplete engine arrivals")
        for i,(s,r) in enumerate(zip(ss,rs)):
            obs = r["probe9"]["events"]
            events.append(dict(window=raw["window"],step=i,relative_ms=s["at_ms"],next_gap_ms=s["adjacent_ms"],
                 tasks=s["output_width"],pure=s["pure"],free=s["free"],active=s["active"],prefill=s["prefill"],
                 physical_takes=sum(len(a["slots"]) for a in obs if a["event"]=="take"),
                 takes_with_waiters=sum(bool(a["waiting"]) for a in obs if a["event"]=="take"),
                 idle_hits=s["hits_idle"],live_hits=s["hits_live"],evicted=s["evicted_same"]))
    require(len(lines)==48 and len(events)==1546,"reference coverage")
    return lines,events,signals


def old_study():
    states = load(study9.READY/"client/states.json.gz")
    rows = [json.loads(s) for s in gzip.open(study9.READY/"recovery/proof.jsonl.gz","rb")]
    require(set(states)=={r["window"] for r in rows} and len(rows)==80,"linked windows")
    orders,recorded,summary,design,paths = [],[],[],[],{}
    old,_ = study8.verify()
    for w in rows:
        label = w["window"]
        phase,case,arm = label.split("-")
        cname = "fixed" if case.startswith("fixed") else "rotate" if case.startswith("rotate") else "aa"
        group = dict(window=label,condition=cname,arm=arm)
        d = states[label]
        proof = w["proof"]["original_vs_off"]
        for trial,info in w["proof"].items():
            if "by_identity" in info:
                for person in info["by_identity"]:
                    paths.setdefault(label,{})[trial]=info
                    recorded.append(dict(**group,contrast=trial,**person))
        if arm not in ("affinity","hard"):
            continue
        row = dict(**group,trial=int(phase),observed=w["actual_refill"],mode=w["mode"],floor=w["floor"],
                   **{m:s["refill"] for m,s in w["modes"].items()},
                   gross=proof["saved"],transferred=proof["transferred"],net=proof["net_saved"],
                   direct=proof["direct_saved"],link_count=len(proof["links"]),max_extra=proof["worst_cost"],
                   different_width=proof["changed_width_steps"],first_change=proof["first_queue"]["at"],
                   first_victims=proof["first_victims"]["at"],handoff_count=len(w["handoffs"]))
        row.update(original_over_off=row["original"]/row["off"],
                   gap_to_bound=row["observed"]-row["floor"],
                   possible_20pct=5*row["floor"]<=4*row["observed"],
                   stable_gain=row["original"]-row["stable"],depth_gain=row["original"]-row["depth"],
                   time_gain=row["original"]-row["time"],posthoc_gain=row["original"]-row["release_mark"])
        design.append(row)
        counts = Counter(flag for e in d for flag in e["states"].values())
        orders.append(dict(**group,**{s:counts[s] for s in ("new","zero","old","decode","missing")},
                 stale=sum(e["stale"] for e in d),decisions=len(d),choices=sum(e["observed"]!=None for e in d),
                 same=sum(e["A"]==e["H"] for e in d),opposite=sum(e["H"]!=e["class_reverse"] for e in d),
                 marginal=sum(e["marginal"]!=e["H"] for e in d),
                 first_A_H=next((e["index"] for e in d if e["A"]!=e["H"]),None),
                 first_marginal=next((e["index"] for e in d if e["marginal"]!=e["H"]),None),
                 reasons=dict(Counter(e["reason"] for e in d))))
    for cname,arm in product(("fixed","rotate"),("affinity","hard")):
        subset = [s for s in design if s["condition"]==cname and s["arm"]==arm]
        require(len(subset)==4,"original trajectories")
        keys = ["observed","off","original","stable","depth","time","floor","gap_to_bound","net",
                "transferred","original_over_off","stable_gain","depth_gain","time_gain","posthoc_gain"]
        out = dict(condition=cname,arm=arm,**{k:median(s[k] for s in subset) for k in keys})
        out.update(count_only=sum(x["original_over_off"]<=.8 for x in subset),
                   shifted=sum(x["transferred"]>0 for x in subset),
                   worst_cost=max(x["max_extra"] for x in subset))
        summary.append(out)
    return rows,summary,design,orders,recorded


def matrices(p):
    schedule,templates = [],[]
    for job in p["jobs"].values():
        if job["series"] not in ("dev","aa","p4"):
            continue
        for n,g in enumerate(job["groups"]):
            name = g[0][1]
            schedule.append(dict(planned=job["id"],sequence=n+1,input=name,
                                 arms=[x[2] for x in g],order=p["geometry"].get(name,{}).get("order"),
                                 waits=p["geometry"].get(name,{}).get("waits")))
    for name,c in p["cases"].items():
        if c["kind"]=="feedback":
            for key,r in p["geometry"][name]["questions"].items():
                templates.append(dict(planned=name,question_id=key,cell=c["cell9"],
                         **r["lengths"],sentences=r["sentences"],alignment=r["alignment"],native=r["native"],
                         segmented=r["actual"],max_context=r["context_bound"],same_text=r["same_text"],
                         same_ids=r["same_ids"],start=r["generation_start"]))
    require(len(templates)==64,"feedback matrix")
    return schedule,templates


def chart(rows):
    # Individual paired values, not a curve fitted to four observations.
    head = ['<svg xmlns="http://www.w3.org/2000/svg" width="1180" height="628" viewBox="0 0 1180 628">',
            '<title>同一轨迹重放　节省怎样被额外补算抵消</title>',
            '<rect width="1180" height="628" fill="#f6f7f1"/>',
            '<g font-family="Microsoft YaHei, Noto Sans CJK SC, sans-serif" fill="#132e3b">']
    def text(x,y,label,size=16,attr=""):
        head.append(f'<text x="{x}" y="{y}" font-size="{size}" {attr}>{label}</text>')
    text(38,43,"同一轨迹重放 · 保护带来的节省与转移",26,'font-weight="bold"')
    text(38,73,"第八轮真实分配顺序和内容固定，仅重算回收动作。每行一窗，数字为历史位置数。",16)
    for x,color,label in ((698,"#067962","救回"),(807,"#cf653b","额外补算"),(950,"#162f48","净少补算")):
        head.append(f'<rect x="{x}" y="35" width="15" height="15" fill="{color}"/>')
        text(x+22,49,label)
    for k,(case,arm) in enumerate(product(("fixed","rotate"),("affinity","hard"))):
        x,y = 38+(k%2)*560,123+(k//2)*232
        subset = [r for r in rows if r["condition"]==case and r["arm"]==arm]
        title = ("固定等待" if case=="fixed" else "轮换等待")+"  /  "+("Affinity 轨迹" if arm=="affinity" else "hard 轨迹")
        text(x,y,title,19,'font-weight="bold"')
        text(x+388,y,"中位 "+str(int(median(z["net"] for z in subset))),17,'font-weight="bold"')
        for j,r in enumerate(subset):
            h = y+29+40*j
            text(x,h+8,str(r["trial"]),15)
            origin = x+152
            for s,color in ((r["gross"],"#067962"),(-r["transferred"],"#cf653b")):
                head.append(f'<rect x="{origin+.46*min(0,s)}" y="{h-10}" width="{abs(s)*.46}" height="20" fill="{color}"/>')
            head.append(f'<path d="M{origin} {h-14}v28" stroke="#132e3b"/>')
            text(x+431,h+6,str(r["net"]),19,'font-weight="bold"')
            text(x+475,h+5,("−" if r["transferred"] else "")+str(r["transferred"]),13,'fill="#9e492a"')
    text(38,591,"净少补算 = 救回 − 转给其他回访的额外补算。关闭侧和开启侧独立推进，不能据此推算时间。",16)
    text(38,614,"R9　/　16 个历史窗口　·　固定条件主比较未获得新的 GPU 测试窗",14,'fill="#48616d"')
    return "\n".join(head+["</g></svg>"])


def build(check=False):
    p,q = study9.verify()
    result,actual = incident9.recover(p,q,not check)
    table(OUT/"calibration.csv",actual["windows"],check)
    for name,rows in zip(("requests","steps","events"),reference(p,q,actual)):
        table(OUT/("calibration-"+name+".csv"),rows,check)
    data,summary,design,orders,recorded = old_study()
    schedule,templates = matrices(p)
    for name,rows in (("paired",design),("summary",summary),("decisions",orders),
                      ("by-identity",recorded),("order",schedule),("templates",templates)):
        table(OUT/(name+".csv"),rows,check)
    as_text(OUT/"savings.svg",chart(design),check)
    from .page9 import page
    as_text(BASE/"index.html",page(data,summary,result),check)
    return summary


if __name__=="__main__":
    print(json.dumps(build(),ensure_ascii=False))
