"""Original-path decisions and independent complete-block accounting. No model."""
from copy import deepcopy
from itertools import combinations, chain
from collections import Counter
from statistics import median

from . import choice8, branches7
from .study7 import ROOT, FROZEN, DEST as R7, read, write, require, load, sha, digest
from .study3 import states_for
from .dispatch5 import advance
from .archive5 import table
from .round3_stats import read_records

ROOT8 = ROOT/"experiments"/"round8"
CREDITS = (0,16,17,18,19,20,999)


def blocks(s,roots=False):
    n = len(s.trajectory.prompt_ids) if roots else len(s.prompt)-1
    return {tuple(s.prompt[:k]) for k in range(16,n+1,16)}


def union(items):
    return set().union(*items)


def subset_stats(nodes, private, cap=148):
    """Enumerate the residual batch. Independent of any proposed queue order."""
    h = len(union(nodes))
    out = []
    for j in range(len(nodes)):
        rest = [i for i in range(len(nodes)) if i!=j]
        u = h-len(union(nodes[i] for i in rest))
        upper = sum(x <= cap for x in
                    [h-u-16+sum(sorted(private[i] for i in rest)[:k])
                     for k in range(1,len(nodes))])
        sets = []
        for k in range(1,len(nodes)):
            for a in combinations(rest,k):
                d = sum(private[i] for i in a)
                f = len(union(nodes[i] for i in a))+d
                if max(f,h-u-16+d)<=cap:
                    sets.append(a)
        w = max(map(len,sets),default=0)
        out.append(dict(H=h,U=u,d=private[j],Ud=u+private[j],upper=upper,W=w,
                        maximal=[list(a) for a in sets if len(a)==w]))
    return out


def rankings(rows):
    return {"_".join(keys):max(range(len(rows)),key=lambda i:tuple(rows[i][k] for k in keys))
            for keys in (("U",),("Ud",),("upper",),("upper","U"),("upper","Ud"),("W",))}


def constructed():
    nodes = []
    for i,(g,n) in enumerate(zip("ABCCDD",(1,2,24,24,25,25))):
        node = {"root"} | ({"bc"} if g in "BC" else set())
        node.update(g+str(j) for j in range(n-len(node)))
        node.update("id%d-%d"%(i,j) for j in range(32-len(node)))
        nodes.append(node)
    results = []
    for sizes,expect in [([17]+[38]*5,[2,3]),([50,82,33,33,50,50],[3,2]),
                         ([33,50,33,66,33,66],[2,3])]:
        d = [(64+t+192+14)//16 for t in sizes]
        a = subset_stats(nodes,d)
        r = rankings(a)
        require(a[0]["H"]==139 and [s["U"] for s in a]==[31,30,8,8,7,7]
                and [s["W"] for s in a[:2]]==expect and r["upper_Ud"]==r["W"]
                and 139-16+max(d)<=148 and 139-16+sum(sorted(d)[:2])>148,"synthetic bound")
        results.append(dict(lengths=sizes,ranking=r,rows=a))
    return results


def first_steps(raw):
    rows,_ = read_records(raw["steps"].encode())
    starts = {}
    for i,s in enumerate(rows):
        for k,_,_ in s["tasks"]:
            starts.setdefault(k,i)
    return {r["trajectory"]:starts[r["seed"]] for r in raw["requests"] if r["turn"]==2}


def inspect(raw,plan):
    # Replay the recorded actions. Alternative decisions do not advance an imagined engine.
    states = {s.trajectory.id:s for s in states_for(plan,raw["repeat"])}
    replies = {(r["trajectory"],r["turn"]):r for r in raw["tokens"]}
    paths,price = {},{}
    def state(tag):
        k,t = tag
        s = states[k]
        if t==2 and s.turn==1:
            item = replies[k,1]
            advance(s,item["output_ids"],item["observation"],True)
        require(s.turn==t,"impossible clock")
        if (k,t) not in paths:
            paths[k,t] = blocks(s)
            price[k,t] = (len(s.prompt)+s.trajectory.budgets[t-1]+14)//16
        return s
    p = choice8.Choice(148,8,"V")
    chosen,compare = [],[]
    second,fourth = None,None
    diffs = {}
    for i,e in enumerate(raw["trace"]["decisions"]):
        live,q,tools = [[state(tag) for tag in e[name]] for name in ("active","ready","sleeping")]
        args = q,live,e["at"],tools,e["sample"]
        old = e["index"]
        if len(chosen)==1 and second is None:
            clones = [deepcopy(p) for _ in range(2)]
        v = choice8.decide(p,*args)
        z = p.last["v8"]
        require(v==e["detail"].get("v7",{}).get("validated",old),"V replay mismatch")
        a = list(map(tuple,e["active"]))
        ready = list(map(tuple,e["ready"]))
        present = union(paths[k] for k in a)
        h = union(blocks(s,True) for s in q+tools if s.turn==2)-present
        reserved = len(present)+sum(price[k]-len(paths[k]) for k in a)
        f = [reserved+price[k]-len(present&paths[k])+z["extra"] for k in ready]
        r = [len(h-paths[k]) for k in ready]
        require(z["hard"]==f and r==p.last["dormant_roots"],"independent charge")
        alternatives = {}
        for b in CREDITS:
            costs = ([x+max(0,y-(b if z["valid"] and t==2 else 0))
                      for x,y,(_,t) in zip(f,r,ready)] if p.completed else z["p16"])
            ok,j = branches7.choose(costs,148,z["rank"],z["aged"],z["drain"])
            if j!=v:
                diffs.setdefault(str(b),[i,len(chosen)+1,j,v])
            alternatives[str(b)] = [j,ok,min(costs)]
        require(v==alternatives["16"][0],"V price")
        compare.append(dict(decision=i,n=len(chosen),real=old,valid=z["valid"],state=z["states"],
                            hard=f,R=r,actions=alternatives))
        if z["chance"]:
            trials = []
            for name,clone in zip(("S16","D16"),clones):
                clone.variant = name
                j = choice8.replay(clone,*args)
                require(j==(z["same" if name=="S16" else "diff"] if z["hit"] else v),
                        "assignment mismatch")
                trials.append(j)
            second = dict(decision=i,hit=z["hit"],misses=z["misses"],v=v,trials=trials,
                          ready=e["ready"],actual=old)
            if z["hit"]:
                nodes = [blocks(s,True) for s in q]
                require(all(len(paths[ready[j]]&paths[ready[k]])==len(nodes[j]&nodes[k])
                            for j,k in combinations(range(len(q)),2)),"extra sharing")
                rows = subset_stats(nodes,[x-32 for x in f])
                rank = rankings(rows)
                require(all(x==z["same"] for x in rank.values()),"independent rank split")
                second.update(stats=rows,rank=rank)
        if len(chosen)==3 and fourth is None:
            fourth = dict(decision=i,minima=[alternatives[str(b)][2] for b in CREDITS],
                          state=z["states"],valid=z["valid"])
        if old is not None:
            s = q[old]
            if s.turn==2:
                chosen.append(s.trajectory.id)
            p.commit(s)
            # On historical trajectories track actual bypass counts and commitments.
            if v!=old:
                p.previous = set(map(choice8.key,live+[s]))
                for j,x in enumerate(q):
                    p.bypass[choice8.key(x)] = z["bypass"][j]+int(j<old)
        elif v is not None:
            p.previous = set(map(choice8.key,live))
            for j,x in enumerate(q):
                p.bypass[choice8.key(x)] = z["bypass"][j]
    steps = first_steps(raw)
    ordered = sorted(steps.values())
    return dict(window=raw["window"],case=raw["case"],arm=raw["strategy"],second=second,
                fourth=fourth,diff=diffs,returns=chosen,steps=steps,G=ordered[3]-ordered[2],
                relation="S" if states[chosen[0]].trajectory.group_id==
                states[chosen[1]].trajectory.group_id else "D",compare=compare)


def main(out=ROOT8/"offline"):
    plans = load(FROZEN/"qwen.json.gz")
    lock = read(FROZEN/"lock.json")
    require(sha(FROZEN/"qwen.json.gz")==lock["files"]["qwen.json.gz"],"changed R7 input")
    records = []
    for c,arm,count in [("partial7","*",20),("long_tool","V",12),("independent","*",20)]:
        files = sorted(R7.glob("*/*/raw/*-"+c+"-"+arm+".json.gz"))
        require(len(files)==count,"R7 window count")
        for f in files:
            raw = load(f)
            receipt = read(f.parents[1]/"finished.json")
            require(any(x["sha"]==sha(f) for x in receipt["rows"]) and
                    raw["plan_hash"]==digest(plans[c]),"receipt")
            if c=="independent":
                require(all(r["turn"]==1 for r in raw["requests"]),"not single turn")
                row = dict(window=raw["window"],case=c,arm=raw["strategy"],second=None)
            else:
                row = inspect(raw,plans[c])
            records.append(dict(row,path=f.relative_to(R7).as_posix(),sha=sha(f)))
    a = records[:20]
    v = [x for x in a if x["arm"]=="V"]
    require(len(v)==4 and sum(x["second"]["hit"] for x in v)>=2 and
            all(x["second"]["hit"] and x["fourth"]["valid"] and x["fourth"]["state"]==["new"] for x in a)
            and not any(x["second"] and x["second"]["hit"] for x in records[20:]),"opportunity")
    require(Counter((x["relation"],x["G"]) for x in a)=={("S",0):3,("S",1):8,("D",192):9},
            "R7 timing")
    data = [dict(window=x["window"],relation=x["relation"],G=x["G"],second=x["second"]["decision"],
                 S=x["second"]["trials"][0],D=x["second"]["trials"][1],v=x["second"]["v"],
                 fourth=x["fourth"]["decision"],**{"b"+str(b):u for b,u in zip(CREDITS,x["fourth"]["minima"])},
                 **{"split"+str(b):x["diff"].get(str(b),[None,None])[1] for b in CREDITS})
            for x in a]
    write(out/"original.json",records)
    write(out/"constructed.json",constructed())
    table(out/"fourth.csv",data)
    print("P1 offline",len(v),len(a),len(records),[sum(x["b"+str(b)]<=148 for x in data) for b in CREDITS])


if __name__=="__main__":
    main()
