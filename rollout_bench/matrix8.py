"""Frozen role rotations, independent position lotteries and exact token geometries."""
from copy import deepcopy
from itertools import combinations
from random import Random
import json
from .study7 import FROZEN as PREV, read, load, require, digest
from .round3_data import _records, _observation, DATA
from .loads7 import _paired_prompt
from .choice8 import ARMS
from .unseen8 import TARGET
from . import feedback8

CONDITIONS = ("fixed","rotate")
BOUND = ("b464","b496","c4","pool152")
WAIT = ((0,250),(250,500),(500,250),(250,0))
SEED = 830010
BLIND = ["blind_A","blind_B"]
PRINCIPAL = ["S16","D16"]


def group(rep,case,arms):
    return [[rep,case,k,f"{rep}-{case}-{k}","test"] for k in arms]


def order(arms,j,i):
    u = list(arms)
    q = (min(j,3-j)+i)%len(u)
    u = u[q:]+u[:q]
    return u if j<2 else list(reversed(u))


def design(lottery):
    require(len(lottery)==12 and all(type(i) is int and 0<=i<=255 for i in lottery),"coin count")
    jobs = {}
    def add(series,k,groups,pool=148,**more):
        key = f"{series}-{k:02d}"
        jobs[key] = dict(id=key,model="qwen",series=series,groups=groups,pool=pool,**more)
    for k in range(3):
        add("cal",k,[])
    for k in range(4):
        g = [group(800+k,c,order(BLIND,k,i)) for i,c in enumerate(("long_tool","partial7"))]
        add("aa",k,g if k<2 else g[::-1])
    for k in range(4):
        g = [group(810+k,c+str(k),order(ARMS,k,i)) for i,c in enumerate(CONDITIONS)]
        add("dev",k,g if k<2 else g[::-1])
    for k,b in enumerate(lottery):
        positions = [k%4,7-k%4]
        other = list(ARMS[2:])
        Random(SEED+k).shuffle(other)
        for idx,arm in zip(positions,PRINCIPAL if b%2==0 else PRINCIPAL[::-1]):
            other.insert(idx,arm)
        add("confirm",k,[group(820+k,f"hold{k:02d}",other)],positions=positions,byte=b)
    for k in range(4):
        g = [group(840+k,c+"_"+str(k),order(["S16","D16","V","V18"],k,i))
             for i,c in enumerate(BOUND)]
        services = [(148,g[:3] if k<2 else g[:3][::-1]),(152,g[-1:])]
        Random(SEED+100+k).shuffle(services)
        for j,(pool,groups) in enumerate(services):
            add("bound",2*k+j,groups,pool,block=k)
    for k,cases in enumerate(feedback8.orders()):
        add("p4",k,[group(850+k,c,["affinity"]) for c in cases])
    n = {s:sum(len(g) for job in jobs.values() if job["series"]==s for g in job["groups"])
         for s in ["cal","aa","dev","confirm","bound","p4"]}
    require(n==dict(cal=0,aa=16,dev=64,confirm=96,bound=64,p4=20),"matrix size")
    return jobs


def geometry(rows,common):
    cross,within = [],[]
    for x,y in combinations(rows,2):
        k = next((i for i,(t,s) in enumerate(zip(x["prompt_ids"],y["prompt_ids"])) if t!=s),512)
        (within if x["group_id"]==y["group_id"] else cross).append(k)
    require(within==[common]*4 and len(cross)==24 and min(cross)>=16 and max(cross)==26,
            f"prefix geometry {common}, {within}, {cross}")
    return dict(within=within,cross=cross,order=[p["id"] for p in rows],
                observation=[len(p["observations"][0]) for p in rows],
                waits=[p["wait_ms"] for p in rows])


def rotate(rows,k,jitter=False):
    # Rotate genuine topic positions. The front sample alternates within each topic.
    idx = {(int(p["group_id"][1:]),p["sample_id"]):p for p in rows}
    out = []
    for side in (0,1):
        for i in range(4):
            g = (i+k)%4
            s = (g+k//2+side)%2
            wait = WAIT[(g+k)%4][s] if jitter else 250
            out.append(dict(idx[g,s],wait_ms=wait))
    require(sum(p["wait_ms"] for p in out)==2000,"tool budget")
    return out


def inputs(tok):
    ref = read(PREV/"protocol.json")
    prev = load(PREV/"qwen.json.gz")
    cases,plans,geo = {},{},{}
    for c in ("four","long_tool","partial7"):
        cases[c] = ref["cases"][c]
        plans[c] = prev[c]
        require(digest(prev[c])==ref["plans"]["qwen"][c],"R7 input")
    geo["partial7"] = geometry(plans["partial7"],480)
    def install(name,k,common=480,limit=8,new=None,skew=False):
        data = deepcopy(prev["partial7"])
        for i in range(4):
            q = new[i] if new else _records("test")[i]
            # Some pairs of demonstrations share an initial sentence. Enforce one
            # complete cross-topic block at the template boundary before inference.
            for offset in range(144):
                pair = _paired_prompt(tok,q["question"],("Plan. Await result.","Think. Await result."),
                                      512,i+offset,common)
                prior = [x for x in data if int(x["group_id"][1:])<i]
                if all(x["prompt_ids"][:27]!=pair[0]["prompt_ids"][:27] for x in prior):
                    break
            for row in data:
                if row["group_id"]==f"g{i:04d}":
                    row.update(pair[row["sample_id"]])
                    if new:
                        row.update(calculator=q["calculator"],observations=[_observation(tok,q["calculator"])],
                                   reference=q["reference"],source_line=q["line"])
        if not new and common==480:
            require(digest(data)==digest(prev["partial7"]),"source variants changed")
        cases[name] = dict(cases["partial7"],name=name,description=name,concurrency=limit,
                           shared_pair7=common,waits8="rotating" if skew else "constant")
        plans[name] = rotate(data,k,skew)
        geo[name] = geometry(plans[name],common)
    for k in range(4):
        for c in CONDITIONS:
            install(c+str(k),k,skew=c=="rotate")
        for c in BOUND:
            install(c+"_"+str(k),k,int(c[1:]) if c.startswith("b") else 480,4 if c=="c4" else 8)
    new = [json.loads(x) for x in TARGET.read_bytes().splitlines()]
    require(len(new)==len({q["question"] for q in new})==48 and
            not {x["question"] for x in _records("test")}.intersection(q["question"] for q in new)
            and min(x["line"] for x in new)>200,"held-out data")
    for k in range(12):
        install(f"hold{k:02d}",k,new=new[k*4:k*4+4])
    for name,c in feedback8.cases().items():
        cases[name] = c
        plans[name] = feedback8.plan(c,tok,2048,42)
    return cases,plans,geo
