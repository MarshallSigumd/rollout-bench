"""Single constrained draw for development. Two fresh OS bytes per confirmation pair of conditions."""
from copy import deepcopy
from itertools import permutations, product
import json
import hashlib
import runpy
from pathlib import Path
from random import Random

from . import matrix8, study8
from .archive5 import add
from .client9 import CELLS, BASE
from .loads7 import _paired_prompt
from .round3_data import _calculator, _records, _observation, DATA
from .study7 import read, write, digest, require, ROOT

BOOT = 903019
HELD = DATA.parent/"round9"/"test.jsonl"
PLAN = BASE/"frozen"
PAIRS = (("A0","A1"),("H0","H1"),("AS","AD"))


def candidates(kind):
    # Select pair positions, then assign directions from independent contrasts
    # of row parity and condition order. Rank sums are exact, not in expectation.
    def layout(row,order):
        first,alt = divmod(row,2)
        rev = (alt!=kind,(alt+first+kind)%2==1,alt==(first*kind))
        return tuple(a for k in order for a in PAIRS[k][::(-1 if rev[k] else 1)])
    for block in permutations(list(permutations(range(3))),4):
        rows = [layout(i,p) for i,p in enumerate(block)]
        places = [[s.index(a)+1 for s in rows] for a in CELLS]
        if all(len(set(r))==4 and sum(r)==14 and 3<sum(r[:2])<11 for r in places):
            yield rows


def templates():
    for f,r in product(candidates(0),candidates(1)):
        if any(len({s.index(a) for s in f+r})!=6 for a in CELLS):
            continue
        if any((f[i][-1]==r[i][0] if i<2 else r[i][-1]==f[i][0]) for i in range(4)):
            continue
        yield f,r


def development(seed):
    rng = Random(seed)
    options = list(templates())
    require(len(options)==22,"schedule family")
    code = rng.randrange(len(options))
    f,r = options[code]
    a,b = [0,3],[1,2]
    if rng.getrandbits(1):
        a,b = b,a
    rng.shuffle(a)
    rng.shuffle(b)
    mapping = [a[0],b[0],b[1],a[1]]
    orders = []
    for k,i in enumerate(mapping):
        windows = [matrix8.group(910+k,name+str(k),arms[i])
                   for name,arms in (("fixed",f),("rotate",r))]
        orders.append(windows if i<2 else windows[::-1])
    for key in ("fixed","rotate"):
        dirs,conds = [],[]
        for pair in orders:
            g = next(g for g in pair if g[0][1].startswith(key))
            labels = [u[2] for u in g]
            dirs.append([labels.index(x)<labels.index(y) for x,y in PAIRS])
            conds.append(g==pair[0])
        for column in zip(*dirs):
            require(len(set(zip(conds,column)))==4,"unbalanced precedence")
        for group in ((0,3),(1,2)):
            i,j = group
            require(conds[i]!=conds[j] and dirs[i][0]!=dirs[j][0],"wait alias")
    return code,mapping,orders


def design(lottery):
    from . import feedback9
    jobs = {}
    def add_job(stage,k,groups,**kw):
        name = f"{stage}-{k:02d}"
        jobs[name] = dict(id=name,model="qwen",series=stage,groups=groups,pool=148,**kw)
    for k in range(3):
        add_job("cal",k,[])
    for k in range(4):
        g = [matrix8.group(900+k,c,matrix8.BLIND[::1 if (k+i)%2==0 else -1])
             for i,c in enumerate(("long_tool","partial7"))]
        add_job("aa",k,g if k<2 else g[::-1])
    index,perm,orders = development(lottery["seed"])
    for k,groups in enumerate(orders):
        add_job("dev",k,groups,template=index,row=perm[k])
    for k,cases in enumerate(feedback9.orders()):
        add_job("p4",k,[matrix8.group(feedback9.START+k,c,["A0"]) for c in cases])
    coins = lottery["coins"]
    require(len(coins)==32 and all(type(x) is int and 0<=x<256 for x in coins),"entropy")
    seq = [1,-1]*8
    Random(lottery["order_seed"]).shuffle(seq)
    for k,s in enumerate(seq):
        pair = []
        for i,name in enumerate(("fixed","rotate")):
            order = list(PAIRS[0])[::1 if coins[2*k+i]%2==0 else -1]
            pair.append(matrix8.group(920+k,f"{name}_new{k:02d}",order))
        add_job("confirm",k,pair[::s])
    require([sum(len(g) for job in jobs.values() if job["series"]==s for g in job["groups"])
             for s in ("cal","aa","dev","p4","confirm")]==[0,16,48,16,64],"matrix count")
    return jobs


def pack(tok,q,i,prior):
    observation = _observation(tok,q["calculator"])
    require(50<=(512+64+len(observation)+192+14)//16<=51,"tool charge")
    for offset in range(144):
        pair = _paired_prompt(tok,q["question"],("Plan. Await result.","Think. Await result."),
                              512,i+offset,480)
        if any(x[:27]==pair[0]["prompt_ids"][:27] for x in prior):
            continue
        if pair[0]["prompt_ids"][:480]!=pair[1]["prompt_ids"][:480] or (
                pair[0]["prompt_ids"][480]==pair[1]["prompt_ids"][480]):
            raise ValueError("branch")
        if any(x[:16]!=pair[0]["prompt_ids"][:16] for x in prior):
            raise ValueError("geometry")
        return pair,observation
    raise ValueError("examples")


def normalize(text):
    return " ".join(text.lower().split())


def select(tok,raw):
    source = runpy.run_path(str(DATA/"fetch_gsm8k.py"))
    require(hashlib.sha256(raw).hexdigest()==source["FILES"][1][-1],"wrong GSM8K revision")
    old = [json.loads(b) for b in matrix8.TARGET.read_bytes().splitlines()]
    bank = read(ROOT/"configs"/"round8_questions.json")
    exclude = {normalize(u["question"]) for u in [*old,*_records("train"),*_records("test"),
                                                  *bank["new"],*bank["old"]] if "question" in u}
    lines = {q["line"] for q in old}
    # Verify template and token geometry with fictitious problems before real screening.
    fake = []
    for i in range(4):
        pair,obs = pack(tok,dict(question=f"An example shelf has {i+2} trays of five pens. How many pens?",
                                 calculator="2*5 = 10"),i,[x["prompt_ids"] for x in fake])
        fake.extend(dict(row,group_id=i,id=len(fake)+j,observations=[obs],wait_ms=250)
                    for j,row in enumerate(pair))
    geo = matrix8.geometry(fake,480)
    selected,ledger,prior = [],[],[]
    for number,b in enumerate(raw.splitlines(),1):
        row = json.loads(b)
        text = normalize(row["question"])
        reason = None
        if number<=400 or number in lines:
            reason = "reserved"
        elif text in exclude:
            reason = "duplicate"
        else:
            try:
                expr = _calculator(row["answer"])
                ref = row["answer"].split("#### ")[-1].strip()
                if not ref.isdecimal() or ref==expr.split()[-1]:
                    raise ValueError("reference")
                q = dict(line=number,question=row["question"],calculator=expr,reference=ref)
                pair,obs = pack(tok,q,len(selected)%4,prior)
                prior.extend(u["prompt_ids"] for u in pair)
                exclude.add(text)
                selected.append(q)
                if len(selected)%4==0:
                    prior = []
            except (ValueError,AssertionError,RuntimeError) as exc:
                reason = "geometry" if "charge" in str(exc) else "template_or_calculator"
        ledger.append([number,reason or "accepted"])
        if len(selected)==64:
            break
    data = b"".join((json.dumps(q,sort_keys=True)+"\n").encode() for q in selected)
    add(HELD,data)
    write(PLAN/"selection.json",dict(revision=source["REV"],source=source["FILES"][1][-1],
                  log=ledger,accepted=len(selected),fake=geo,previous=digest(old)))
    return selected


def inputs(tok,new):
    from . import feedback9
    p,prior = study8.verify()
    names = ["long_tool","partial7","four"]+[f"{c}{i}" for c in ("fixed","rotate") for i in range(4)]
    cases = {c:p["cases"][c] for c in names}
    plans = {c:prior[c] for c in names}
    geo = {c:matrix8.geometry(plans[c],480) for c in names if c not in ("four","long_tool")}
    for k in range(4):
        waits = [x["wait_ms"] for x in plans[f"rotate{k}"]]
        require(sorted(waits)==[0,0,250,250,250,250,500,500] and
                all((v==250)==(k in (1,2)) for v in waits[:4]),"wait class")
    if len(new)==64:
        for k in range(16):
            data = deepcopy(prior["partial7"])
            prompts = []
            for i,q in enumerate(new[k*4:k*4+4]):
                pair,obs = pack(tok,q,i,prompts)
                prompts.extend(x["prompt_ids"] for x in pair)
                for row in data:
                    if row["group_id"]==f"g{i:04d}":
                        row.update(pair[row["sample_id"]],calculator=q["calculator"],
                                   observations=[obs],reference=q["reference"],source_line=q["line"])
            for kind in ("fixed","rotate"):
                name = f"{kind}_new{k:02d}"
                cases[name] = dict(cases[kind+str(k%4)],name=name,description=name)
                plans[name] = matrix8.rotate(data,k%4,kind=="rotate")
                geo[name] = matrix8.geometry(plans[name],480)
    pc,pp,pg = feedback9.inputs(tok)
    return {**cases,**pc},{**plans,**pp},{**geo,**pg}


if __name__=="__main__":
    import os
    os.environ["USE_TORCH"] = "0"
    from transformers import AutoTokenizer
    p,_ = study8.verify()
    path = study8.engine6.HOME/"models"/p["models"]["qwen"]["name"]
    tok = AutoTokenizer.from_pretrained(path,local_files_only=True)
    rows = select(tok,(ROOT/"results"/"r9-local"/"source.jsonl").read_bytes())
    print("Selected",len(rows),"sets of 4",len(rows)//4)
