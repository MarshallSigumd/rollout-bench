"""Conditional fixed-peak lower bound for the original EH long-tool windows."""
from collections import defaultdict
from .metrics7 import _Copies, _tokens
from .study8 import R7, load, require, read, sha
from .audit8 import OUT
from .archive5 import table
from .round3_stats import read_records


def original(f,plan):
    r = load(f)
    require(any(q["sha"]==sha(f) for q in read(f.parents[1]/"finished.json")["rows"]),"source")
    calls = {q["seed"]:q for q in r["requests"]}
    _,paths,_ = _tokens(r,plan,calls)
    pool = _Copies(calls,paths)
    rows,done = read_records(r["steps"].encode())
    end = defaultdict(list)
    for q in done:
        end[q["step"]].append(q["seed"])
    idle,later,started = set(),set(),set()
    for i,s in enumerate(rows):
        change = pool.run(s)["slot_changes"]
        started.update(t[0] for t in s["tasks"])
        if i==262:
            idle = {(k,v) for k,v in pool.version.items() if k not in pool.refs}
            left = set(calls)-started
            live = {pool.node[k] for k in pool.refs if k in pool.node}
            original = set().union(*(paths[k][:32] for k in left))-live
            need = set().union(*(paths[k][:(calls[k]["history_tokens"]-1)//16] for k in left))-live
            tail = sum(1+(calls[k]["history_tokens"]-1)%16 for k in left)
            target = (len(need)-s["free"])*16+tail
            actual = sum(calls[k]["history_refill_tokens"] for k in left)
        if i>262:
            for change_row in change:
                if len(change_row)>1 and change_row[0] in left:
                    later.update(tuple(x) for x in change_row[1])
        for k in end[s["step"]]:
            pool.release(k)
    require((len(left),rows[262]["active"],len(idle),len(original),len(need),tail,target,actual)
            ==(4,128,20,62,74,64,928,928) and idle<=later,"peak bound")
    return dict(window=r["window"],step=262,active=rows[262]["active"],idle=len(idle),
                hits=len(idle&later),input_blocks=len(original),total_blocks=len(need),
                tail=tail,bound=target,refill=actual,slot_versions=sorted(idle))


def main(dest=OUT/"summary"):
    plan = load(R7/"frozen"/"qwen.json.gz")["long_tool"]
    rows = [original(f,plan) for f in sorted(R7.glob("early-*/*/raw/*-long_tool-EH.json.gz"))]
    require(len(rows)==4,"EH count")
    table(dest/"original-peak.csv",rows)
    return rows
