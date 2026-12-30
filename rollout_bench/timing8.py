"""Descriptive decomposition of matched and unmatched work within blind labels."""
from collections import defaultdict
from statistics import median
from .study8 import load, ROOT8, require
from .audit8 import OUT
from .archive5 import table
from .round3_stats import read_records
from .offline7 import ci


def timings(raw):
    steps,_ = read_records(raw["steps"].encode())
    by = defaultdict(list)
    for a,b in zip(steps,steps[1:]):
        # Match exact scheduled start positions and token counts up to identity.
        sig = (a["prefill"],a["decode"],tuple(sorted((i,n) for _,i,n in a["tasks"])))
        by[sig].append((b["ns"]-a["ns"])/1e6)
    start = (steps[0]["ns"]/1e9-raw["trace"]["zero"])*1000
    end = raw["duration"]*1000-start-(steps[-1]["ns"]-steps[0]["ns"])/1e6
    return by,start,end


def main(out=OUT/"summary"):
    data = []
    for j in range(4):
        folder, = [f.parent for f in (ROOT8/f"aa-{j:02d}").glob("attempt-*/finished.json")]
        for c in ("long_tool","partial7"):
            a,b = [load(folder/"raw"/f"{800+j}-{c}-blind_{k}.json.gz") for k in "AB"]
            x,xa,xb = timings(a)
            y,ya,yb = timings(b)
            matched,unmatched_a,unmatched_b,decode = [],[],[],[]
            for k in sorted(set(x)|set(y)):
                n = min(len(x[k]),len(y[k]))
                matched.extend(l-r for l,r in zip(x[k],y[k]))
                if not k[0]:
                    decode.extend(l-r for l,r in zip(x[k],y[k]))
                unmatched_a.extend(x[k][n:])
                unmatched_b.extend(y[k][n:])
            body = sum(matched)
            remain = sum(unmatched_a)-sum(unmatched_b)
            diff = 1000*(a["duration"]-b["duration"])
            require(abs(diff-(body+remain+xa-ya+xb-yb))<.0001,"unexplained interval")
            data.append(dict(job=a["job"],case=c,matched=len(matched),unmatched_a=len(unmatched_a),
                      unmatched_b=len(unmatched_b),delta_ms=diff,matched_ms=body,unmatched_ms=remain,
                      start_ms=xa-ya,end_ms=xb-yb,pure_n=len(decode),pure_ms=sum(decode),
                      median_pure=median(decode) if decode else None,
                      median_matched=median(matched) if matched else None))
    table(out/"aa-work.csv",data)
    return data


if __name__=="__main__":
    for x in main():
        print(x["job"],x["case"],x["matched"],*[round(x[k],2) for k in
              ("delta_ms","matched_ms","unmatched_ms","pure_ms")])
