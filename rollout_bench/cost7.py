"""Partition measured time without attributing inter-scheduler gaps to specific kernels."""
import csv
import gzip
from collections import Counter, defaultdict
from .archive5 import table
from .audit7 import OUT
from .comparisons7 import read_csv
from .study7 import require

PARTS = ("prefill","wide_return","other")


def decompose(window,steps):
    result = {k:window[k] for k in ("stage","job","window","strategy","case","flags","steps",
              "output_tokens","decisions_ms","client_ms","sm_mhz","power_w","max_gap_ms")}
    require(len(steps)==int(window["steps"]) and steps[-1]["adjacent_ms"]=="","step count")
    counts,times = Counter(),Counter()
    for i,r in enumerate(steps[:-1]):
        require(i==int(r["step"]),"step order")
        group = ("prefill" if int(r["prefill"]) else
                 "wide_return" if int(r["pure_return_width"])>=4 else "other")
        counts[group] += 1
        times[group] += float(r["adjacent_ms"])
    elapsed = float(window["makespan_s"])*1000
    ends = elapsed - sum(times.values())
    require(ends>=-0.001 and sum(counts.values())==len(steps)-1,"intervals exceed elapsed")
    result.update(elapsed_ms=elapsed,ends_ms=ends)
    for name in PARTS:
        result[name+"_intervals"] = counts[name]
        result[name+"_ms"] = times[name]
        result[name+"_mean_ms"] = times[name]/counts[name] if counts[name] else None
    result["saving_for_five_percent_ms"] = elapsed*(1-1/1.05)
    return result


def analyze(stage):
    costs = []
    lookup = {r["window"]:r for r in read_csv(OUT/stage/"windows.csv") if r["role"]=="test"}
    for file in sorted((OUT/stage).glob("*-steps.csv.gz")):
        bywindow = defaultdict(list)
        with gzip.open(file,"rt",encoding="utf-8-sig",newline="") as f:
            for row in csv.DictReader(f):
                bywindow[row["window"]].append(row)
        costs.extend(decompose(lookup[k],v) for k,v in bywindow.items())
    require(len(costs)==len(lookup),"window count")
    table(OUT/stage/"cost.csv",costs)


if __name__=="__main__":
    for name in ("base","early","group","arrival"):
        analyze(name)
