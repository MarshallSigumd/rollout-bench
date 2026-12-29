"""P2 post hoc comparison of snapshots, group releases and actual overlap.

Only track completed same-salt idle paths. Foreign cached slots have no usable
identity for this window. A wait is never assigned a hypothetical new peak.
"""
from collections import defaultdict
from .archive5 import table
from .audit7 import OUT
from .metrics7 import _Copies, _tokens
from .round3_stats import read_records
from .secondary7 import WIDTH
from .study7 import DEST, FROZEN, load, read, require


def slots(raw,plan):
    steps,done = read_records(raw["steps"].encode())
    calls = {r["seed"]:r for r in raw["requests"]}
    prompts,paths,_ = _tokens(raw,plan,calls)
    copies = _Copies(calls,paths)
    ends = {r["seed"]:r["step"] for r in done}
    start,peaks,at = {},{},{}
    release = defaultdict(list)
    for k,s in ends.items():
        release[s].append(k)
    for s in steps:
        i = s["step"]
        peaks[i] = copies.run(s)["peak"]
        for k,_,_ in s["tasks"]:
            start.setdefault(k,i)
        for phase in ("scheduled","released"):
            if phase=="released":
                for k in release[i]:
                    copies.release(k)
            busy = len(copies.refs)
            idle = len(copies.node.keys()-copies.refs.keys())
            require(0<=idle<=s["usable"]-busy,"idle versions")
            at[i,phase] = (busy,s["usable"]-busy,idle)
    require(not copies.refs,"pending blocks")
    keys = {(v["trajectory"],v["turn"]):k for k,v in calls.items()}
    for i,e in enumerate(raw["trace"]["decisions"]):
        if not e["active"]:
            continue
        d,s,chosen = e["detail"],e.get("sample"),e["index"]
        active = [keys[tuple(x)] for x in e["active"]]
        cases = defaultdict(list)
        for k in active:
            cases[tuple(prompts[k])].append(k)
        until = min(max(ends[k] for k in members) for members in cases.values())
        predicted = d["group_steps7"]
        point = s["step"] if s else None
        state = at.get((point,s["phase"])) if s else None
        if state is not None:
            require(state[0]==s["used"],"snapshot does not match block reconstruction")
        choices = [j for j,w in enumerate(d["width7"]) if not w["sibling"]]
        # One row per decision. Preserve the complete vector in the original log.
        if not choices:
            continue
        opened = chosen in choices
        j = chosen if opened else next((n for n in choices if n in d["hard7"]),choices[0])
        w = d["width7"][j]
        target = keys[tuple(e["ready"][j])]
        overlap = opened and start[target]<=until
        peak = max((peaks[t] for t in range(start[target],until+1)),default=None) if overlap else None
        delta = until-point if state is not None else None
        yield dict(job=raw["job"],window=raw["window"],case=raw["case"],strategy=raw["strategy"],
                   decision=i,active=len(active),observed=d["states7"],progress=d["progress7"],
                   trusted=d["fresh"],snapshot=point,phase=s["phase"] if s else None,
                   busy=state[0] if state else None,free=state[1] if state else None,
                   same_window_idle=state[2] if state else None,actual_group_release=until,
                   predicted_steps=predicted,observed_steps=delta,
                   step_error=delta-predicted if delta is not None and predicted is not None else None,
                   hard_fit=bool(set(choices).intersection(d["hard7"])),
                   fit=bool(set(choices).intersection(d["fit7"])),
                   first_candidate=j,full=d["candidates"][j][0],excess=d["excess"],whole=w["whole"],
                   partial=w["partial"],margin=w["margin"],forecast_peak=w["peak"],
                   chosen=chosen,opened=opened,overlap=overlap,overlap_peak=peak,
                   first_schedule=start[target] if opened else None,
                   peak_error=peak-w["peak"] if peak is not None and w["peak"] is not None else None)


def analyze(stage):
    plans = load(FROZEN/"qwen.json.gz")
    events = []
    for folder in sorted(DEST.glob(stage+"-*/attempt-*")):
        for _,case,arm,label,role in read(folder/"manifest.json")["order"]:
            if role=="test" and arm in WIDTH:
                raw = load(folder/"raw"/(label+".json.gz"))
                events.extend(slots(raw,plans[case]))
    table(OUT/stage/"release.csv",events)
    print(stage,"opening decisions",len(events))


if __name__=="__main__":
    for name in ("group","group_off"):
        analyze(name)
