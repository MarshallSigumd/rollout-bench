"""Offline attribution for R7. Never imported by a scheduling decision.

Step 0 is the first non-housekeeping engine step in a window. Timestamps in
milliseconds share the client's perf_counter origin on the local host. A step
timestamp marks schedule dispatch, not the end of GPU work. The last interval
has no next dispatch and is explicitly missing. first_token_ms adds the HTTP
TTFT to the worker start, so excludes their short setup offset.

A physical duplicate is an *additional slot* holding a complete identical
token path. Live and resident counts include private final input blocks and
decode. shared_duplicates restricts both copies to shareable prompt blocks
(position < N-1). A released slot remains resident until overwritten. This
is a measurement of the current window only, never a source of online credit.
Four-way shares use all return-emitting steps as denominator. *_within uses
the subset for the named phase instead. A pure step has no replay, prefill
or preemption and emits one new token per scheduled request. The low-width
tail counts steps with at most two new outputs after half the topics have
finished in the engine. The client group times are measured independently.
"""
from __future__ import annotations

from bisect import bisect_right
from collections import Counter, defaultdict
from itertools import groupby
from statistics import fmean

from .replay6 import Paths
from .round3_audit import require
from .round3_stats import read_records
from .round4_probe import analyze_blocks
from .runner import percentile
from .study3 import digest


def _p95(values):
    return percentile(list(values), .95)


def _tokens(raw, plan, calls):
    """Reconstruct inputs, including the optional one-token chat seam."""
    prefix = Paths()
    original = {r["id"]: r["prompt_ids"] for r in plan}
    replies = {(r["trajectory"], r["turn"]): r for r in raw["tokens"]}
    tags = {(r["trajectory"], r["turn"]): r for r in calls.values()}
    require(len(tags) == len(calls) == len(raw["tokens"]) and tags.keys() == replies.keys(),
            "unmatched sampling identities")
    actual, paths = {}, {}
    for tag in sorted(tags):
        tr, t = tag
        call = tags[tag]
        seed = call["seed"]
        ids = original[tr]
        if t > 1:
            previous = (tr, t-1)
            answer = replies[previous]
            ids = actual[tags[previous]["seed"]] + answer["output_ids"]
            observation = answer["observation"]
            if len(ids) + len(observation) == call["input_tokens"] + 1:
                require(observation and ids[-1] == observation[0], "wrong chat seam")
                observation = observation[1:]
            ids = ids + observation
        output = replies[tag]["output_ids"]
        require(len(ids) == call["input_tokens"] and len(output) == call["output_tokens"],
                "token count mismatch")
        actual[seed] = ids
        # The last sampled token is not forwarded through the model.
        paths[seed] = prefix.path(ids + output)
    return actual, paths, replies


def _admissions(events, calls, paths, pool, apc, origin, step_stamps):
    """First hard fit is on a real dispatcher wake-up, without soft holds.

    No future completion time or prompt enters a charge. An unrestricted
    control can submit before it ever satisfies this full-reservation test.
    """
    seed = {(r["trajectory"], r["turn"]): k for k, r in calls.items()}
    nodes = {k: set(paths[k][:(c["input_tokens"]-1)//16]) if apc else set()
             for k, c in calls.items()}
    private = {k: (c["input_tokens"]+c["budget"]+14)//16-len(nodes[k])
               for k, c in calls.items()}
    skipped, deferred, first_ready, first_fit, selected = Counter(), Counter(), {}, {}, {}
    fits = defaultdict(list)
    for number, e in enumerate(events):
        live = [seed[tuple(tag)] for tag in e["active"]]
        ready = [seed[tuple(tag)] for tag in e["ready"]]
        present = set().union(*(nodes[k] for k in live))
        reserved = len(present) + sum(private[k] for k in live)
        full = [reserved + private[k] + len(nodes[k] - present) for k in ready]
        for k, price in zip(ready, full, strict=True):
            first_ready.setdefault(k, number)
            if price <= pool:
                fits[k].append(number)
            if price <= pool and k not in first_fit:
                dispatched = bisect_right(step_stamps, (origin+e["at"])*1e9)
                first_fit[k] = number, 1000*e["at"], dispatched
        ix = e["index"]
        if ix is None:
            deferred.update(ready)
            continue
        skipped.update(ready[:ix])
        k = ready[ix]
        require(k not in selected, "repeated dispatch")
        at, when, step = first_fit.get(k, (None, None, None))
        visible = e["sample"] or {}
        selected[k] = dict(decision=number, decision_ms=1000*e["at"],
                           decision_end_ms=(e["ns"]-origin*1e9)/1e6,
                           first_ready_decision=first_ready[k], first_hard_decision=at,
                           first_hard_ms=when, first_hard_step=step, full_blocks=full[ix],
                           hard_fit_decisions=fits[k],
                           snapshot_step=visible.get("step"), snapshot_used=visible.get("used"),
                           snapshot_ns=visible.get("ns"), bypassed=skipped[k],
                           deferrals=deferred[k], client_active=len(live),
                           observed_reason=e["detail"].get("reason"))
    require(selected.keys() == calls.keys(), "missing submission")
    return selected


class _Copies:
    """Replay the order of touches, allocations, preemptions and releases.

    Path equality is evaluated when the last position of a block is actually
    scheduled. Only slot versions known to this cache salt participate.
    """
    def __init__(self, calls, paths):
        self.eligible = {k: (c["input_tokens"]-1)//16 for k, c in calls.items()}
        self.paths = paths
        self.held = defaultdict(list)
        self.refs = Counter()
        self.version = {}
        self.node = {}
        self.serial = 0
        self.full = Counter()
        self.peak_ref = 0
        self.resident = Counter()
        self.live = Counter()
        self.shared = Counter()
        self.eligible_refs = Counter()
        self.dups = Counter()

    def _change(self, which, node, diff):
        copies = getattr(self, which)
        if diff == 1:
            self.dups[which] += int(copies[node] > 0)
        else:
            require(copies[node] > 0, "missing physical copy")
            self.dups[which] -= int(copies[node] > 1)
        copies[node] += diff

    def _mark(self, seed, i):
        slot = self.held[seed][i]
        node = self.paths[seed][i]
        if slot in self.node:
            require(self.node[slot] == node, "shared slot has different input tokens")
        else:
            self.node[slot] = node
            self._change("resident", node, 1)
        if self.refs[slot] == 1:
            self._change("live", node, 1)
        if i < self.eligible[seed]:
            if not self.eligible_refs[slot]:
                self._change("shared", node, 1)
            self.eligible_refs[slot] += 1

    def release(self, seed):
        full = self.full.pop(seed, 0)
        for i, slot in enumerate(self.held.pop(seed)):
            self.refs[slot] -= 1
            if i < full and i < self.eligible[seed]:
                self.eligible_refs[slot] -= 1
                if not self.eligible_refs[slot]:
                    self._change("shared", self.node[slot], -1)
            if not self.refs[slot]:
                del self.refs[slot]
                if slot in self.node:
                    self._change("live", self.node[slot], -1)

    def run(self, row):
        peak = len(self.refs)
        # Every update is (seed, referenced slot/version pairs, first serial
        # for fresh slots, fresh slot IDs). A singleton releases a victim.
        changes = []
        stops = {k: start+n for k, start, n in row["tasks"]}
        for event in row["blocks"]:
            k = event[0]
            if len(event) == 1:
                self.release(k)
                changes.append([k])
                continue
            _, hits, fresh, _ = event
            items = self.held[k]
            changes.append([k, [[s, self.version[s]] for s in hits],
                            self.serial+1 if fresh else None, fresh])
            for slot in hits:
                require(slot in self.node, "hit before same-window prefix completion")
                items.append(slot)
                self.refs[slot] += 1
                self.peak_ref = max(self.peak_ref, self.refs[slot])
                self._mark(k, len(items)-1)
                self.full[k] += 1
            for slot in fresh:
                if slot in self.node:
                    self._change("resident", self.node.pop(slot), -1)
                self.serial += 1
                self.version[slot] = self.serial
                self.refs[slot] = 1
                self.peak_ref = max(self.peak_ref, 1)
                items.append(slot)
            # A later scheduled request can hit a full path allocated earlier
            # within this same scheduler pass.
            if k in stops:
                self._complete(k, stops[k])
            peak = max(peak, len(self.refs))
        for k, stop in stops.items():
            self._complete(k, stop)
        require(len(self.refs) == row["active"] and peak <= row["usable"],
                "physical occupancy mismatch")
        return dict(peak=peak, duplicates=self.dups["live"], shared_duplicates=self.dups["shared"],
                    resident_duplicates=self.dups["resident"], slot_changes=changes,
                    version_count=self.serial, refs=sum(self.refs.values()),
                    max_refs=max(self.refs.values(), default=0))

    def _complete(self, k, stop):
        count = stop // 16
        for i in range(self.full[k], count):
            self._mark(k, i)
        self.full[k] = count


def _steps(rows, done, calls, paths, origin):
    releases = defaultdict(list)
    released = Counter()
    for d in done:
        releases[d["step"]].append(d["seed"])
        released[d["step"]] += d["released"]
    # HTTP workers that actually started their requests, not a prediction
    # based on the number of outstanding scheduler decisions.
    starts = sorted((v["start_s"], k) for k, v in calls.items())
    ends = sorted((v["end_s"], k) for k, v in calls.items())
    opened, closed = 0, 0
    outstanding = set()
    blocks = _Copies(calls, paths)
    high, emitted = Counter(), Counter()
    data, first, first_output = [], {}, {}
    for j, row in enumerate(rows):
        physical = blocks.run(row)
        outputs, decodes = [], []
        for k, start, n in row["tasks"]:
            first.setdefault(k, j)
            stop = start+n
            prompt = calls[k]["input_tokens"]
            new = max(0, stop-max(prompt-1, start, high[k]))
            require(new <= 1, "unexpected speculative output")
            if new:
                first_output.setdefault(k, j)
                outputs.append(k)
                if start >= prompt and n == 1:
                    decodes.append(k)
                emitted[k] += 1
            high[k] = max(high[k], stop)
        pure = bool(outputs and not (row["replay"] or row["preemptions"] or row["prefill"])
                    and len(decodes) == len(row["tasks"]))
        returns = [k for k in outputs if calls[k]["turn"] > 1]
        back = [k for k in decodes if calls[k]["turn"] > 1]
        elapsed = (rows[j+1]["ns"]-row["ns"])/1e6 if j+1 < len(rows) else None
        end = releases[row["step"]]
        at_ms = (row["ns"]-origin*1e9)/1e6
        while opened < len(starts) and starts[opened][0] <= at_ms/1000:
            outstanding.add(starts[opened][1])
            opened += 1
        while closed < len(ends) and ends[closed][0] <= at_ms/1000:
            outstanding.remove(ends[closed][1])
            closed += 1
        inflight = sum(calls[k]["turn"] > 1 for k in outstanding)
        data.append(dict(step=j, engine_step=row["step"], at_ms=at_ms,
                         adjacent_ms=elapsed, active=row["active"], free=row["free"],
                         client_inflight=len(outstanding), client_return_inflight=inflight,
                         return_width_gap=inflight-len(returns), allocated=row["allocated"],
                         preempted_blocks=sum(x[2] for x in row["preempted"]),
                         released_blocks=released[row["step"]], hits_idle=row["hits_idle"],
                         hits_live=row["hits_live"], evicted_same=row["evicted_same"],
                         running=row["running"], prefill=row["prefill"], replay=row["replay"],
                         preemptions=row["preemptions"], output_width=len(outputs),
                         return_output_width=len(returns), return_decode_width=len(back),
                         pure=int(pure), pure_return_width=len(back) if pure else 0,
                         output_seeds=outputs, releases=end, **physical))
        for k in end:
            blocks.release(k)
    require(not blocks.held and not blocks.refs and not any(blocks.live.values())
            and not any(blocks.shared.values()), "undrained copies")
    require(all(emitted[k] == c["output_tokens"] for k, c in calls.items()),
            "actual outputs disagree with execution")
    return data, first, first_output, blocks.peak_ref


def _width(data):
    out = {}
    all_return = sum(s["return_output_width"] > 0 for s in data)
    out["client_four_steps"] = sum(s["client_return_inflight"] >= 4 for s in data)
    out["client_four_gap_steps"] = sum(s["client_return_inflight"] >= 4
                                      and s["return_output_width"] < 4 for s in data)
    for label, field in (("output", "return_output_width"), ("decode", "pure_return_width")):
        widths = [s[field] for s in data]
        starts = sum(n > 0 for n in widths)
        runs = [len(list(rows)) for ok, rows in groupby(n >= 4 for n in widths) if ok]
        gaps = [s["adjacent_ms"] for s in data if s[field] >= 4 and s["adjacent_ms"] is not None]
        out.update({
            f"return_{label}_steps": starts, f"return_{label}_peak": max(widths),
            f"return_{label}_mean": sum(widths)/starts if starts else None,
            f"four_{label}_steps": sum(runs), f"four_{label}_longest": max(runs, default=0),
            f"four_{label}_runs": len(runs),
            f"four_{label}_share": sum(runs)/all_return if all_return else None,
            f"four_{label}_within": sum(runs)/starts if starts else None,
            f"four_{label}_gaps": len(gaps),
            f"four_{label}_mean_ms": fmean(gaps) if gaps else None,
            f"four_{label}_p95_ms": _p95(gaps),
        })
    return out


def _completion(calls, data):
    groups, turns = defaultdict(list), defaultdict(list)
    for c in calls:
        groups[c["group"]].append(c)
        turns[c["turn"]].append(c)
    for items in turns.values():
        for rank, c in enumerate(sorted(items, key=lambda x: (x["end_s"], x["seed"])), 1):
            c["finish_rank"] = rank
    topic_ends = sorted(max(c["end_ms"] for c in members) for members in groups.values())
    topic_steps = sorted(max(c["release_step"] for c in members) for members in groups.values())
    half = (len(groups)-1)//2
    last = max(groups)
    for c in calls:
        c["last_topic"] = int(c["group"] == last)
    ids = sorted(turns[1], key=lambda c: c["finish_rank"])
    end = [c for c in ids if c["last_topic"]]
    other = [c for c in calls if c["turn"] > 1]
    out = dict(first_group_ms=topic_ends[0], half_group_ms=topic_ends[half],
               all_group_ms=topic_ends[-1], last_topic_issue_ms=max(c["issue_ms"] for c in end),
               last_topic_end_ms=max(c["end_ms"] for c in end),
               last_topic_first_issue_ms=min(c["issue_ms"] for c in end),
               last_topic_first_end_ms=min(c["end_ms"] for c in end),
               return_queue_p95=_p95(c["client_queue_ms"] for c in other),
               return_issue_p95=_p95(c["issue_ms"] for c in other),
               tail_low_steps=sum(s["output_width"] <= 2 for s in data[topic_steps[half]+1:]),
               tail_steps=len(data)-topic_steps[half]-1,
               tail_suffix_steps=len(data)-1-max((s["step"] for s in data
                                                 if s["output_width"] > 2), default=-1))
    for rank in (7, 8):
        item = ids[rank-1] if rank <= len(ids) else {}
        for field in ("trajectory", "issue_ms", "first_token_ms", "end_ms", "bypassed"):
            out[f"rank{rank}_{field}"] = item.get(field)
    return out


def extract(raw, plan, meta):
    """Return extra aggregate metrics, request rows and ordered engine rows.

    Existing analysis independently checks plan equality, seeds, release events,
    latency counters, replay and the policy. This pass adds attribution.
    """
    rows, done = read_records(raw["steps"].encode())
    require(meta["pool"] == rows[0]["usable"], "KV pool drift")
    _, history = analyze_blocks(raw, rows, done)
    origin = raw["trace"]["zero"]
    calls = {c["seed"]: c for c in raw["requests"]}
    require(len(calls) == len(done) == len(raw["requests"]), "call identity mismatch")
    actual, paths, replies = _tokens(raw, plan, calls)
    topics = defaultdict(list)
    for k, c in calls.items():
        topics[c["turn"], c["group"]].append(set(paths[k][:(c["input_tokens"]-1)//16]))
    common = {topic: len(set.intersection(*members)) if len(members) > 1 else 0
              for topic, members in topics.items()}
    admissions = _admissions(raw["trace"]["decisions"], calls, paths, meta["pool"],
                             meta["apc"] == "on", origin, [s["ns"] for s in rows])
    data, first, first_output, ref_peak = _steps(rows, done, calls, paths, origin)
    label = {k: raw[k] for k in ("job", "window", "case", "strategy", "repeat")}
    for s in data:
        s.update(label)
    losses = defaultdict(Counter)
    replaced_by = defaultdict(Counter)
    for h in history:
        losses[h["seed"]][h["outcome"]] += h["tokens"]
        if h["outcome"] == "replaced_miss":
            replaced_by[h["seed"]][h["overwrite_turn"]] += h["tokens"]
    result = []
    for d in done:
        k = d["seed"]
        c = calls[k]
        item = dict(c, **label, **admissions[k])
        tag = c["trajectory"], c["turn"]
        for field in ("hit_same", "hit_other", "resident_miss", "replaced_miss", "tail_miss",
                      "apc_off_miss"):
            item[field] = losses[k][field]
        require(sum(losses[k].values()) == c["history_tokens"], "history attribution mismatch")
        g = d.get("guard6", {})
        item.update(ready_ms=1000*c["ready_s"], issue_ms=1000*c["start_s"],
                    first_token_ms=1000*c["start_s"]+c["ttft_ms"], end_ms=1000*c["end_s"],
                    first_step=first[k], first_step_ms=data[first[k]]["at_ms"],
                    first_output_step=first_output[k], first_output_ms=data[first_output[k]]["at_ms"],
                    release_step=d["step"]-rows[0]["step"], release_ms=(d["ns"]-origin*1e9)/1e6,
                    preemptions=d["preemptions"], replay=d["replay"], prefill=d["prefill"],
                    overwritten_first=replaced_by[k][1],
                    overwritten_return=sum(replaced_by[k].values())-replaced_by[k][1],
                    input_hash=digest(actual[k]), output_hash=digest(replies[tag]["output_ids"]),
                    topic_common_blocks=common[c["turn"], c["group"]],
                    head_changed=g.get("head_changed", 0), moved=g.get("moved", 0))
        result.append(item)
    gaps = [s["adjacent_ms"] for s in data[:-1]]
    extra = dict(mean_step_ms=fmean(gaps) if gaps else None, p95_step_ms=_p95(gaps),
                 elapsed_per_step_ms=1000*raw["duration"]/len(data),
                 physical_peak=max(s["peak"] for s in data),
                 duplicate_peak=max(s["duplicates"] for s in data),
                 shared_duplicate_peak=max(s["shared_duplicates"] for s in data),
                 resident_duplicate_peak=max(s["resident_duplicates"] for s in data),
                 version_count=data[-1]["version_count"], ref_peak=ref_peak,
                 **_width(data), **_completion(result, data))
    return extra, result, data
