"""Optimistic lower bound for the distinct 512/64 partial-sharing geometry.

A unit of value is one complete 16-position prefix that could survive until
its next use. Permitting an idle descendant to hit after an ancestor is lost
can only improve this optimum. All checks use observed logical positions.
"""
from __future__ import annotations

from bisect import bisect_right
from collections import Counter, defaultdict
from itertools import combinations_with_replacement, product
import heapq

from .replay9_inputs import check


def solve(caps, intervals):
    """Return a feasible retention plan and a matching lower-bound certificate.

    Select some checkpoints. Each interval crossing at least one must either
    be lost or use at least one of those checkpoints' free slots. Maximize
    distinct crossings minus total slots by dynamic programming. When the
    preceding checkpoint is p, new crossings are exactly those starting > p.
    """
    starts = defaultdict(list)
    for j, (s, e) in enumerate(intervals):
        check(0 <= s < e <= len(caps), "invalid retention interval")
        starts[s].append(j)
    due, discard = [], []
    score, prev = {-1: 0}, {}
    for t, cap in enumerate(caps):
        check(cap >= 0, "negative capacity")
        # This heap always removes a candidate with the farthest end. After
        # expired intervals are skipped, every remaining live unit costs one.
        due = [(end, k) for end, k in due if -end > t]
        due.extend((-intervals[j][1], j) for j in starts[t])
        if len(due) > cap:
            heapq.heapify(due)
            while len(due) > cap:
                discard.append(heapq.heappop(due)[1])
        ordered = sorted(s for s, e in intervals if s <= t < e)
        if len(ordered) > cap:
            value, at = max((v+len(ordered)-bisect_right(ordered, p)-cap, p)
                            for p, v in score.items())
            if value > max(score.values()):
                score[t], prev[t] = value, at
    current = max(score, key=score.get)
    points = []
    while current != -1:
        points.append(current)
        current = prev[current]
    charged = {k for p in points for k, (s, e) in enumerate(intervals) if s <= p < e}
    bound = len(charged)-sum(caps[p] for p in points)
    check(bound == len(discard), "retention certificate gap")
    retained = set(range(len(intervals)))-set(discard)
    check(all(sum(intervals[j][0] <= p < intervals[j][1] for j in retained) <= cap
              for p, cap in enumerate(caps)), "invalid retained subset")
    return dict(loss=bound, discarded=sorted(discard), points=points[::-1],
                charged=len(charged), point_capacity=sum(caps[p] for p in points))


def enumerate_small():
    shapes = [(s, e) for e in (1, 2, 3) for s in range(e)]
    total = 0
    for windows in combinations_with_replacement(shapes, 4):
        alternatives = []
        for bits in range(16):
            usage = [sum((bits >> j) & 1 for j, (s, e) in enumerate(windows)
                         if s <= t < e) for t in range(3)]
            alternatives.append((4-bits.bit_count(), usage))
        for caps in product(range(3), repeat=3):
            answer = min(loss for loss, use in alternatives if all(a <= b for a, b in zip(use, caps)))
            check(solve(caps, windows)["loss"] == answer, "enumeration discrepancy")
            total += 1
    return total


def floor_for(trace, actual, ledger=None):
    """Build retention intervals without using which idle slot the policy took."""
    if not trace.partial:
        return None
    caps, spans, events = [], [], []
    held, last_zero, live = {}, {}, Counter()
    active_hits = 0
    for frame in trace.frames:
        for a in frame.actions:
            if a.pos == -1:
                continue
            c = trace.calls[a.seed]
            path = c.path[:35]
            check(len(path) == 35, "full history depth")
            if a.first:
                held[a.seed] = []
                if c.turn == 2:
                    check(a.end >= 560 and len(a.hits) <= 35,
                          "unaligned history or extended hit")
                    for node in path:
                        if live[node]:
                            active_hits += 1
                        else:
                            spans.append((last_zero[node], len(caps), node, a.seed))
            chain = held[a.seed]
            for j in range(len(chain), (a.end+15)//16):
                node = path[j] if j < 35 else (a.seed, j)
                chain.append(node)
                live[node] += 1
            caps.append(trace.size-len(live))
            events.append((frame.index, a.pos, a.seed, "take"))
            check(caps[-1] == actual.events[frame.index, a.pos]["free_after"],
                  "active-set geometry changed at allocation")
        check(len(live) == frame.row["active"], "step active-set divergence")
        for j, (row, _) in enumerate(frame.releases, len(frame.actions)):
            for key in held.pop(row["seed"]):
                live[key] -= 1
                if live[key] == 0:
                    del live[key]
                    last_zero[key] = len(caps)
            caps.append(trace.size-len(live))
            events.append((frame.index, j, row["seed"], "release"))
            check(caps[-1] == row["guard6"]["free"], "release active-set divergence")
    check(not held and not live and active_hits+len(spans) == 280, "interval coverage")
    solution = solve(caps, [(s, e) for s, e, *_ in spans])
    minimum = 8*16 + 16*solution["loss"]
    check(minimum <= actual.refill, "observed refill below relaxed floor")
    if ledger is not None:
        ledger["bound"] = dict(events=events, capacities=caps, intervals=spans, **solution)
    return dict(floor=minimum, active_hits=active_hits, idle_demands=len(spans),
                retainable=len(spans)-solution["loss"], minimum_lost=solution["loss"],
                tail=128, checkpoints=[events[p] for p in solution["points"]])
