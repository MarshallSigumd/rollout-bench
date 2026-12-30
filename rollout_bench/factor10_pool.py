"""R10 release-only treatments on the checked, synchronous R9 replay kernel.

Each policy owns a fresh physical pool. Nothing here reads a future return to
rank a slot. Timestamps on the old path are completion *steps*, not wall time.
"""
from __future__ import annotations

from collections import Counter
from itertools import combinations

from .replay9_inputs import ReplayError, check
from .replay9_pool import Replay, prioritize


# Earlier entries in the sorted protected region are sacrificed first.
MODES = ("off", "stable", "depth", "coverage", "depth_time", "original",
         "time", "early", "late")
R9_MODES = {"off", "stable", "depth", "original", "time"}
TIME_MODES = {"depth_time", "original", "time", "early", "late"}
OFF_SOURCES = {"affinity", "blind_A", "blind_B"}
ON_SOURCES = {"hard", "S16", "D16", "S18", "D18", "V", "V18"}


def deployed(source):
    check(source in OFF_SOURCES | ON_SOURCES, "unregistered R8 client")
    return "off" if source in OFF_SOURCES else "original"


def verify_switch(source, guards):
    """Independent of window labels. R8 records the release bit, not an R9 config."""
    mode = deployed(source)
    check(len(guards) == 16, "incomplete release roster")
    for i, bit in enumerate(guards):
        check(bit is (mode != "off"), f"switch drift at release {i}")
    return mode


def signature(mode, c, d, t):
    if mode in TIME_MODES:
        check(type(t) is int and t >= 0, "unknown completion step")
    if mode in ("off", "stable"):
        return ()
    if mode == "depth":
        return (-d,)
    if mode == "coverage":
        return (c, -d)
    if mode == "depth_time":
        return (-d, -t)
    if mode == "original":
        return (c, -d, -t)
    if mode == "time":
        return (c, -t, -d)
    if mode == "early":
        return (t,)
    if mode == "late":
        return (-t,)
    raise ReplayError("unknown R10 policy")


def classify(free, slots, histories, *, same_generation=False):
    """Return eligible slot -> (coverage, zero-based depth, last scanned step).

    Eligibility tests original slot and prefix key, not diagnostic generation.
    A live ancestor can validate its children but cannot move. A spare copy in
    another slot does not restore a broken eligibility path.
    """
    check(len(free) == len(set(free)) and
          all(s not in slots or (slots[s].refs == 0 and slots[s].slot == s) for s in free),
          "live, foreign or duplicate free slot")
    idle = set(free)
    eligible = {}
    for history in histories:
        for d, old in enumerate(history.blocks):
            here = slots.get(old.slot)
            if (old.key is None or here is None or here.key != old.key or
                    (same_generation and old.generation != here.generation)):
                break
            if old.slot in idle:
                prior = eligible.get(old.slot)
                if prior is not None:
                    check(prior[1] == d, "same full key at two depths")
                eligible[old.slot] = (prior[0] + 1 if prior else 1, d, history.step)
    return eligible


def order(free, eligible, mode):
    check(mode in MODES, "unknown ranking")
    if mode == "off":
        return list(free)
    marked = [s for s in free if s in eligible]
    marked.sort(key=lambda s: signature(mode, *eligible[s]))
    return [s for s in free if s not in eligible] + marked


def check_work(t, plan, raw):
    """Check fixed work, recomputing content-dependent EOS seam and geometry."""
    check(len(plan) == 8 and len(t.calls) == 16, "work roster")
    first = [c for c in t.calls.values() if c.turn == 1]
    returns = [c for c in t.calls.values() if c.turn == 2]
    check(len(first) == len(returns) == 8 and all(
        c.prompt == 512 and c.row["budget"] == c.row["output_tokens"] == 64 for c in first)
        and all(c.history == 576 and c.row["budget"] == c.row["output_tokens"] == 192
                for c in returns), "fixed workload")
    check(t.partial == (raw["case"] != "long_tool"), "wrong geometry")
    groups = Counter(c.row["group"] for c in first)
    check(len(groups) == 4 and set(groups.values()) == {2}, "topic multiplicity")
    within, cross = [], []
    for a, b in combinations(first, 2):
        n = next((i for i, (u, v) in enumerate(zip(a.ids[:512], b.ids[:512])) if u != v), 512)
        (within if a.row["group"] == b.row["group"] else cross).append(n)
    check(within == [480 if t.partial else 512] * 4 and len(cross) == 24,
          "within-topic prompt overlap")
    if t.partial:
        check(min(cross) >= 16 and max(cross) == 26, "cross-topic prompt overlap")
    plans = {p["id"]: p for p in plan}
    authors = {c.identity: c for c in first}
    work = {}
    for c in returns:
        answer, p = authors[c.identity], plans[c.identity]
        obs = tuple(p["observations"][0])
        skip = int(bool(obs) and obs[0] == answer.ids[-1])
        tail = obs[skip:]
        price = (767 + len(tail) + 15) // 16
        check(c.ids[:c.prompt] == answer.ids + tail and price == (c.prompt + 192 + 14) // 16,
              "tool splice or commitment")
        if t.partial:
            check(price in (50, 51), "unexpected partial commitment")
        work[c.identity] = dict(observation=len(obs), eos_dedup=skip, appended=len(tail),
                                full_blocks=price, wait_ms=p["wait_ms"])
    return work


class Treatment(Replay):
    """R9 handles fixed endpoints, prefix touch, allocation, publish and free.

    Override only the release policy. Save the common pre-sort state and both
    ranks and actions. Verify all legacy rules against the frozen implementation
    at every release, including in counterfactual states.
    """

    def __init__(self, trace, mode, *, verify=False):
        check(mode in MODES, "unknown mode")
        check(trace.legacy, "R10 factors require historical R8 records")
        check(not verify or mode == trace.mode, "deployment mismatch")
        super().__init__(trace, "off" if mode == "off" else "original",
                         verify=verify, ledger={})
        self.mode = mode
        self.rankings, self.twins = {}, []

    def _reorder(self, step):
        self.pending = [h for h in self.pending if step - h.step <= 2048]
        before = self.queue
        scores = classify(before, self.slots, self.pending)
        after = order(before, scores, self.mode)
        # Sensitivity only. R6/R9 never used generation to rank. R10 always
        # requires the common pre-fork generation to claim a direct effect.
        strict = classify(before, self.slots, self.pending, same_generation=True)
        self.counters["generation_scores_differ"] += int(scores != strict)
        self.counters["generation_queue_differs"] += int(after != order(before, strict, self.mode))
        if self.mode in R9_MODES:
            legacy, count = prioritize(before, self.slots, self.pending, self.mode)
            check(after == legacy and count == len(scores), f"R9 rank mismatch at {step}")
        self.queue = after
        changed = sum(a != b for a, b in zip(before, after))
        head = int(before[:1] != after[:1])
        self.counters["reorders"] += int(bool(changed))
        self.counters["head_changes"] += head
        self.last_rank = dict(before=before, scores=[[s, *scores[s]] for s in before if s in scores],
                              pending=[h.call.seed for h in self.pending])
        return dict(free=len(after), pending=len(self.pending), eligible=len(scores),
                    enabled=self.mode != "off", moved=0 if self.mode == "off" else len(scores),
                    changed_positions=changed, head_changed=head)

    def _release(self, step, at, row, signal):
        super()._release(step, at, row, signal)
        self.rankings[at] = self.last_rank
        self.ledger["releases"][-1].update(self.last_rank)

    def _publish(self, a, mark, start):
        # Capture concurrent copies at exact publication, before later tasks in
        # the same step can evict either one. No conclusions from final state.
        call = self.t.calls[a.seed]
        for d in range(start // 16, a.end // 16):
            key = call.path[d]
            new = self.active[a.seed][d]
            for existing in self.by_key.get(key, {}).values():
                check(existing.death is None and existing.full is not None and
                      existing.ident != new.ident, "invalid alternative copy")
                self.twins.append((mark, existing, new))
        super()._publish(a, mark, start)

    def run(self):
        super().run()
        check(len(self.versions) == self.counters["allocated"] and
              len(self.lookups) == len(self.t.calls), "generation or lookup count")
        for (slot, g), v in self.versions.items():
            check(v.refs == 0 and v.idle is not None and v.ident == (slot, g) and
                  (v.key is None) == (v.full is None), "incomplete version")
            if g > 1:
                older = self.versions[slot, g-1]
                check(older.death == v.born and older.idle < v.born,
                      "nonconsecutive physical generations")
            if v.key is not None:
                check(v.key == self.t.calls[v.seed].path[v.depth] and
                      v.born[0] <= v.full[0] <= v.idle[0], "publication key or lifetime")
        for q in self.lookups.values():
            check(tuple(v.key for v in q.hits) == q.call.query[:len(q.hits)] and
                  all(copies and copies[0] == v.ident for copies, v in zip(q.copies, q.hits))
                  and (len(q.hits) == len(q.copies) or not q.copies[len(q.hits)]),
                  f"non-contiguous hit at {q.at}")
        return self


def copies(window, run):
    """Record every concurrent same-key pair and both replacement lifetimes."""
    for at, a, b in run.twins:
        x, y = run.t.calls[a.seed], run.t.calls[b.seed]
        n = next((j for j, pair in enumerate(zip(x.ids, y.ids)) if pair[0] != pair[1]),
                 min(len(x.ids), len(y.ids)))
        check(a.key == b.key and a.depth == b.depth and n >= (a.depth + 1) * 16,
              "alternative full prefix")
        yield dict(window=window, step=at[0], task=at[1], key=a.key, depth=a.depth,
                   common_positions=n, first_seed=a.seed, first_slot=a.slot,
                   first_generation=a.generation, first_full=a.full, first_death=a.death,
                   new_seed=b.seed, new_slot=b.slot, new_generation=b.generation,
                   new_full=b.full, new_death=b.death,
                   first_used_by=[q.call.seed for q in run.lookups.values() if a in q.hits],
                   new_used_by=[q.call.seed for q in run.lookups.values() if b in q.hits])
