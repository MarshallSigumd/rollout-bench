"""Construct single-group token paths and a verified, immutable order of operations.

Only the origin of a position and its scheduled logical end are reused by a
shadow. A prefix hit, a victim, an idle touch and a prefill width are outcomes.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
from hashlib import sha256
import json

from .round3_stats import _audit


class ReplayError(ValueError):
    """An observed window or a proposed counterfactual is not reproducible."""


def check(ok, message):
    if not ok:
        raise ReplayError(message)


def digest(obj):
    buf = json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False,
                     allow_nan=False).encode("utf-8")
    return sha256(buf).hexdigest()


@dataclass(frozen=True, slots=True)
class Call:
    seed: int
    identity: str
    turn: int
    history: int
    prompt: int
    ids: tuple
    path: tuple
    row: dict

    @property
    def query(self):
        # Keep one input position for logits, even for a repeated aligned prompt.
        return self.path[:(self.prompt-1)//16]


def _calls(raw, plan):
    check(raw["plan_hash"] == digest(plan), "plan fingerprint")
    req = {(r["trajectory"], r["turn"]): r for r in raw["requests"]}
    text = {(t["trajectory"], t["turn"]): t for t in raw["tokens"]}
    check(len(req) == len(raw["requests"]) == len(raw["tokens"]) and
          set(req) == set(text) and len(plan) == len({x["id"] for x in plan}), "call roster")
    calls, edges = {}, {}
    for q in plan:
        name, prompt, history = q["id"], tuple(q["prompt_ids"]), 0
        check(1 <= len(q["budgets"]) <= 2, "unsupported number of turns")
        for turn, budget in enumerate(q["budgets"], 1):
            r, t = req[name, turn], text[name, turn]
            seed = r["seed"]
            out = t["output_ids"]
            check(type(seed) is int and seed not in calls and
                  seed == (q["seed"] + 10007*(raw["repeat"]-1) + 1000003*(turn-1)) % 2**31,
                  "sampling identity")
            check(len(prompt) == r["input_tokens"] and history == r["history_tokens"] and
                  r["group"] == q["group_id"] and r["sample"] == q["sample_id"] and
                  budget == r["budget"] == r["issued_budget"] and 0 < len(out) ==
                  r["output_tokens"] <= budget and len(prompt)+budget <= 2048 and
                  not (r["error"] or r["rejected"] or r["retries"]), f"call contract {seed}")
            ids = prompt + tuple(out)
            # One salt, one full attention group. A trie edge includes its parent.
            # The last sample cannot publish KV in this turn.
            path, parent = [], 0
            for i in range(16, len(ids), 16):
                parent = edges.setdefault((parent, ids[i-16:i]), len(edges)+1)
                path.append(parent)
            calls[seed] = Call(seed, name, turn, history, len(prompt), ids, tuple(path), r)
            if turn < len(q["budgets"]):
                obs = t["observation"]
                if "feedback_options" in q:
                    check(obs in q["feedback_options"].values(), "unregistered feedback")
                else:
                    check(obs == q["observations"][turn-1], "tool reply changed")
                history = len(ids)
                prompt = ids + tuple(obs[int(bool(obs) and out[-1] == obs[0]):])
    check(len(calls) == len(req), "extra calls")
    return calls


@dataclass(frozen=True, slots=True)
class Action:
    seed: int
    begin: int
    end: int
    first: bool
    hits: tuple
    fresh: tuple
    evicted: tuple
    pos: int
    hooks: dict


@dataclass(frozen=True, slots=True)
class Frame:
    index: int
    row: dict
    arrivals: tuple
    actions: tuple
    releases: list


class Trace:
    """Number legacy slots on first *allocation*, never on eviction callbacks.

    At reset, slots of a previous salt cannot hit or be protected. Any untouched
    such slot precedes every returned slot, so the first fresh use exposes its
    relative place. Unused names remain anonymous. R9 also supplies the initial
    physical order, making this normalization independently checkable.
    """

    def __init__(self, raw, plan, mode, *, legacy=False):
        self.calls = _calls(raw, plan)
        self.legacy = legacy
        self.mode = mode
        self.salt = raw["cache_salt"]
        check(self.salt and mode in ("original", "off", "depth", "stable"), "mode or salt")
        rows = [json.loads(x) for x in raw["steps"].splitlines()]
        steps, done = _audit(rows)
        self.size = steps[0]["usable"]
        check(self.size == 148 and len(done) == len(self.calls) and
              len(rows) == len(steps)+len(done) and rows[0]["event"] == "step", "pool or reset")
        self.initial = tuple(range(self.size))
        self.cold_keys = None
        self.config = None
        self.frames = []
        self.log_keys, self.token_keys = {}, {}
        self.seq, self.last_ns = 0, 0
        self.receipt = {}
        self.enqueued = {}
        self.first = {}
        self.received = {}
        self.arrival_known = not legacy
        self.alias = {}
        self.callback_counts = Counter()
        self.base_step = steps[0]["step"]
        self._read(rows)
        if not legacy:
            check(self.received.keys() == self.enqueued.keys() == self.first.keys() ==
                  self.calls.keys() and self.config, "incomplete receive/enqueue/execute roster")
        self.partial = (len(self.calls) == 16 and
                        len({c.ids[:c.prompt] for c in self.calls.values() if c.turn == 1}) == 8
                        and sum(c.turn == 1 for c in self.calls.values()) == 8 and
                        all((c.prompt == 512 and len(c.ids) == 576) if c.turn == 1
                            else c.history == 576 for c in self.calls.values()))

    def _bind(self, keys, path):
        check(len(keys) == len(path), "path length at probe")
        for obs, node in zip(keys, path):
            check(type(obs) is int and obs > 0 and
                  self.log_keys.setdefault(obs, node) == node and
                  self.token_keys.setdefault(node, obs) == obs, "prefix key mismatch")

    def _signals(self, row):
        if self.legacy:
            check("probe9" not in row, "legacy replay cannot bypass R9 event checks")
            return []
        body = row["probe9"]
        cfg = body["config"]
        if not self.config:
            self.config = cfg
            treatment = dict(A0="off", H0="off", A1="original", H1="original",
                             AS="stable", AD="depth")
            check(type(cfg["version"]) is int and cfg["version"] == 1 and
                  cfg["measurement"] == "probe9-v1" and cfg["salt"] == self.salt and
                  cfg["mode"] == self.mode == treatment.get(cfg["arm"]) and
                  cfg["client"] == cfg["arm"][0], "configuration")
        check(self.config == cfg, "configuration changed within salt")
        for x in body["events"]:
            tag = x["event"]
            check(x["seq"] == self.seq and self.last_ns <= x["ns"] <= row["ns"],
                  f"clock or sequence at {tag}")
            self.seq += 1
            self.last_ns = x["ns"]
            self.callback_counts[tag] += 1
            if tag == "config":
                self.initial = tuple(x["queue"])
                self.cold_keys = set(x["hashed"])
                check(self.seq == 1 and x["group"] == 0 and not x["active"] and
                      x["previous_step"] == self.base_step-1 and len(self.initial) == self.size and
                      set(self.initial) == set(range(1, 1+self.size)) and
                      self.cold_keys <= set(self.initial), "initial physical queue")
                continue
            check(self.seq > 1 and self.cold_keys is not None, "missing initial queue")
            if tag in ("receive", "enqueue", "lookup", "complete"):
                seed = x["seed"]
                c = self.calls[seed]
                if tag == "receive":
                    check(seed not in self.received and x["prompt"] == c.prompt and
                          x["budget"] == c.row["budget"], "receive identity")
                    self.received[seed] = x["ns"]
                    self.receipt[seed] = x
                    self._bind(x["keys"], c.path[:c.prompt//16])
                elif tag == "enqueue":
                    check(seed in self.received and seed not in self.enqueued, "enqueue order")
                    self.enqueued[seed] = x["ns"]
                elif tag == "lookup":
                    self._bind(x["keys"], c.query)
                else:
                    start = x["start"]
                    self._bind(x["keys"], c.path[start:start+len(x["slots"])])
        return body["events"]

    def _read(self, rows):
        seen = set()
        for row in rows:
            events = self._signals(row)
            if row["event"] == "done":
                seed = row["seed"]
                c = self.calls[seed]
                check(c.prompt == row["prompt"] and c.row["budget"] == row["budget"] and
                      c.row["output_tokens"] == row["output"] and
                      c.row["cached_tokens"] == row["cached"] and not row["preemptions"],
                      f"engine completion {seed}")
                rel = [x for x in events if x["event"] == "release"]
                if not self.legacy:
                    check(len(rel) == 1 and rel[0]["seed"] == seed and
                          rel[0]["mode"] == self.mode, "physical release")
                self.frames[-1].releases.append((row, rel[0] if rel else None))
                continue
            i = len(self.frames)
            check(not row["replay"] and not row["preemptions"] and
                  row["scheduled"] <= 2048 and row["running"] == len(row["tasks"]) <= 16,
                  f"shape or preemption at {i}")
            hooks = defaultdict(lambda: defaultdict(list))
            for x in events:
                if "seed" in x:
                    hooks[x["seed"]][x["event"]].append(x)
            blocks = {}
            for j, (seed, hits, fresh, evicted) in enumerate(row["blocks"]):
                check(seed not in blocks and 0 < len(hits+fresh) == len(set(hits+fresh)) and
                      all(type(k) is int and 0 <= k < self.size for k in hits+fresh) and
                      [k for k in fresh if k in evicted] == evicted and
                      all(k in self.alias for k in hits), f"slot shape at {i}/{j}")
                for k in fresh:
                    if k not in self.alias:
                        self.alias[k] = self.initial[len(self.alias)]
                blocks[seed] = (tuple(map(self.alias.get, hits)), tuple(map(self.alias.get, fresh)),
                                tuple(map(self.alias.get, evicted)), j)
            actions, arrivals = [], []
            for seed, begin, count in row["tasks"]:
                c = self.calls[seed]
                first = seed not in seen
                hits, fresh, evicted, pos = blocks.get(seed, ((), (), (), -1))
                end = begin + count
                if first:
                    seen.add(seed)
                    self.first[seed] = (i, pos, row["ns"])
                    arrivals.append(seed)
                    check(16*len(hits) == begin == c.row["cached_tokens"] < c.prompt,
                          f"first lookup {seed}")
                    start_slots = 0
                else:
                    check(not hits, f"repeated lookup {seed}")
                    start_slots = (begin+15)//16
                check(len(hits)+len(fresh) == (end+15)//16-start_slots,
                      f"allocation width at {i}/{pos}")
                actions.append(Action(seed, begin, end, first, hits, fresh, evicted, pos,
                                      dict(hooks.get(seed, {}))))
            check(list(blocks) == [a.seed for a in actions if a.pos >= 0],
                  f"allocation order at {i}")
            if not self.legacy:
                arrivals = [x["seed"] for x in events if x["event"] == "receive"]
                check([x["seed"] for x in events if x["event"] == "take"] ==
                      [a.seed for a in actions if a.fresh], f"take order at {i}")
                allocations = [x for x in events if x["event"] == "allocate"]
                check([x["seed"] for x in allocations] == [a.seed for a in actions] and
                      all(x["success"] is True and x["tokens"] == a.end-a.begin
                          for x,a in zip(allocations, actions)), "capacity failure or retry")
            else:
                # A post-step count cannot identify the list before scheduling.
                # A nonempty post-step queue also rules out this proxy for start().
                check(row["waiting"] == 0, "old log has unidentifiable cross-step waiters")
            self.frames.append(Frame(i, row, tuple(arrivals), tuple(actions), []))

