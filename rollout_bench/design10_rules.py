"""R10 conditional analysis rules. Inputs are post-audit summaries, never launch commands."""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from fractions import Fraction as F
from itertools import product
from math import comb
from statistics import median

from .design10_matrix import CONDITIONS, PHASES, require


BOOTSTRAP_SEED = 903019
STATUSES = ("success", "failure", "missing", "not_run")


def ratio(a, b):
    return F(a) / F(b) if a is not None and b is not None and b > 0 else None


def center(values):
    x = list(values)
    return median([F(i) for i in x]) if x and None not in x else None


def p95(ns):
    require(len(ns) == 8 and all(type(t) is int and t >= 0 for t in ns), "latency denominator")
    a, b = sorted(ns)[-2:]
    return F(7 * a + 13 * b, 20)


def refill(hits):
    """Counts refer to the history part of a continuous hit, clipped to 576 beforehand."""
    require(len(hits) == 8 and all(type(n) is int and 0 <= n <= 576 for n in hits), "history")
    return tuple(576 - n for n in hits)


def transfer(before, after):
    require(len(before) == len(after) == 8, "same service, condition and identities required")
    d = [b - a for b, a in zip(before, after)]
    g, c = sum(max(0, i) for i in d), sum(max(0, -i) for i in d)
    return dict(d=d, G=g, C=c, net=g - c, C_over_G=ratio(c, g), max_extra=max(0, -min(d)),
                harmed=[i for i, x in enumerate(d) if x < 0])


def drift(references):
    """(midpoint, throughput) from the same service, using common units and clock."""
    require(len(references) == 3 and all(x > 0 for _, x in references), "reference count/rate")
    (t0, a), (t1, b), (t2, c) = references
    require(t0 < t1 < t2, "reference time order")
    line = F(a) + (F(c) - F(a)) * ratio(t1 - t0, t2 - t0)
    tail, middle = ratio(c, a) - 1, ratio(b, line) - 1
    return dict(tail=tail, middle=middle, stable=abs(tail) <= F(1, 10),
                flagged=max(abs(tail), abs(middle)) > F(1, 10))


def adjusted(t, value, refs):
    drift(refs)
    require(refs[0][0] <= t <= refs[-1][0] and value > 0, "outside reference anchors")
    (x, a), (y, b) = refs[:2] if t < refs[1][0] else refs[1:]
    interpolated = F(a) + (F(b) - F(a)) * ratio(t - x, y - x)
    return F(value) * ratio(refs[0][1], interpolated)


def calibration(services):
    """Each entry is an audited (complete_and_safe, three_reference_points)."""
    if len(services) != 3 or any(s[0] is not True for s in services):
        return False
    return sum(drift(refs)["stable"] for _, refs in services) >= 2


def placebo(services):
    """Supplied in launch order. Each pair is labeled A, B regardless of run order."""
    if len(services) != 4 or any(s["safe_complete"] is not True for s in services):
        return dict(development=False, confirmation=False, noise=None)
    require(all(s["off_off_zero"] is True for s in services), "failed negative control")
    med = {}
    for load in ("partial7", "long_tool"):
        require(all(len(s[load]) == 2 and min(s[load]) > 0 for s in services), "blind pair")
        med[load] = center(ratio(*s[load]) for s in services)
    clean = sum(s["clean"] is True for s in services)
    return dict(development=True, confirmation=clean >= 3 and
                all(F(98, 100) <= u <= F(102, 100) for u in med.values()),
                ratios=med, clean=clean, noise=center(abs(s["partial_delta"]) for s in services))


def eligibility(*, approved=False, capability=False, shared_failure=False, mechanism=False,
                cal=False, aa_complete=False, aa_confirm=False, dev_pass=False,
                p4_ready=False, questions_frozen=False, process_mib=False):
    """A shared failure is a permanent latch. This function cannot run any service."""
    common = approved is True and capability is True and shared_failure is False
    calibrated = common and cal is True
    aa = calibrated and mechanism is True
    development = aa and aa_complete is True
    return dict(cal=common, aa=aa, dev=development, p4=calibrated and p4_ready is True,
                confirm=development and aa_confirm is True and dev_pass is True and
                questions_frozen is True and process_mib is True)


@dataclass(frozen=True)
class Evidence:
    """Facts checked on the A1 trajectory, never cross-window physical matches."""
    feasible: bool
    common_before_split: bool
    off_taken: bool
    off_first_gap: bool
    no_other_copy: bool
    on_same_generation_contiguous: bool
    off_refill: tuple | None

    def supports(self, on_refill):
        if self.feasible is not True:
            return False
        require(self.off_refill is not None and len(self.off_refill) == 8 and
                all(type(x) is int and 0 <= x <= 576 for x in self.off_refill), "shadow total")
        facts = (self.common_before_split, self.off_taken, self.off_first_gap,
                 self.no_other_copy, self.on_same_generation_contiguous)
        return all(f is True for f in facts) and sum(self.off_refill) > sum(on_refill)


@dataclass(frozen=True)
class Window:
    job: int
    condition: str
    arm: str
    position: int
    identities: tuple
    hits: tuple
    steps: int
    first_seen: tuple
    first_ns: tuple
    second_ns: tuple
    audited: bool

    def latest(self):
        require(len(self.first_seen) == 8 and all(type(i) is int and 0 <= i < self.steps
                                                for i in self.first_seen), "return schedule")
        last = max(self.first_seen)
        return last, [k for k, step in zip(self.identities, self.first_seen) if step == last]


def pair(base, treated, evidence):
    """Inputs are in canonical identity order. Submit/receive orders may differ."""
    require(base.arm == "A0" and treated.arm == "A1" and base.job == treated.job and
            base.condition == treated.condition and base.condition in CONDITIONS and
            len(set(base.identities)) == len(base.identities) == 8 and
            base.identities == treated.identities and abs(base.position - treated.position) == 1,
            "mismatched A comparison")
    require(base.audited is True and treated.audited is True, "unverified measured path")
    u, v = refill(base.hits), refill(treated.hits)
    extra = treated.steps - base.steps
    first, last = base.latest(), treated.latest()
    result = dict(job=base.job, condition=base.condition, measured=transfer(u, v),
                  saved=sum(u) - sum(v), reduction=ratio(sum(v), sum(u)),
                  first_ratio=ratio(p95(treated.first_ns), p95(base.first_ns)),
                  second_ratio=ratio(p95(treated.second_ns), p95(base.second_ns)),
                  extra=extra, extra_last=last[0] - first[0], last_ids=[first[1], last[1]],
                  earlier="A0" if base.position < treated.position else "A1",
                  direct_and_positive=evidence.supports(v),
                  shadow=transfer(evidence.off_refill, v) if evidence.feasible is True else None)
    result["success"] = (base.condition == "fixed" and sum(u) > 0 and 5 * sum(v) <= 4 * sum(u)
                         and extra <= 8 and result["direct_and_positive"])
    return result


def guards(rows, condition):
    require(rows and all(r["condition"] == condition for r in rows), "condition mismatch")
    keys = ("extra", "extra_last", "first_ratio", "second_ratio", "reduction")
    middle = {k: center(r[k] for r in rows) for k in keys}
    maximum = {k: max(r[k] for r in rows) for k in keys[:2]}
    passed = (None not in middle.values() and all(middle[k] <= 2 and maximum[k] <= 8 for k in keys[:2])
              and all(middle[k] <= F(105, 100) for k in keys[2:4])
              and (condition == "fixed" or middle["reduction"] <= 1))
    return dict(passed=passed, median=middle, maximum=maximum)


def denominator(stage, statuses):
    n = PHASES[stage][0]
    require(len(statuses) == n and all(s in STATUSES for s in statuses), "service denominator")
    counts = Counter(statuses)
    started = n - counts["not_run"]
    return dict(total=n, started=started, counts={s: counts[s] for s in STATUSES},
                rate=ratio(counts["success"], n) if started else None)


def phase(stage, launches, noise=None):
    """Each slot has a pair of paired summaries or an explicit incomplete status."""
    require(stage in ("dev", "confirm") and len(launches) == PHASES[stage][0], "fixed slots")
    statuses = []
    for k, entry in enumerate(launches):
        if isinstance(entry, str):
            require(entry in ("not_run", "missing", "failure"), "no unverified success")
            statuses.append(entry)
            continue
        f, r = entry
        require(f["job"] == r["job"] == k and (f["condition"], r["condition"]) == CONDITIONS,
                "launch pairing")
        statuses.append("success" if f["success"] else "failure")
    out = denominator(stage, statuses)
    if any(isinstance(x, str) for x in launches):
        return dict(out, passed=False, protections=None, median_saved=None)
    fixed, rotated = zip(*launches)
    protection = [guards(rows, c) for rows, c in zip((fixed, rotated), CONDITIONS)]
    direction = {a: center(x["saved"] for x in fixed if x["earlier"] == a) for a in ("A0", "A1")}
    gain = center(r["saved"] for r in fixed)
    if stage == "dev":
        gate = noise is not None and 0 <= noise < gain
        target = 3
    else:
        gate = all(d is not None and d > 0 for d in direction.values())
        target = 12
    return dict(out, passed=gate and out["counts"]["success"] >= target and
                all(p["passed"] for p in protection), median_saved=gain, directions=direction,
                protections=protection)


def quantile(ordered, q):
    require(ordered and 0 <= q <= 1, "percentile input")
    i = (len(ordered) - 1) * q
    a = int(i)
    b = min(a + 1, len(ordered) - 1)
    return ordered[a] + (i - a) * (ordered[b] - ordered[a])


def service_indices(n):
    """Analysis only. This seeded stream has no role in arm or question assignment."""
    if n == 4:
        yield from product(range(n), repeat=n)
        return
    require(n == 16, "independent launch units")
    from random import Random
    rng = Random(BOOTSTRAP_SEED)
    for _ in range(20_000):
        yield rng.choices(range(n), k=n)


def sensitivity(values, clean, first, larger_is_better=True):
    n = len(values)
    require(n == len(clean) == len(first) and n in (4, 16), "paired observations")
    if None in values:
        return dict(points=values, median=None, interval=None)
    dist = sorted(center(values[i] for i in row) for row in service_indices(n))
    worst = (min if larger_is_better else max)(values)
    return dict(points=values, median=center(values), repetitions=len(dist),
                interval=[quantile(dist, F(q, 40)) for q in (1, 39)],
                leave_one=[center(values[:j] + values[j+1:]) for j in range(n)],
                worst_indices=[j for j, v in enumerate(values) if v == worst],
                clean=center(v for v, use in zip(values, clean) if use),
                direction=[center(v for v, side in zip(values, first) if side == flag)
                           for flag in (False, True)])


def half_tail(n, threshold):
    return F(sum(comb(n, j) for j in range(threshold, n + 1)), 2 ** n)


def fixture(k, condition="fixed", a1_first=False, witness=True):
    """Threshold-equality test, with intentionally different observed and shadow deltas."""
    ids = tuple(range(8))
    signal = (100,) * 8
    latest = (2, 2, 9, 10, 11, 12, 13, 13)
    a0 = Window(k, condition, "A0", int(a1_first), ids, (416,) * 8, 100,
                latest, signal, signal, True)
    a1 = Window(k, condition, "A1", int(not a1_first), ids, (448,) * 8, 102,
                tuple(i + 2 for i in latest), (105,) * 8, (105,) * 8, True)
    event = Evidence(True, True, True, True, witness, True, (144,) + (128,) * 7)
    return a0, a1, event


def synthetic_phase(n, successes, one_direction=False):
    return [tuple(pair(*fixture(k, c, not one_direction and k % 2 == 0, k < successes))
                  for c in CONDITIONS) for k in range(n)]


def export(data):
    if isinstance(data, F):
        return int(data) if data.denominator == 1 else float(data)
    if isinstance(data, dict):
        return {k: export(v) for k, v in data.items()}
    if isinstance(data, (list, tuple)):
        return [export(v) for v in data]
    return data


def audit():
    dev, confirm = synthetic_phase(4, 3), synthetic_phase(16, 12)
    tests = dict(development_threshold=phase("dev", dev, 255),
                 equal_noise=phase("dev", dev, 256),
                 confirmation_threshold=phase("confirm", confirm),
                 one_direction=phase("confirm", synthetic_phase(16, 16, True)),
                 interrupted=phase("dev", [*dev[:2], "missing", "not_run"], 0))
    require([x["passed"] for x in tests.values()] == [True, False, True, False, False], "gate fixtures")
    require((dev[0][0]["measured"]["net"], dev[0][0]["shadow"]["net"]) == (256, 16),
            "measured vs shadow")
    blocked = {s: denominator(s, ["not_run"] * n) for s, (n, _) in PHASES.items()}
    require(not any(eligibility().values()) and all(x["rate"] is None for x in blocked.values()),
            "unlaunched denominator")
    audit_refs = [(0, 100), (1, 89), (4, 110)]
    aa = [dict(safe_complete=True, off_off_zero=True, clean=k != 3, partial7=(98, 100),
               long_tool=(102, 100), partial_delta=16 * k) for k in range(4)]
    accepted = dict(approved=True, capability=True, mechanism=True, cal=True,
                    aa_complete=True, aa_confirm=True, dev_pass=True, p4_ready=True,
                    questions_frozen=True, process_mib=True)
    dependency = {flag: eligibility(**{**accepted, flag: flag == "shared_failure"})
                  for flag in (*accepted, "shared_failure")}
    return export(dict(scope="conditional_design", measured=blocked, entered=eligibility(),
                       synthetic=dict(gates=tests, dependency_failure=dependency,
                                      sensitivity=sensitivity([0, 1, 2, 3], [True] * 4, [0, 1, 0, 1]),
                                      reference=drift(audit_refs), placebo=placebo(aa),
                                      separate_estimands=dev[0][0]),
                       statistics=dict(seed=BOOTSTRAP_SEED, confirmation_replicates=20000,
                                       confirmation_resampling_performed=False,
                                       implementation="CPython random.Random.choices, launch tuples",
                                       half_probability_tails=[half_tail(4, 3), half_tail(16, 12)],
                                       shared_coin_counterexample=F(1, 2))))
