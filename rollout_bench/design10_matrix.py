"""R10. Enumerate the design space without sampling a schedule or binding questions."""
from __future__ import annotations

from collections import Counter
import hashlib
from itertools import combinations, permutations, product
import json


BLOCKS = (("A0", "A1"), ("H0", "H1"), ("AS", "AD"))
ARMS = tuple(sorted(a for p in BLOCKS for a in p))
CONTRASTS = (BLOCKS[0], BLOCKS[1], ("A1", "AD"), ("A1", "AS"))
CONDITIONS = ("fixed", "rotate")
PHASES = {"cal": (3, 0), "aa": (4, 16), "dev": (4, 48),
          "p4": (4, 16), "confirm": (16, 64)}


def require(ok, label):
    if not ok:
        raise ValueError(label)


def fingerprint(data):
    raw = json.dumps(data, ensure_ascii=True, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(raw.encode("ascii")).hexdigest()


def diagonals():
    """In each wait class there must be one row from each condition-order half."""
    return sorted(m for m in permutations(range(4)) if m[0] + m[3] == m[1] + m[2] == 3)


def precedence(row, contrast):
    return row.index(contrast[0]) < row.index(contrast[1])


def blocks(row):
    return tuple(frozenset(row[i:i + 2]) for i in range(0, 6, 2))


def halves(kind, offset):
    # Start with actual arm rows. Pair rows with opposite precedence, then join
    # the halves on the signatures required by diagonal balance.
    choices = [r for r in permutations(ARMS) if set(blocks(r)) == set(map(frozenset, BLOCKS))]
    for x, y in permutations(choices, 2):
        if (precedence(x, BLOCKS[0]), precedence(y, BLOCKS[0])) != (kind == 0, kind == 1):
            continue
        if blocks(x) == blocks(y):
            continue
        if any(precedence(x, p) == precedence(y, p) for p in (*CONTRASTS, BLOCKS[2])):
            continue
        if not offset and any(not 4 <= x.index(a) + y.index(a) + 2 <= 10 for a in ARMS):
            continue
        yield (x, y)


def condition_rows(kind):
    by_signature = {}
    for part in halves(kind, 2):
        signature = tuple(precedence(part[0], p) for p in CONTRASTS)
        by_signature.setdefault(signature, []).append(part)
    for part in halves(kind, 0):
        signature = tuple(precedence(part[0], p) for p in CONTRASTS)
        for other in by_signature.get(signature, ()):
            rows = part + other
            if len(set(map(blocks, rows))) != 4:
                continue
            ranks = [[r.index(a) + 1 for r in rows] for a in ARMS]
            if all(len(set(u)) == 4 and sum(u) == 14 for u in ranks):
                yield rows


def templates():
    sets = [sorted(condition_rows(i)) for i in range(2)]
    for fixed, rotate in product(*sets):
        if not all(len({r.index(a) for r in fixed + rotate}) == 6 for a in ARMS):
            continue
        if all((fixed[k][-1] != rotate[k][0] if k < 2 else rotate[k][-1] != fixed[k][0])
               for k in range(4)):
            yield (fixed, rotate)


def inspect(template, mapping):
    """Independent checks in service order, also applicable to a future locked matrix."""
    require(sorted(mapping) == list(range(4)), "invalid row assignment")
    require(len(template) == 2 and all(len(rows) == 4 for rows in template), "matrix shape")
    orders = tuple(i >= 2 for i in mapping)
    waits = (0, 1, 1, 0)
    require(len(set(zip(orders, waits))) == 4, "wait/condition alias")
    seen = {a: set() for a in ARMS}
    relations = {}
    for c, rows in enumerate(template):
        run = [rows[i] for i in mapping]
        require(len(set(map(blocks, run))) == 4, "duplicate pair positions")
        for k, row in enumerate(run):
            require(tuple(sorted(row)) == ARMS, "arm mismatch")
            require(all(abs(row.index(x) - row.index(y)) == 1 for x, y in BLOCKS), "adjacency")
            require(precedence(row, BLOCKS[0]) == (mapping[k] % 2 == c), "A direction")
            if c == orders[k]:
                require(row[-1] != template[1 - c][mapping[k]][0], "boundary repeat")
        for a in ARMS:
            ranks = [row.index(a) + 1 for row in run]
            require(len(set(ranks)) == 4 and sum(ranks) == 14, "within-condition ranks")
            require(4 <= sum(r for r, second in zip(ranks, orders) if not second) <= 10,
                    "first-half rank sum")
            seen[a].update(ranks)
        main = [precedence(r, BLOCKS[0]) for r in run]
        for p in (*CONTRASTS, BLOCKS[2]):
            signs = [precedence(r, p) for r in run]
            require(len(set(zip(signs, orders))) == 4, "condition-order imbalance")
            if p == BLOCKS[2]:
                continue
            require(len(set(zip(signs, waits))) == 4, "wait imbalance")
            if p != BLOCKS[0]:
                require(signs == main or signs == [not v for v in main], "order interaction")
                relations[CONDITIONS[c] + "/" + "-".join(p)] = "same" if signs == main else "opposite"
    require(all(len(positions) == 6 for positions in seen.values()), "joint coverage")
    return relations


def strata():
    """Return sorted launch numbers receiving fixed first. No direction constraints."""
    return [seq for seq in combinations(range(16), 8)
            if all(sum(i % 4 == w for i in seq) == 2 for w in range(4))]


def order_slots():
    return [(k, c) for k in range(16) for c in CONDITIONS]


def blind_layout():
    matrix = []
    for k in range(4):
        row = [dict(load=load, labels="AB" if (k + j) % 2 == 0 else "BA")
               for j, load in enumerate(("long_tool", "partial7"))]
        matrix.append(row if k < 2 else row[::-1])
    for name in ("long_tool", "partial7"):
        require(len({(j, w["labels"]) for r in matrix for j, w in enumerate(r)
                     if w["load"] == name}) == 4, "blind label order")
    return matrix


def costs():
    def limits(phases):
        launches, windows = map(sum, zip(*(PHASES[name] for name in phases)))
        seconds = [(launches * 936 + windows * t * 10) / 10 for t in (7, 15)]
        return dict(services=launches, tests=windows, references=launches * 3,
                    warmups=launches * 4, total_windows=windows + launches * 3,
                    projected_seconds_excluding_new_observation=seconds)
    result = dict(base=limits(list(PHASES)[:-1]), additional=limits(["confirm"]), all=limits(PHASES))
    require([result["all"][s] for s in ("services", "total_windows", "warmups")] == [31, 237, 124],
            "service budget")
    return result


def audit():
    catalog, maps = list(templates()), diagonals()
    require(len(catalog) == 768 and catalog == sorted(set(catalog)), "candidate family")
    require(len(maps) == 8, "mapping count")
    relations = {}
    for matrix, m in product(catalog, maps):
        for key, value in inspect(matrix, m).items():
            relations.setdefault(key, Counter())[value] += 1
    require(len(relations) == 6 and all(sum(d.values()) == 6144 for d in relations.values()),
            "incomplete relationship table")
    perms = strata()
    require(len(perms) == 1296 and perms == sorted(set(perms)), "stratification count")
    counts = [sum(i in r for r in perms) for i in range(16)]
    require(counts == [648] * 16, "unequal conditional allocation")
    bits = order_slots()
    require(len(set(bits)) == len(bits) == 32, "confirmation arm slots")
    return dict(scope="design_only", selected_indices=None, assigned_directions=None,
                counts={s: dict(services=n, tests=t) for s, (n, t) in PHASES.items()},
                budget=costs(), blind=blind_layout(),
                encoding="SHA256 of sorted nested arrays, ASCII JSON, compact separators, no LF",
                development=dict(templates=len(catalog), templates_sha256=fingerprint(catalog),
                                 row_maps=maps, combinations=len(catalog) * len(maps),
                                 relation_to_A0_before_A1=relations),
                confirmation=dict(fixed_first_subsets=len(perms), subsets_sha256=fingerprint(perms),
                                  fixed_first_per_launch=counts, rotation=[k % 4 for k in range(16)],
                                  condition_order_independent_of_arm_slots=True,
                                  arm_slots=bits, independent_bits_required=len(bits),
                                  unconstrained_arm_orders=2 ** len(bits),
                                  sampled_bits=0, same_fixed_direction_patterns=2))
