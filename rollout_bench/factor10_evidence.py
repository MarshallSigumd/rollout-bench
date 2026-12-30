"""Bidirectional version witnesses and per-return costs, within one R8 trace."""
from __future__ import annotations

from .replay9_inputs import check


def ratio(c, g):
    return c / g if g else None


def costs(items):
    """Keep all ties and zero-gain windows. Never average individual C/G."""
    check(len(items) == len({x["identity"] for x in items}) > 0, "unpaired identities")
    g = sum(max(0, x["saved"]) for x in items)
    c = sum(max(0, -x["saved"]) for x in items)
    worst = max(max(0, -x["saved"]) for x in items)
    harmed = sorted(x["identity"] for x in items if x["saved"] < 0)
    worst_ids = sorted(x["identity"] for x in items if worst and -x["saved"] == worst)
    before, after = (sum(x[k] for x in items) for k in ("before", "after"))
    check(all(x["before"] - x["after"] == x["saved"] for x in items) and
          before - after == g - c, "inconsistent per-person costs")
    high = max(x["after"] for x in items)
    return dict(before=before, after=after, G=g, C=c, net=g-c, ratio=ratio(c, g), worst=worst,
                harmed=len(harmed), harmed_ids=harmed, worst_ids=worst_ids,
                max_before=max(x["before"] for x in items), max_after=high,
                max_after_ids=sorted(x["identity"] for x in items if x["after"] == high),
                changed=sum(bool(x["saved"]) for x in items))


def _first(left, right, transform=lambda x: x):
    check(list(left) == list(right), "different fixed event order")
    return next((at for at in left if transform(left[at]) != transform(right[at])), None)


def lineage(v):
    return (v.slot, v.generation, v.key, v.seed, v.depth, v.born, v.full)


def version(v):
    return dict(slot=v.slot, generation=v.generation, key=v.key, writer=v.seed,
                depth=v.depth, born=v.born, full=v.full)


def _origin(run, at):
    if at is None:
        return None
    e = run.events[at]
    return dict(at=at, seed=e["seed"], stage=e["stage"],
                identity=run.t.calls[e["seed"]].identity)


def _full_victims(run):
    # Filter cold slots and unpublished tails. A later rewrite in the same
    # numbered generation is not evidence of a common *pre-fork* version.
    return {at: {lineage(run.versions[p]) for p in row
                 if p[1] and run.versions[p].full is not None}
            for at, row in run.victims.items()}


def forks(left, right):
    check(left.t is right.t, "no physical alignment across windows")
    fork = _first(left.states, right.states)
    state = _origin(left, fork)
    if fork is not None:
        check(fork in left.rankings and left.rankings[fork] == right.rankings[fork],
              "first permutation must share the pre-release state")
        a, b = left.states[fork], right.states[fork]
        check(sorted(a) == sorted(b), "fork changed capacity")
        j = next(i for i, pair in enumerate(zip(a, b)) if pair[0] != pair[1])
        state.update(position=j, baseline=a[j:j+4], variant=b[j:j+4],
                     eligible=len(left.rankings[fork]["scores"]))
    head = _first(left.states, right.states, lambda q: q[:1])
    seq = _first(left.takes, right.takes)
    changed = _first(left.takes, right.takes, set)
    take = _origin(left, changed)
    if changed is not None:
        a, b = set(left.takes[changed]), set(right.takes[changed])
        take.update(baseline_only=sorted(a-b), variant_only=sorted(b-a))
    av, bv = _full_victims(left), _full_victims(right)
    diff = _first(av, bv)
    victims = _origin(left, diff)
    if diff is not None:
        victims.update(baseline_only=sorted(av[diff]-bv[diff]),
                       variant_only=sorted(bv[diff]-av[diff]))
    return dict(first_queue=state, first_head=_origin(left, head),
                first_take_order=_origin(left, seq), first_take_set=take,
                first_victims=victims)


def explain(missing, surviving, seed, fork):
    """Anchor the first missing depth to a full, pre-permutation generation.

    The shorter-hit side can be either policy. Later-generation differences
    remain useful counterexamples, but cannot receive this direct credit.
    """
    check(missing.t is surviving.t, "different trace")
    short, long = missing.lookups[seed], surviving.lookups[seed]
    d = len(short.hits)
    check(short.at == long.at and short.call is long.call and
          d < len(long.hits), "unpaired return or no longer hit")
    v = long.hits[d]
    old = missing.versions.get(v.ident)
    same = old is not None and lineage(old) == lineage(v)
    common = bool(same and fork is not None and v.full is not None and
                  v.full < fork and v.born < fork)
    # When the direct test fails, keep a diagnostic for the most recent
    # individual disappearance of that key. It need not be a common version.
    lost = [p for p in missing.versions.values() if p.key == v.key and
            p.death is not None and p.death < short.at]
    other = max(lost, key=lambda p: p.death) if lost else None
    gone = old if common else other
    death = gone.death if gone is not None else None
    successor = missing.versions.get((gone.slot, gone.generation+1)) if gone else None
    in_prefix = (v.key == long.call.query[d] and
                 all(x.key == long.call.query[j] and x.full is not None and
                     (x.death is None or x.death >= long.at) and
                     x.ident in long.copies[j] for j, x in enumerate(long.hits)))
    if d * 16 >= short.call.history:
        reason = "outside_history"
    elif not in_prefix:
        reason = "broken_surviving_prefix"
    elif short.copies[d]:
        reason = "alternative_copy"
    elif not common:
        reason = "postfork_or_reborn"
    elif (death is None or not fork <= death < short.at or
          v.ident not in missing.victims[death] or v.ident in surviving.victims[death] or
          successor is None or successor.born != death):
        reason = "unverified_replacement"
    else:
        reason = "direct"
    return dict(gap_depth=d, missing_side=missing.mode, surviving_side=surviving.mode,
                version=version(v), common=common, overwritten_at=death,
                lost_version=version(gone) if gone else None,
                overwriter=missing.events[death]["seed"] if death is not None else None,
                overwrite_identity=(missing.t.calls[missing.events[death]["seed"]].identity
                                    if death is not None else None),
                retired_slot_taken=bool(death is not None and gone.slot in missing.takes[death]),
                survivor_slot_taken=bool(death is not None and v.slot in surviving.takes[death]),
                replacement=version(successor) if successor else None,
                missing_copies=short.copies[d], surviving_copies=long.copies[d],
                continuous=in_prefix, strict=reason == "direct", reason=reason)


def compare(left, right):
    events = forks(left, right)
    at = events["first_queue"]["at"] if events["first_queue"] else None
    people = []
    for seed, q in left.lookups.items():
        if q.call.turn != 2:
            continue
        other = right.lookups[seed]
        x = dict(identity=q.call.identity, seed=seed, lookup=q.at, before=q.refill,
                 after=other.refill, saved=q.refill-other.refill,
                 before_hits=len(q.hits), after_hits=len(other.hits), strict=False,
                 reason="unchanged")
        if x["saved"]:
            pair = (left, right) if x["saved"] > 0 else (right, left)
            x.update(explain(*pair, seed, at))
        people.append(x)
    direct = sorted((x for x in people if x["strict"]), key=lambda x: x["lookup"])
    versions = {(x["version"]["slot"], x["version"]["generation"]) for x in direct}
    measures = costs(people)
    check((left.refill, right.refill) == (measures["before"], measures["after"]),
          "refill totals")
    measures.update(
        linked_gain=sum(x["saved"] > 0 for x in direct),
        linked_loss=sum(x["saved"] < 0 for x in direct),
        linked_versions=len(versions),
        linked_G=sum(max(0, x["saved"]) for x in direct),
        linked_C=sum(max(0, -x["saved"]) for x in direct),
        changed_width_steps=sum(a != b for a, b in zip(left.widths, right.widths)),
        changed_hit_lengths=sum(len(q.hits) != len(right.lookups[seed].hits)
                                for seed, q in left.lookups.items()))
    events.update(first_effect=direct[0]["lookup"] if direct else None,
                  first_linked_take=min((x["overwritten_at"] for x in direct), default=None))
    return dict(baseline=left.mode, variant=right.mode, **measures, **events, identities=people)


def placebo(left, right):
    check(left.mode == right.mode == "off", "placebo requires two independent off runs")
    check(left is not right and left.t is right.t, "invalid placebo")
    report = compare(left, right)
    check(not report["first_queue"] and not report["first_take_order"] and
          not report["first_victims"] and not report["first_effect"] and
          not report["G"] and not report["C"] and left.events == right.events and
          left.widths == right.widths and left.ledger == right.ledger and
          left.summary() == right.summary(), "off placebo changed")
    return dict(same=True, queue_changes=0, victim_changes=0, net=0, success=False)
