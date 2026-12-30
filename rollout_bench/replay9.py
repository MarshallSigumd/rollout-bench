"""Window-local verification of physical KV histories and fixed-endpoint shadows.

The public R9 entry point requires the mode supplied by the frozen matrix.
Stored window labels are never used to choose the policy. A missing observed
event raises ReplayError. Only a counterfactual failure is returned in-band.
"""
from __future__ import annotations

from .replay9_inputs import ReplayError, Trace, check
from .replay9_pool import Replay, VARIANTS
from .replay9_bounds import floor_for


def _first_diff(a, b, *, unordered=False, head=False):
    check(a.keys() == b.keys(), "different event sets")
    for k, left in a.items():
        right = b[k]
        if unordered:
            left, right = sorted(left), sorted(right)
        if head:
            left, right = left[:1], right[:1]
        if left != right:
            return k
    return None


def _location(run, at):
    return dict(at=at, **run.events[at]) if at is not None else None


def _witness(before, after, fork, prior, current):
    """One missing depth must be explained by an identical pre-fork version.

    Even if the original root reappears in its old slot, it cannot be the
    original witness after a new allocation. No credit for a surviving suffix.
    """
    d = len(prior.hits)
    if fork is None or d >= len(current.hits) or 16*d >= current.call.history:
        return None
    # copies lists include disconnected suffixes; explicitly rule out fallback.
    if prior.copies[d]:
        return None
    v = current.hits[d]
    old = before.versions.get(v.ident)
    if not old or v.full is None or v.full >= fork or v.born >= fork:
        return None
    if (old.seed, old.depth, old.born, old.full, old.key) != (
            v.seed, v.depth, v.born, v.full, v.key):
        return None
    if (v.key != current.call.path[d] or not old.death or
            not fork <= old.death < prior.at or
            v.death is not None and v.death < current.at or
            v.ident not in before.victims[old.death] or
            v.ident in after.victims[old.death]):
        return None
    return dict(identity=current.call.identity, return_seed=current.call.seed, at=current.at,
                overwritten_at=old.death, by=before.events[old.death]["seed"],
                key=v.key, slot_version=v.ident, writer=v.seed, born=v.born,
                full_at_task=v.full, depth=d, baseline_copies=prior.copies[d],
                retained_copies=current.copies[d], baseline_hits=d,
                variant_hits=len(current.hits), local_saving=prior.refill-current.refill)


def compare(before, after, *, compact=False):
    """Both runs use the *same object* for their observed order and token tree."""
    check(before.t is after.t, "cannot compare slot numbers across windows")
    fork = _first_diff(before.states, after.states)
    head = _first_diff(before.states, after.states, head=True)
    order = _first_diff(before.takes, after.takes)
    slots = _first_diff(before.takes, after.takes, unordered=True)
    victims = _first_diff(before.victims, after.victims, unordered=True)
    witnesses, detail = [], []
    for seed, q in before.lookups.items():
        if q.call.turn != 2:
            continue
        now = after.lookups[seed]
        link = _witness(before, after, fork, q, now)
        if link:
            witnesses.append(link)
        detail.append(dict(identity=q.call.identity, seed=seed, at=q.at,
                           before=q.refill, after=now.refill, saved=q.refill-now.refill,
                           before_blocks=len(q.hits), after_blocks=len(now.hits)))
    witnesses.sort(key=lambda w: (w["overwritten_at"], w["at"]))
    saved = sum(max(d["saved"], 0) for d in detail)
    transferred = sum(max(-d["saved"], 0) for d in detail)
    net = saved - transferred
    check(net == before.refill-after.refill, "per-identity net")
    output = dict(baseline=before.mode, variant=after.mode, saved=saved,
                  transferred=transferred, net_saved=net,
                  worst_cost=max([0]+[-d["saved"] for d in detail]),
                  different_order=order is not None, different_set=slots is not None,
                  different_versions=victims is not None, direct=bool(witnesses),
                  direct_saved=sum(w["local_saving"] for w in witnesses),
                  by_identity=detail, changed_width_steps=sum(x != y for x, y in
                                                             zip(before.widths, after.widths)))
    if compact:
        return output
    first_queue = _location(before, fork)
    if fork is not None:
        x, y = before.states[fork], after.states[fork]
        j = next((i for i, pair in enumerate(zip(x, y)) if pair[0] != pair[1]), min(len(x), len(y)))
        first_queue.update(position=j, baseline=x[j:j+3], variant=y[j:j+3])
    first_victim = _location(before, victims)
    if victims is not None:
        x, y = set(before.victims[victims]), set(after.victims[victims])
        first_victim.update(baseline_only=sorted(x-y), variant_only=sorted(y-x))
    output.update(first_queue=first_queue, first_head=_location(before, head),
                  first_take_order=_location(before, order), first_take_set=_location(before, slots),
                  first_victims=first_victim, links=witnesses,
                  first_victims_linked=any(w["overwritten_at"] == victims for w in witnesses))
    return output


def _run(raw, plan, mode, *, legacy, shadow, ledger):
    trace = Trace(raw, plan, mode, legacy=legacy)
    actual = Replay(trace, mode, verify=True, ledger=ledger).run()
    bound = floor_for(trace, actual, ledger) if trace.partial else None
    info = dict(window=raw["window"], mode=mode, actual_refill=actual.refill,
                lost_versions=len(actual.losses), floor=bound["floor"] if bound else None,
                bound=bound, observed=actual.summary(), mode_verified=True,
                measured_waiters=trace.arrival_known, handoffs=actual.handoffs,
                engine_receipts=len(trace.received), observed_callbacks=dict(trace.callback_counts),
                modes={mode:actual.summary()}, shadow_ok=None, direct=False, net_saved=None,
                proof={}, shadow_errors={}, steps=len(trace.frames))
    if not shadow:
        return info
    # A live path is checked before any alternate is evaluated; each alternate
    # gets no slot contents, hits or physical free-list order from that replay.
    runs = {mode:actual}
    for trial in VARIANTS:
        if trial == mode:
            continue
        try:
            runs[trial] = Replay(trace, trial).run()
        except ReplayError as exc:
            info["shadow_errors"][trial] = str(exc)
            continue
        r = runs[trial]
        check(bound is None or r.refill >= bound["floor"], "shadow below interval floor")
        if bound:
            check(all(r.events[k]["free_after"] == expected["free_after"]
                      for k, expected in actual.events.items()), "shadow live-set shape")
        info["modes"][trial] = r.summary()
        if ledger is not None:
            ledger.setdefault("shadows", {})[trial] = dict(
                step_width_changes=[[i,w] for i,w in enumerate(r.widths) if w != actual.widths[i]],
                choices=[[list(at), r.takes[at], r.victims[at]] for at in r.takes
                         if r.takes[at] != actual.takes[at] or r.victims[at] != actual.victims[at]],
                hits=[[s, [v.ident for v in q.hits]] for s,q in r.lookups.items()])
    proof = info["proof"]
    if "off" in runs:
        # Independently repeat even when off was the observed configuration.
        off = runs["off"]
        repeat = Replay(trace, "off").run()
        sham = compare(off, repeat)
        check(sham["first_queue"] is None and not sham["different_versions"] and
              not sham["different_order"] and not sham["direct"] and
              not sham["saved"] and not sham["transferred"] and
              off.summary() == repeat.summary() and off.widths == repeat.widths and
              off.events == repeat.events and off.versions.keys() == repeat.versions.keys() and
              all((v.born,v.full,v.death,v.key,v.seed,v.depth,v.idle) ==
                  (w.born,w.full,w.death,w.key,w.seed,w.depth,w.idle) for v,w in
                  zip(off.versions.values(),repeat.versions.values())) and
              all(q.copies == repeat.lookups[k].copies and
                  [v.ident for v in q.hits] == [v.ident for v in repeat.lookups[k].hits]
                  for k,q in off.lookups.items()), "off placebo changed")
        proof["off_placebo"] = dict(direct=False, net_saved=0, identical=True)
    for base, variant in (("off","original"), ("stable","depth"), ("original","stable"),
                          ("original","depth"), ("original","time"), ("original","reprice"),
                          ("reprice","hold"), ("reprice","mark"), ("hold","hold_mark"),
                          ("original","release_mark"), ("original","hold_mark")):
        if base in runs and variant in runs:
            proof[variant+"_vs_"+base] = compare(runs[base], runs[variant],
                                                compact=(variant != "original"))
    info["shadow_ok"] = "off" in runs
    if info["shadow_ok"]:
        primary = proof.get(mode+"_vs_off")
        if primary is None:
            primary = compare(runs["off"], actual)
            proof[mode+"_vs_off"] = primary
        info.update(direct=primary["direct"], net_saved=primary["net_saved"])
    return info


def audit_window(raw, plan, mode, shadow=True, *, ledger=None):
    """R9 observations only. The caller also checks the locked arm and process.

    'direct' and 'net_saved' compare the recorded mode with its own off shadow.
    An observed off can never receive direct credit. Off-to-original alternatives
    from any source are in proof.original_vs_off. Supplying an empty ledger dict
    additionally retains the physical event details for an offline archive.
    """
    try:
        return _run(raw, plan, mode, legacy=False, shadow=shadow, ledger=ledger)
    except ReplayError:
        raise
    except (AttributeError, KeyError, TypeError, IndexError, ValueError) as exc:
        raise ReplayError(f"malformed R9 evidence: {exc}") from exc


def audit_legacy(raw, plan, mode, *, shadow=True, ledger=None):
    """R8-only entry. Later same-step identities are a hindsight diagnostic."""
    return _run(raw, plan, mode, legacy=True, shadow=shadow, ledger=ledger)
