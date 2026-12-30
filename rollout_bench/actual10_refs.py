"""V2: single-turn R9 calibration has no return. The original v1 reader is retained."""
from unittest.mock import patch
from . import actual10
from .lock10 import require, verify

multi = actual10.tails
original = actual10.client9.validate


def tails(calls):
    if any(c["turn"]==2 for c in calls):
        return multi(calls)
    require(len(calls)==16 and all(c["case"]=="four" and c["turn"]==1 and
            c["history_tokens"]==c["history_refill_tokens"]==0 for c in calls),
            "unexpected missing return")
    slow = max(c["end_ms"] for c in calls)
    return dict(last_return_step=None, end_ms=slow, slowest="|".join(sorted({
                str(c["group"]) for c in calls if c["end_ms"]==slow})),
                last_return_ids=None, peak_refill=None)


def validate(raw, meta, case, plan, old=False):
    w, calls, steps, rows = original(raw,meta,case,plan,old)
    if not old:
        require(raw["case"]=="four" and not w["history_refill_tokens"], "unexpected history")
        w["history_refill_tokens"] = sum(c["history_refill_tokens"] for c in calls)
    return w,calls,steps,rows


def run(entry):
    verify("actual-v2")
    with patch.object(actual10, "tails", tails), patch.object(actual10.client9,"validate",validate):
        return entry()


if __name__ == "__main__":
    run(actual10.main)
