"""P4 evidence from closed-loop captures. Numerical labels are review candidates.

Only feedback.judge determines the reward and the second prompt. All semantic
labels here are offline. Preserve both answers for human reading, especially
for conflicting conclusions, unsupported arithmetic and truncation.
"""
from __future__ import annotations

from collections import defaultdict
from decimal import Decimal
from fractions import Fraction
import re

from .feedback import judge
from .loads7 import catalog7
from .round3_audit import require
from .study3 import digest


_NUM = r"[+-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?"
_UNIT = r"(?:\s+(minutes?|seats?|postcards?|dollars?))?"
_UNITS = {"net_fill":"minute", "equal_rows":"seat", "reverse_balance":"postcard",
          "weekly_saving":"dollar"}
_MARK = (r"(?:####|\b(?:final\s+)?(?:answer|result)\s*(?:is\b\s*:?|[:=])|"
         r"\\boxed\{)\s*\$?("+_NUM+r")\}?")
_CLAIM = re.compile(_MARK+_UNIT+r"\.?\s*$", re.I)
_MENTIONS = re.compile(_MARK+r"(?!\w|[.,]\d)", re.I)
_SINGLE = re.compile(r"\$?("+_NUM+r")"+_UNIT+r"\.?", re.I)
_EQUATION = re.compile(r"(?<![\w.,])("+_NUM+r")\s*([+\-*/×÷])\s*("+_NUM+
                       r")\s*=\s*("+_NUM+r")(?!\w|[.,]\d)")
_VALUES = re.compile(r"(?<![\w.,])"+_NUM+r"(?!\w|[.,]\d)")
_CHANGES = ("number", "format", "ambiguous", "loss", "unchanged")


def _number(s):
    return Decimal(s.replace(",", ""))


def _equations(line):
    """Check only isolated binary equations. Never execute generated code."""
    for match in _EQUATION.finditer(line):
        left, op, right, shown = match.groups()
        if re.search(r"[+\-*/×÷=]\s*$", line[:match.start()]):
            continue
        a, b, result = [Fraction(_number(n)) for n in (left, right, shown)]
        if op in "/÷":
            actual = a/b if b else None
        else:
            actual = {"+":a+b, "-":a-b, "*":a*b, "×":a*b}[op]
        yield dict(expression=match[0], shown=shown, exact=str(actual) if actual is not None else None,
                   valid=actual == result, suffix=line[match.end():].strip())


def review(text, reference, reason, template=None):
    """An isolated final claim can supply a value. A stray last digit cannot.

    A terminal equation is considered only with a matching task unit. Other
    equations are shown for inspection. Strict, semantic and causal questions
    are distinct. Seeing the reference in an allegedly wrong answer triggers
    review even if it might just be a coincidence.
    """
    ref = _number(reference)
    strict = judge(text, reference)
    lines = text.replace("**", "").replace("\u2212", "-").strip().splitlines() or [""]
    claims, equations = [], []
    value, evidence, unit = None, None, None
    for n, line in enumerate(lines, 1):
        eqs = list(_equations(line))
        equations.extend(dict(line=n, **e) for e in eqs)
        claims.extend(m[1] for m in _MENTIONS.finditer(line))
        match = _CLAIM.search(line)
        if not match and len(lines) == 1:
            match = _SINGLE.fullmatch(line.strip())
            if match:
                claims.append(match[1])
        if match:
            if n == len(lines):
                value, unit, evidence = match[1], match[2], match[0].strip()
        elif n == len(lines) and eqs:
            equation = eqs[-1]
            label = equation["suffix"].rstrip(".").strip().lower()
            if label and label.rstrip("s") == _UNITS.get(template) and equation["valid"]:
                value, unit, evidence = equation["shown"], label, line
    seen = any(_number(m[0]) == ref for m in _VALUES.finditer(text))
    issues = []
    if reason == "length":
        issues.append("length")
    if value is None:
        issues.append("unclear_conclusion")
    else:
        if unit and unit.lower().rstrip("s") != _UNITS.get(template):
            issues.append("unit_mismatch")
        if any(_number(v) != _number(value) for v in claims):
            issues.append("conflicting_claim")
        if _number(value) != ref and seen:
            issues.append("reference_also_present")
        if any(not e["valid"] for e in equations):
            issues.append("inconsistent_arithmetic")
    semantic = ("ambiguous" if issues else "correct" if _number(value) == ref else "wrong")
    return dict(strict=strict, reward=int(strict == "correct"), candidate=value,
                semantic=semantic, evidence=evidence, issues=issues, reference_seen=int(seen),
                claims=claims, equations=equations, text=text)


def _index(records, expected):
    keyed = {(r["trajectory"],r["turn"]):r for r in records}
    require(len(keyed) == len(records) and keyed.keys() == expected,
            "feedback identity duplicated or missing")
    return keyed


def _group_summary(items, base):
    scores = dict(base, identities=len(items))
    for turn in ("first", "last"):
        values = [x[turn+"_reward"] for x in items if x[turn+"_reward"] is not None]
        scores[turn+"_agreed"] = len(values)
        scores[turn+"_correct"] = sum(values)
        scores[turn+"_informative"] = int(len(set(values)) > 1) if len(values) == len(items) else None
    for change in _CHANGES:
        scores[change] = sum(r["change"] == change for r in items)
    scores["unresolved_changes"] = sum(r["change"] is None for r in items)
    return scores


def rows(raw, plan):
    """Return eight trajectories and four within-arm question groups per P4 window."""
    case = raw["case"]
    tasks = catalog7().get(case, {}).get("questions7")
    ids = {(p["id"],turn) for p in plan for turn in (1,2)}
    require(len(plan) == 8 and len(ids) == 16, "expected eight distinct P4 trajectories")
    calls = _index(raw["requests"], ids)
    answers = _index(raw["tokens"], ids)
    details, groups = [], defaultdict(list)
    info = {k:raw[k] for k in ("job", "window", "case", "strategy", "repeat")}
    for p in plan:
        tr = p["id"]
        q = tasks[p["source_line"]-1] if tasks else {}
        ref = p["reference"]
        require(q.get("reference", ref) == ref, "changed answer key")
        row = dict(info, trajectory=tr, sample=p["sample_id"], group=p["group_id"],
                   source=p["source"], line=p["source_line"], template=q.get("template"),
                   question=q.get("question"), reference=ref)
        prompt = list(p["prompt_ids"])
        for turn, side in enumerate(("first", "last"), 1):
            r, a = calls[tr,turn], answers[tr,turn]
            output, text = a["output_ids"], a["text"]
            seed = (p["seed"]+(raw["repeat"]-1)*10007+(turn-1)*1000003) % 2**31
            reason, cap = r["finish_reason"], p["budgets"][turn-1]
            result = review(text, ref, reason, row["template"])
            require(r["seed"] == seed and r["group"] == p["group_id"] and
                    r["sample"] == p["sample_id"] and not r["error"] and
                    r["input_tokens"] == len(prompt) and r["budget"] == r["issued_budget"] == cap and
                    0 < r["output_tokens"] == len(output) <= cap and r["full"] == (len(output) == cap)
                    and (reason == "stop" or (reason == "length" and r["full"])),
                    "feedback seed, prompt size, budget or stop mismatch")
            require(result["strict"] == r["verdict"] and result["reward"] == r["reward"],
                    "feedback score mismatch")
            result.update(seed=seed, reason=reason, budget=cap, tokens=len(output),
                          at_cap=int(r["full"]), stop_at_cap=int(reason == "stop" and r["full"]),
                          input_tokens=len(prompt), input_hash=digest(prompt), output_hash=digest(output))
            row.update({side+"_"+k:v for k,v in result.items()})
            if turn == 1:
                obs = a["observation"]
                require(r["feedback"] == r["verdict"] and r["first_text"] == text and
                        r["first_hash"] == digest(output) and obs == p["feedback_options"][r["feedback"]],
                        "first answer or feedback changed")
                row.update(feedback=r["feedback"], observation_hash=digest(obs))
                prompt += list(output)+list(obs[int(bool(obs) and output[-1] == obs[0]):])
        row["gain"] = row["last_reward"]-row["first_reward"]
        row["change"] = ("loss" if row["gain"] < 0 else "unchanged" if row["gain"] == 0
                         else "ambiguous" if row["last_semantic"] != "correct"
                         else {"wrong":"number", "correct":"format",
                               "ambiguous":"ambiguous"}[row["first_semantic"]])
        row["semantic_pair"] = row["first_semantic"]+"->"+row["last_semantic"]
        row["semantic_gain"] = (None if "ambiguous" in row["semantic_pair"] else
                                int(row["last_semantic"] == "correct")-
                                int(row["first_semantic"] == "correct"))
        row["review_required"] = int(bool(row["gain"]) or row["semantic_gain"] != 0)
        row["identity"] = digest([case, raw["repeat"], tr, row["first_seed"], row["last_seed"],
                                  row["first_input_hash"], p["budgets"], p["wait_ms"]])
        row["generation"] = digest([row["first_output_hash"],row["last_output_hash"]])
        row["text_pair"] = digest([row["first_text"],row["last_text"]])
        details.append(row)
        groups[p["group_id"]].append(row)
    require(len(groups) == 4 and all({r["sample"] for r in g} == {0,1} for g in groups.values()),
            "P4 requires two matched samples per question")
    summaries = []
    for group, items in sorted(groups.items()):
        base = dict(info, group=group, line=items[0]["line"], template=items[0]["template"],
                    reference=items[0]["reference"], unique_pairs=len({r["generation"] for r in items}),
                    unique_text_pairs=len({r["text_pair"] for r in items}))
        summaries.append(_group_summary(items, base))
    return details, summaries


def identities(trajectories):
    """Pair arms per planned identity. Preserve disagreements without a majority vote."""
    by_id, arms, groups = defaultdict(dict), defaultdict(set), defaultdict(list)
    fields = ("job", "case", "repeat", "group")
    for r in trajectories:
        tag = tuple(r[k] for k in fields)
        arm = r["strategy"]
        arms[tag[:3]].add(arm)
        bucket = by_id[tag+(r["sample"],)]
        require(arm not in bucket, "repeated feedback arm")
        bucket[arm] = r
    aligned, summaries = [], []
    for key, entries in sorted(by_id.items()):
        tag = key[:-1]
        require(entries.keys() == arms[tag[:3]] and len({x["identity"] for x in entries.values()}) == 1,
                "unmatched feedback arms or initial prompts")
        items = list(entries.values())
        row = {k:items[0][k] for k in fields+("trajectory","sample","source","line","template",
                "reference","identity","first_seed","last_seed","first_input_hash")}
        for k in ("first_reward","last_reward","gain","change","semantic_pair","semantic_gain",
                  "generation","text_pair"):
            vals = {r[k] for r in items}
            row[k] = vals.pop() if len(vals) == 1 else None
        row.update(arms=len(items), unique_pairs=len({r["generation"] for r in items}),
                   unique_text_pairs=len({r["text_pair"] for r in items}),
                   disagreement=int(row["first_reward"] is None or row["last_reward"] is None),
                   change_disagreement=int(row["change"] is None),
                   semantic_disagreement=int(row["semantic_pair"] is None),
                   by_arm={k:[r["first_reward"],r["last_reward"],r["change"],r["generation"]]
                           for k,r in sorted(entries.items())})
        for k in ("first_output","last_input","last_output"):
            row["same_"+k] = int(len({r[k+"_hash"] for r in items}) == 1)
        aligned.append(row)
        groups[tag].append(row)
    for tag, group in sorted(groups.items()):
        require(len(group) == 2, "unpaired question")
        base = dict(zip(fields,tag), line=group[0]["line"], template=group[0]["template"],
                    reference=group[0]["reference"])
        summaries.append(_group_summary(group, base))
    return aligned, summaries
