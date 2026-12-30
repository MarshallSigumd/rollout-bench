"""Contracts with synthetic tokens only. Does not open question banks or frozen plans."""
from __future__ import annotations

import ast
from collections import Counter
from itertools import combinations, permutations, product
from pathlib import Path
import re

from .design10_matrix import fingerprint, require
from .feedback import _STATUS, judge
from .round3_data import _calculator, reward


ROOT = Path(__file__).resolve().parents[1]
REVISION = "3101c7d5072418e28b9008a6636bde82a006892c"
SOURCE = "3730d312f6e3440559ace48831e51066acaca737f6eabec99bccb9e4b3c39d14"
WAIT = ((0, 250), (250, 500), (500, 250), (250, 0))
P4_ORDER = ("0132", "1203", "2310", "3021")
REPEAT = {"reference": 199, "aa": 900, "dev": 910, "confirm": 920, "p4": 950}
IDS = tuple(product(range(4), range(2)))
CAP = 192


def literal(path, name, *indices):
    """Read one public template constant without importing any launch machinery."""
    for node in ast.parse((ROOT / path).read_text(encoding="utf-8-sig")).body:
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == name
                                               for t in node.targets):
            value = node.value
            for index in indices:
                value = value.elts[index]
            return ast.literal_eval(value)
    raise ValueError("missing template constant " + name)


def seeds(repeat, identity):
    topic, sample = identity
    start = 42 + 2 * topic + sample + (repeat - 1) * 10007
    return tuple((start + j * 1000003) % (2 ** 31) for j in range(2))


def order(k, rotate):
    """Only the input list. Submission, reception and engine order are separate observations."""
    offset = k % 4
    rows = []
    for half, i in product(range(2), range(4)):
        topic = (i + offset) % 4
        sample = (topic + offset // 2 + half) % 2
        wait = WAIT[(topic + offset) % 4][sample] if rotate else 250
        rows.append((topic, sample, wait))
    return rows


def price(appended):
    require(type(appended) is int and 0 <= appended <= 1280, "context length")
    return (767 + appended + 15) // 16


def seam(first, observation, eos):
    require(len(first) == 64 and observation and observation[0] == eos, "EOS envelope")
    cut = int(first[-1] == eos)
    extra = observation[cut:]
    return extra, price(len(extra))


def prefix(a, b):
    return next((j for j, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))


def geometry(prompts, long_tool=False):
    require(set(prompts) == set(IDS) and all(len(p) == 512 for p in prompts.values()), "identities")
    same, different = [], []
    for a, b in combinations(IDS, 2):
        n = prefix(prompts[a], prompts[b])
        (same if a[0] == b[0] else different).append(n)
    if long_tool:
        require(same == [512] * 4 and max(different) < 512, "duplicate-input control")
    else:
        require(same == [480] * 4 and len(different) == 24 and min(different) >= 16
                and max(different) == 26, "cross-topic sharing")
    return dict(within=same, cross=different)


def contract(prompts, tools, issued, repeat, initial, eos, long_tool=False):
    """Validate only the locked workload. The engine trace must separately verify safety."""
    geom = geometry(prompts, long_tool)
    require(set(tools) == set(IDS) and len(issued) == len(initial) == 8, "missing identity")
    ids = [(g, s) for g, s, _ in initial]
    require(sorted(ids) == sorted(IDS) and [r["id"] for r in issued] == ids, "initial order")
    require(all(tools[g, 0] == tools[g, 1] for g in range(4)), "tool per topic")
    actual, digests = [], []
    for row, (g, s, wait) in zip(issued, initial):
        i = g, s
        first, second = row["first"], row["second"]
        observation = tools[i]
        require(len(second) == 192 and row["budgets"] == (64, 192) and
                row["seed"] == seeds(repeat, i) and row["wait_ms"] == wait and
                row["prompt"] == prompts[i] and row["tool"] == observation, "fixed work changed")
        extra, quoted = seam(first, observation, eos)
        require(row["followup"] == prompts[i] + first + extra and
                row["full_blocks"] == (36, quoted), "actual concatenation or charge")
        actual.append(dict(identity=i, raw=len(observation), appended=len(extra), blocks=quoted))
        digests.append([fingerprint(first), fingerprint(second)])
    require(len({s for r in issued for s in r["seed"]}) == 16, "duplicate seed")
    return dict(geometry=geom, calls=2 * len(issued), output=sum(
        len(r["first"]) + len(r["second"]) for r in issued), actual=actual,
        generated_sha256=fingerprint(digests))


def simulation(k=0, long_tool=False):
    """Fictitious token numbers. Never interpret these as model IDs or measurements."""
    initial = ([(g, s, 250) for s in range(2) for g in range(4)] if long_tool else order(k, True))
    repeat = REPEAT["aa" if long_tool else "dev"] + k
    prompts, tools, issued = {}, {}, []
    for g, s, wait in initial:
        i = g, s
        prompts[i] = [3] * 26 + [4 + g] * 454 + [12 + (0 if long_tool else s)] * 32
        tools[i] = [99] + [30 + g] * 33
        first = [8] * 63 + [99 if s else 8]
        issued.append(dict(id=i, prompt=prompts[i], seed=seeds(repeat, i), wait_ms=wait,
                           budgets=(64, 192), first=first, second=[41] * 192, tool=tools[i],
                           followup=prompts[i] + first + tools[i][s:], full_blocks=(36, 51 - s)))
    return prompts, tools, issued, repeat, initial, 99, long_tool


def normalize(text):
    return " ".join(text.lower().split())


def candidate_reason(row, old_keys, old_texts, fits):
    """Pure predicate for a future review. No database, reader, tokenization or selection."""
    rev, split, line, text, answer = row
    require(rev == REVISION and split == "test" and type(line) is int and line > 0, "source")
    if line < 488 or row[:3] in old_keys:
        return "reserved"
    if normalize(text) in old_texts:
        return "duplicate"
    try:
        calc = _calculator(answer)
    except ValueError as exc:
        if str(exc) not in {"No annotated calculator step", "Unsupported arithmetic",
                            "Annotation and computed intermediate result differ"}:
            raise
        return "calculator"
    reference = answer.strip().splitlines()[-1]
    match = re.fullmatch(r"#### (\d+)", reference)
    if not match or int(match[1]) == int(calc.split()[-1]):
        return "reference"
    require(type(fits) is bool, "unverified geometry")
    return "eligible" if fits else "geometry"


def fixture_screen():
    """Row numbers and labels below are invented. A rejected row preserves its partial group."""
    src = "data/round3/fetch_gsm8k.py"
    require(literal(src, "REV") == REVISION and literal(src, "FILES", 1, -1) == SOURCE,
            "revision contract")
    base = (REVISION, "test")
    old = {base + (495,)}
    texts = {"fixture old"}
    good = "fixture <<2*3=6>>\n#### 7"
    dummy = [(487, "zero", good, True), (488, "Fixture  OLD", good, True),
             (489, "fixture x", good, True), (490, "fixture y", good, False),
             (491, "fixture X", good, True), (492, "fixture w", good, True),
             (493, "fixture z", "fixture <<2*3=6>>\n#### 6", True),
             (494, "fixture a", "fixture <<2+3=6>>\n#### 7", True),
             (495, "fixture b", good, True), (496, "fixture c", good, True),
             (497, "fixture d", good, True)]
    group, reasons = [], []
    for line, name, answer, fits in dummy:
        reason = candidate_reason(base + (line, name, answer), old, texts, fits)
        reasons.append(reason)
        if reason == "eligible":
            group.append(name)
            texts.add(normalize(name))
    require(group == ["fixture x", "fixture w", "fixture c", "fixture d"], "group rollback")
    require(reasons == ["reserved", "duplicate", "eligible", "geometry", "duplicate", "eligible",
                        "reference", "calculator", "reserved", "eligible", "eligible"], "rejections")
    return dict(revision=REVISION, sha256=SOURCE, split="test", start_line_one_based=488,
                needed_groups=16, per_group=4, real_source_opened=False,
                real_questions_screened=0, selected=None, synthetic_reasons=reasons)


def bounds(flags):
    """A ternary value per expected response. Unknown stays in the denominator."""
    require(len(flags) == 32 and all(v is None or type(v) is bool for v in flags),
            "32 identities required")
    pairs = list(zip(flags[::2], flags[1::2]))

    def panel(events):
        lo = sum(v is True for v in events)
        unknown = events.count(None)
        return dict(total=len(events), known=len(events) - unknown, missing=unknown,
                    yes=lo, no=len(events) - lo - unknown, range=[lo, lo + unknown])

    some = [True if True in p else None if None in p else False for p in pairs]
    both = [False if False in p else None if None in p else True for p in pairs]
    return dict(identities=panel(flags), at_least_one=panel(some), both=panel(both))


def answer(text, tokens, reference):
    if text is None:
        require(tokens is None, "partial answer")
        return None
    require(type(tokens) is int and 0 < tokens <= CAP, "answer length")
    verdict = judge(text, reference)
    parsed = verdict != "format"
    return dict(verdict=verdict, reward=reward(text, reference), capped=tokens == CAP,
                final_line=parsed, single_line=parsed and len(text.strip().splitlines()) == 1,
                usable=parsed and tokens < CAP)


def adjudicate(a, b):
    if a is None or b is None:
        return "missing"
    require({a, b} <= {"correct", "wrong", "ambiguous"}, "annotation label")
    return a if a == b and a != "ambiguous" else "uncertain"


def turns(first, second):
    require(len(first) == len(second) == 32, "paired denominator")
    result = Counter()
    for a, b in zip(first, second):
        require({a, b} <= {"correct", "wrong", "uncertain", "missing"}, "unknown status")
        if "missing" in (a, b):
            result["missing"] += 1
            continue
        result["complete"] += 1
        result["uncertain_any"] += "uncertain" in (a, b)
        if a == b == "uncertain":
            result["neither"] += 1
        elif "uncertain" in (a, b):
            result["first_only" if b == "uncertain" else "second_only"] += 1
        else:
            result["both"] += 1
    return dict(result, total=32)


def template_fixture():
    """Old wording and a word/newline stand-in for tokenization. No model inputs opened."""
    eight, nine = "rollout_bench/feedback8.py", "rollout_bench/feedback9.py"
    old, one = literal(eight, "FORMAT"), literal(nine, "LINE")
    require(one == "Output only #### <number> on one line. Replace <number> with your numeric answer.",
            "single-line instruction")
    require(all(s.count("####") == 1 for s in (old, one)), "number marker")
    require(tuple("".join(map(str, x)) for x in literal(nine, "ORDERS")) == P4_ORDER, "P4 order")
    require(all(len(set(col)) == 4 for col in zip(*P4_ORDER)), "P4 positions")
    require(Counter(t for row in P4_ORDER for t in zip(row, row[1:])) ==
            Counter(permutations("0123", 2)), "P4 carryover")
    bg = literal(eight, "BACKGROUND")
    header, solve = literal(nine, "HEADER"), literal(nine, "SOLVE")
    suffix = literal(eight, "SUFFIX")
    messages = {key: text + suffix for key, text in _STATUS.items()}
    require(all(one not in s for s in messages.values()), "reapplied intervention")

    def count(text):
        return len(re.findall(r"[^\s]+|\n", text))

    schedules, all_seeds = [], set()
    for i in range(16):
        body = f"Fixture {i} has no real task.\n"
        sentences = [bg[(i + j) % len(bg)] + "\n" for j in range(31 + i % 4)]
        cells = []
        for cell in range(4):
            back = cell < 2
            pieces = ["<user>\n", header if back else "", "".join(sentences) if back else "",
                      ("\n\n" if back else "") + solve, body, one if cell % 2 else old, "\n<assistant>"]
            lengths = list(map(count, pieces))
            pad = 512 - sum(lengths) if back else 0
            total = sum(lengths) + pad
            require(pad >= 0 and (total == 512 if back else total < 512 and lengths[1:3] == [0, 0]),
                    "synthetic P4 alignment")
            require(total + 384 + max(map(count, messages.values())) <= 2048, "synthetic P4 context")
            cells.append(dict(pieces=lengths, alignment=pad, input=total))
        require(cells[1]["alignment"] - cells[0]["alignment"] ==
                cells[2]["input"] - cells[3]["input"], "instruction length")
        pair = [seeds(REPEAT["p4"] + i // 4, (i % 4, s)) for s in range(2)]
        all_seeds.update(pair)
        schedules.append(dict(fixture=i, paired_seeds=pair, cells=cells))
    require(len(all_seeds) == 32, "P4 identities")
    return dict(source="old instruction strings, simulated segmentation and tasks",
                native_tokenizer_verified=False, order=P4_ORDER, first_answers_planned=128,
                calls_planned=256, caps=[192, 192], wait_ms=80, real_calls=0,
                wording_sha256=fingerprint([old, one, messages]), synthetic_lengths=schedules)


def denominator_fixture():
    examples = [("23", 3), ("#### 23", 5), ("#### 2", 4), ("work\n#### 23", 8),
                ("#### 23\nextra", 7), ("#### 23", 192), (None, None)]
    marks = [answer(text, n, "23") for text, n in examples]
    require([x and x["usable"] for x in marks] == [False, True, True, True, False, False, None]
            and not marks[3]["single_line"] and marks[5]["final_line"], "P4 parsing")
    outcomes = {}
    for a, b in product((False, True, None), repeat=2):
        result = bounds([a, b] * 16)
        completed = list(product(*[(True, False) if v is None else (v,) for v in (a, b)]))
        for name, fn in (("at_least_one", any), ("both", all), ("identities", sum)):
            counts = [16 * fn(pair) for pair in completed]
            require(result[name]["range"] == [min(counts), max(counts)], "unknown bounds")
        outcomes[f"{a}/{b}"] = result
    a = ["correct", "wrong", "uncertain", "missing"] * 8
    b = ["wrong", "uncertain", "wrong", "correct"] * 8
    require(adjudicate("wrong", "correct") == "uncertain", "reader disagreement")
    return dict(synthetic=True, examples=marks, ternary_truth_table=outcomes, transitions=turns(a, b))


def audit():
    require(WAIT == literal("rollout_bench/matrix8.py", "WAIT"), "rotation drift")
    rotations = []
    for k in range(4):
        f, r = order(k, False), order(k, True)
        require([(g, s) for g, s, _ in f] == [(g, s) for g, s, _ in r], "identity rotation")
        require([w for _, _, w in f] == [250] * 8 and
                sorted(w for _, _, w in r) == [0, 0, 250, 250, 250, 250, 500, 500] and
                all((w == 250) == (k in (1, 2)) for _, _, w in r[:4]), "wait class")
        result = contract(*simulation(k))
        require((result["calls"], result["output"]) == (16, 2048), "fixed load")
        rotations.append(dict(k=k, rotated=r, fixed=f, mock=result))
    edge = []
    for n, blocks in zip((17, 18, 33, 34, 49, 50), (49, 50, 50, 51, 51, 52)):
        require(price(n) == blocks, "price transition")
        for cut in (0, 1):
            extra, q = seam([7] * 63 + [99 if cut else 7], [99] + [3] * (n - 1), 99)
            require(len(extra) == n - cut and q == price(n - cut), "terminal duplicate")
            edge.append(dict(raw=n, duplicate=cut, L=len(extra), charge=q))
    return dict(scope="design_and_synthetic_fixtures", fixed=dict(
        model="Qwen2.5-0.5B-Instruct", engine="vLLM 0.12.0 V1 synchronous", usable_blocks=148,
        block=16, context=2048, step_tokens=2048, client=8, engine_limit=16, temperature=0.8,
        top_p=0.95, base_seed=42, repeat_start=REPEAT, first_price=36, caps=[64, 192],
        rotations=rotations, eos=edge, long_tool=contract(*simulation(long_tool=True))),
        eligibility=fixture_screen(), p4=template_fixture(), denominators=denominator_fixture())
