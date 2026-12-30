"""R9 P4. Seen questions, four paired first prompts and a sealed reading order.

Generate inputs with inputs(tok). The analysis steps are first, seal, last, report.
Only the two public passage tables go to readers. A seal verifies content and
dependency order. It cannot verify isolation of the readers or their identities.
"""
from __future__ import annotations

import csv
import hashlib
import io
import json
from collections import Counter
from copy import deepcopy
from datetime import datetime, timezone
from itertools import permutations
from pathlib import Path

from . import feedback8 as previous
from .archive5 import add, table
from .feedback import _STATUS, judge
from .round3_audit import require
from .round3_data import _chat, _encode, reward
from .study3 import ROOT, digest, load, packed

START = 950
ORDERS = ((0, 1, 3, 2), (1, 2, 0, 3), (2, 3, 1, 0), (3, 0, 2, 1))
LINE = "Output only #### <number> on one line. Replace <number> with your numeric answer."
FORMAT = previous.FORMAT
HEADER = "Background passage for reading only.\n"
SOLVE = "Solve the following math problem.\n"
R8 = ROOT / "experiments" / "round8" / "frozen"
P4 = ROOT / "experiments" / "round9" / "feedback"


def orders():
    require(all(sorted(col) == list(range(4)) for col in zip(*ORDERS)) and
            Counter((i, j) for row in ORDERS for i, j in zip(row, row[1:])) ==
            Counter(permutations(range(4), 2)), "P4 position or carryover imbalance")
    return [[f"p9_n{k+1}_{cell}" for cell in row] for k, row in enumerate(ORDERS)]


def cases():
    questions = previous._questions()["new"]
    base = previous.catalog7()["verify"]
    specs = {}
    for j, names in enumerate(orders()):
        for pos, name in enumerate(names):
            cell = int(name[-1])
            specs[name] = dict(deepcopy(base), name=name, description=name,
                               questions7=deepcopy(questions[4*j:4*j+4]),
                               prompt_tokens=512 if cell < 2 else 0,
                               cell9=cell, repeat9=START+j, position9=pos,
                               background9=cell < 2, single9=bool(cell % 2))
    return specs


def markers(text, reference):
    """Keep the original final-line verifier, expose one-line compliance separately."""
    verdict = judge(text, reference)
    parsed = verdict != "format"
    return dict(parsed=parsed, single_line=parsed and len(text.strip().splitlines()) == 1,
                correct=verdict == "correct", incorrect=verdict == "incorrect")


def grammar():
    examples = []
    for text, verdict, single in (("23", "format", False), ("#### 23", "correct", True),
                                  ("#### 2", "incorrect", True),
                                  ("I found it.\n#### 23", "correct", False),
                                  ("#### 23\nMore", "format", False),
                                  ("#### ", "format", False), ("", "format", False)):
        fields = markers(text, "23")
        require(judge(text, "23") == verdict and fields["single_line"] == single and
                fields["parsed"] == (verdict != "format") and
                fields["correct"] == reward(text, "23"), "verifier changed")
        examples.append(dict(text=text, reference="23", verdict=verdict, **fields))
    return examples


def _old():
    lock = json.loads((R8/"lock.json").read_bytes())
    require(hashlib.sha256((R8/"qwen.json.gz").read_bytes()).hexdigest() ==
            lock["files"]["qwen.json.gz"], "R8 input lock")
    return load(R8/"qwen.json.gz")


def _render(tok, question, indices, cell):
    """Preserve the R8 newline token alignment of complete background sentences.

    The native text decodes identically. Retokenizing a run of newlines in
    one pass may merge tokens. It never defines the actual length contract.
    """
    marker = "question-body-placeholder"
    before, after = _chat(tok, [("user", marker)]).split(marker)
    instruction = LINE if cell % 2 else FORMAT
    bg = cell < 2
    sentences = [previous.BACKGROUND[i]+"\n" for i in indices] if bg else []
    header = HEADER if bg else ""
    lead = ("\n\n" if bg else "") + SOLVE
    body = question + "\n"
    parts = dict(system_roles=[before], background_intro=[header], background=sentences,
                 solve=[lead], question=[body], instruction=[instruction], generation=[after])
    enc = {k: [i for s in strings for i in _encode(tok, s)] for k, strings in parts.items()}
    require(enc["system_roles"] + enc["background_intro"] == _encode(tok, before + header) and
            enc["solve"] + enc["question"] + enc["instruction"] + enc["generation"] ==
            _encode(tok, lead + body + instruction + after), "role or question boundary drift")
    padding = 512-sum(map(len, enc.values())) if bg else 0
    newline = _encode(tok, "\n")
    require(len(newline) == 1 and padding >= 0, "R8 background or instruction cannot fit")
    prefix = enc["system_roles"] + enc["background_intro"] + enc["background"]
    suffix = enc["solve"] + enc["question"] + enc["instruction"] + enc["generation"]
    ids = prefix + newline*padding + suffix
    content = header + "".join(sentences) + "\n"*padding + lead + body + instruction
    full = _chat(tok, [("user", content)])
    native = _encode(tok, full)
    require(full == before+content+after == tok.decode(ids, skip_special_tokens=False) and
            list(tok.apply_chat_template([dict(role="user", content=content)], tokenize=True,
                                         add_generation_prompt=True)) == native and
            ((len(ids) == 512 and bool(sentences)) if bg else
             (native == ids and len(ids) < 512 and HEADER not in full)) and
            content.count("####") == 1 and previous.STEP not in content,
            "native chat, alignment, length or instruction mismatch")
    audit = dict(sentence_indices=indices if bg else [], sentences=len(sentences),
                 alignment=padding, lengths={k: len(v) for k, v in enc.items()},
                 actual=len(ids), native=len(native), actual_minus_native=len(ids)-len(native),
                 same_ids=ids == native, same_text=True, actual_digest=digest(ids),
                 native_digest=digest(native), generation_start=len(ids),
                 native_generation_start=len(native), text_digest=digest(full))
    return ids, audit


def _plans(case, tok, context, seed, archive):
    """Check the old prompt, reserve the longest real follow-up and lock each identity."""
    cell = case["cell9"]
    branch = case["repeat9"] - START
    base = archive[f"p8_n{branch+1}_0"]
    reply = previous._messages(tok)
    message = {k: reply[k] for k in ("observations", "feedback_options", "feedback_text8")}
    rows = []
    for group, q in enumerate(case["questions7"]):
        prior = [p for p in base if p["question_id"] == q["id"]]
        require(len(prior) == 2 and prior[0]["prompt_ids"] == prior[1]["prompt_ids"] and
                all(p["feedback_options"] == message["feedback_options"] and
                    p["feedback_text8"] == message["feedback_text8"] and
                    p["reference"] == q["reference"] for p in prior), "R8 prompt or feedback drift")
        indices = prior[0]["background8"]
        ids, audit = _render(tok, q["question"], indices, cell)
        if cell == 0:
            require(ids == prior[0]["prompt_ids"] and
                    audit["alignment"] == prior[0]["alignment_tokens"], "R8 FORMAT drift")
        audit["context_bound"] = len(ids) + 384 + len(message["observations"][0])
        require(audit["context_bound"] <= context, "P4 context exceeded")
        for sample in range(2):
            gid = f"g{group:04d}"
            rows.append(dict(id=gid+f"-s{sample:03d}", group_id=gid, sample_id=sample,
                             question_id=q["id"], source="round9/seen8",
                             source_line=int(q["id"][1:]), reference=q["reference"],
                             calculator=None, seed=seed+group*2+sample, budgets=[192, 192],
                             arrival_ms=0, wait_ms=80, demonstration_lines=[],
                             prompt_ids=ids.copy(), background8=audit["sentence_indices"].copy(),
                             alignment_tokens=audit["alignment"], geometry9=deepcopy(audit),
                             **deepcopy(message)))
    return sorted(rows, key=lambda p: (p["sample_id"], p["group_id"]))


def plan(case, tokenizer, context=2048, seed=42):
    require(cases().get(case["name"]) == case and seed == 42, "P4 case or seed")
    return _plans(case, tokenizer, context, seed, _old())


def _lengths(case, rows):
    lengths = {}
    require(len(rows) == 8 and case["output_tokens"] == [192, 192] and
            case["tool_wait_ms"] == 80 and not case["fixed"], "P4 window")
    for i, row in enumerate(rows):
        group, sample = i % 4, i // 4
        q = case["questions7"][group]
        geom = row["geometry9"]
        n = len(row["prompt_ids"])
        bg = case["background9"]
        require(row["id"] == f"g{group:04d}-s{sample:03d}" and row["sample_id"] == sample and
                row["group_id"] == f"g{group:04d}" and row["question_id"] == q["id"] and
                row["reference"] == q["reference"] and row["seed"] == 42+group*2+sample and
                row["budgets"] == [192, 192] and row["wait_ms"] == 80 and not row["arrival_ms"]
                and row["demonstration_lines"] == [] and geom["actual_digest"] ==
                digest(row["prompt_ids"]) and n == geom["actual"] == geom["generation_start"]
                == sum(geom["lengths"].values()) + geom["alignment"] and
                geom["alignment"] == row["alignment_tokens"] and
                row["background8"] == geom["sentence_indices"] and
                geom["sentences"] == len(row["background8"]) and
                ((n == 512 and geom["sentences"] > 0) if bg else
                 (n < 512 and n == geom["native"] and geom["same_ids"] and
                  not geom["sentences"] and not geom["alignment"])) and
                n+384+max(map(len, row["feedback_options"].values())) ==
                geom["context_bound"] <= 2048, "P4 identity length or budget drift")
        require(row["prompt_ids"] == rows[group]["prompt_ids"], "sample prompt mismatch")
        lengths[row["id"]] = n
    return lengths


def inputs(tok):
    specs, plans, geo = cases(), {}, {}
    old = _old()
    examples = grammar()
    for name, case in specs.items():
        rows = _plans(case, tok, 2048, 42, old)
        plans[name] = rows
        geo[name] = dict(lengths=_lengths(case, rows), grammar=examples,
                         questions={p["question_id"]: deepcopy(p["geometry9"]) for p in rows[:4]})
    for quartet in orders():
        for i in range(8):
            a, b, c, d = [plans[name][i] for name in sorted(quartet)]
            require(a["background8"] == b["background8"] and not c["background8"] and
                    not d["background8"] and len({(p["question_id"], p["sample_id"], p["seed"])
                                                 for p in (a, b, c, d)}) == 1 and
                    len({tuple(p["prompt_ids"]) for p in (a, b, c, d)}) == 4,
                    "P4 paired question, content or seed drift")
            delta = b["alignment_tokens"] - a["alignment_tokens"]
            require(delta == len(c["prompt_ids"]) - len(d["prompt_ids"]), "P4 instruction delta")
            for name in quartet:
                geo[name]["questions"][a["question_id"]]["line_minus_format_padding"] = delta
    return specs, plans, geo


def _collect(raws, plans, first_rows=None):
    """Read one turn only. First-only captures suffice for the initial seal."""
    specs = cases()
    windows = list(raws)
    require([w["case"] for w in windows] == list(specs), "P4 launch or window order")
    turn = 1 if first_rows is None else 2
    seen = {} if turn == 1 else {r["identity"]: r for r in first_rows}
    entries = []
    for raw in windows:
        name = raw["case"]
        case, items = specs[name], plans[name]
        rep, cell = case["repeat9"], case["cell9"]
        require(raw["role"] == "test" and raw["strategy"] in ("A0", "affinity") and
                raw["job"] == f"p4-{rep-START:02d}" and raw["repeat"] == rep and
                raw["window"] == f"{rep}-{name}-"+raw["strategy"] and
                raw["plan_hash"] == digest(items), "P4 service, client or plan changed")
        lengths = _lengths(case, items)
        calls, replies = previous._calls(raw, turn, set(lengths))
        for p in items:
            tr, sample = p["id"], p["sample_id"]
            r, a = calls[tr], replies[tr]
            q = case["questions7"][int(p["group_id"][1:])]
            ident = f"{q['id']}-{cell}-{sample}"
            seed = (p["seed"]+(rep-1)*10007+(turn-1)*1000003) % 2**31
            require(r["group"] == p["group_id"] and r["sample"] == sample, "P4 group mismatch")
            if turn == 1:
                prompt = p["prompt_ids"]
                status = r["feedback"]
                require(r["history_tokens"] == 0 and r["first_text"] == a["text"] and
                        r["first_hash"] == digest(a["output_ids"]) and status == r["verdict"] and
                        status in _STATUS and a["observation"] == p["feedback_options"][status] and
                        p["feedback_text8"][status] == _STATUS[status]+previous.SUFFIX,
                        "changed or undelivered first feedback")
                extra = dict(output_ids=a["output_ids"], second_seed=(seed+1000003) % 2**31,
                             feedback=status, message=p["feedback_text8"][status],
                             observation=a["observation"])
            else:
                prior = seen[ident]
                prompt = previous._suffix(p, prior["output_ids"], status=prior["feedback"])
                require(prior["window"] == raw["window"] and prior["second_seed"] == seed and
                        r["history_tokens"] == lengths[tr] + prior["tokens"] and
                        "observation" not in a and len(prompt)+192 <= 2048,
                        "P4 changed continuation")
                extra = dict(history=r["history_tokens"], appended=len(prompt)-r["history_tokens"])
            observed = previous._observed(r, a, q["reference"], seed, prompt)
            entries.append(dict(identity=ident, question_id=q["id"], question=q["question"],
                                reference=q["reference"], sample=sample, cell=cell,
                                background=case["background9"], line=case["single9"],
                                position=case["position9"], job=raw["job"], window=raw["window"],
                                repeat=rep, case=name, trajectory=tr, plan_hash=raw["plan_hash"],
                                _text=a["text"], **observed, **extra,
                                **markers(a["text"], q["reference"])))
    require(len({r["identity"] for r in entries}) == len(entries) == 128 and
            len({r["seed"] for r in entries}) == 32 and
            len({(r["seed"], r["question_id"], r["sample"]) for r in entries}) == 32,
            "P4 pairing or seed")
    public, keys = previous._blind(entries)
    # A second answer already read as a first answer for this question reuses
    # both labels. Identical text on a different question is a different passage.
    first_index = {r["passage"]: r["index"] for r in seen.values()}
    repeated = {r["index"] for r in keys if r["passage"] in first_index}
    fresh = [r for r in public if r["index"] not in repeated]
    numbers = {r["index"]: i for i, r in enumerate(fresh, 1)}
    for r in keys:
        if r["passage"] in first_index:
            r.update(reader_stage="first", index=first_index[r["passage"]])
        else:
            r.update(reader_stage="first" if turn == 1 else "last", index=numbers[r["index"]])
    return [dict(r, index=numbers[r["index"]]) for r in fresh], keys


def _read(path):
    return json.loads(path.read_bytes())


def _time(value):
    t = datetime.fromisoformat(value.replace("Z", "+00:00"))
    require(t.tzinfo is not None and t.utcoffset() is not None, "P4 timezone required")
    return t


def _stamp(path, obj, check, after=()):
    """Append a UTC creation time once. Future checks reconstruct everything else."""
    when = _read(path)["at"] if path.exists() else datetime.now(timezone.utc).isoformat()
    require(all(_time(t) <= _time(when) for t in after), "P4 reading order")
    body = previous._seal(dict(obj, at=when))
    add(path, packed(body)+b"\n", check)
    return body


def _receipt(receipt):
    require(receipt["stage"] == "p4" and receipt["safe"] is True and
            receipt["calls"] == 256 and receipt["tests"] == 16, "P4 capture not admitted")
    return digest(receipt)


def _publish(folder, stage, public, keys, parent, check):
    """Bind the exact public and private files, including the delivered messages."""
    sealfile = folder/(stage+"-seal.json")
    if not sealfile.exists():
        require(not any((folder/f"{stage}-{reader}.csv").exists() for reader in ("A", "B")),
                "P4 labels predate blind release")
    require(all(set(p) == {"index", "question", "reference", "text"} for p in public),
            "blind output contains hidden fields")
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=["index", "question", "reference", "text"],
                            lineterminator="\n")
    writer.writeheader()
    writer.writerows(public)
    payloads = {"public.json": packed(public)+b"\n", "key.json": packed(keys)+b"\n",
                "public.csv": stream.getvalue().encode("utf-8-sig")}
    for name, data in payloads.items():
        add(folder/(stage+"-"+name), data, check)
    obj = dict(stage=stage, identities=len(keys), public=len(public), passages=digest(public),
               key=digest(keys), files={k: hashlib.sha256(v).hexdigest() for k, v in payloads.items()},
               requires=parent)
    return _stamp(sealfile, obj, check, [parent["eligible_at"]] if stage == "last" else [])


def first(raws, plans, folder, receipt, *, check=False):
    """Release first-public and keep first-key private. No second text is inspected."""
    folder = Path(folder)
    parent = dict(acquisition=_receipt(receipt))
    public, keys = _collect(raws, plans)
    return _publish(folder, "first", public, keys, parent, check)


def _labels(folder, stage, sources, prior=None):
    header = _read(folder/(stage+"-seal.json"))
    public = _read(folder/(stage+"-public.json"))
    keys = _read(folder/(stage+"-key.json"))
    _publish(folder, stage, public, keys, header["requires"], True)
    require(len(sources) == 2 and all(set(s) == {"source", "at"} and
            _time(s["at"]) >= _time(header["at"]).replace(microsecond=0) for s in sources),
            "P4 reader provenance or time")
    tables, hashes = [], {}
    for reader in ("A", "B"):
        data = (folder/f"{stage}-{reader}.csv").read_bytes()
        rows = csv.DictReader(io.StringIO(data.decode("utf-8-sig"), newline=""))
        require(rows.fieldnames == ["index", "label", "note"], "P4 label schema")
        values = list(rows)
        require(all(set(r) == {"index", "label", "note"} for r in values), "P4 label fields")
        tables.append(values)
        hashes[reader] = hashlib.sha256(data).hexdigest()
    fresh = [r for r in keys if r["reader_stage"] == stage]
    readings = previous._readings(public, fresh, *tables, [s["source"] for s in sources])
    if stage == "last":
        require(header["requires"]["eligibility"] == prior["seal"], "changed P4 parent")
        by_passage = {r["passage"]: r for r in prior["rows"]}
        for k in keys:
            if k["reader_stage"] == "first":
                prev = by_passage[k["passage"]]
                require(all(k[v] == prev[v] for v in ("index", "question_id", "question",
                        "reference", "text_hash", "strict")), "P4 repeated text mismatch")
                fields = ("label_a", "label_b", "note_a", "note_b", "label", "disagreement")
                readings.append(dict(k, **{v: prev[v] for v in fields}))
    require(len({r["identity"] for r in readings}) == len(readings) == 128,
            "P4 double reading incomplete")
    return sorted(readings, key=lambda v: v["identity"]), header, hashes


def seal(folder, sources, *, check=False):
    """Seal two first readings and descriptive eligibility. No fresh questions or replay."""
    folder = Path(folder)
    rows, first_seal, labels = _labels(folder, "first", sources)
    for r in rows:
        r["below_cap_parsed"] = bool(r["parsed"] and not r["at_cap"])
        r["numeric_opportunity"] = bool(r["below_cap_parsed"] and r["label"] == "wrong"
                                        and r["feedback"] == "incorrect")
    body = dict(first=first_seal["seal"], public=first_seal["passages"], mapping=first_seal["key"],
                acquisition=first_seal["requires"]["acquisition"], labels=labels, sources=sources,
                rows=rows, seen_questions=16, new_questions=0, replay=False,
                opportunities=sum(r["numeric_opportunity"] for r in rows),
                eligible=[], rationale="seen_development_questions_only")
    return _stamp(folder/"eligibility.json", body, check,
                  [first_seal["at"], *(s["at"] for s in sources)])


def _eligibility(folder):
    return seal(folder, _read(folder/"eligibility.json")["sources"], check=True)


def last(raws, plans, folder, receipt, *, check=False):
    """Validate every first dependency before constructing the second anonymous release."""
    folder = Path(folder)
    permit = _eligibility(folder)
    captures = list(raws)
    origin = first(captures, plans, folder, receipt, check=True)
    require(permit["first"] == origin["seal"], "P4 acquisition or first answers changed")
    parent = dict(acquisition=_receipt(receipt), first=origin["seal"], public=permit["public"],
                  mapping=permit["mapping"], labels=permit["labels"], eligibility=permit["seal"],
                  eligible_at=permit["at"])
    public, keys = _collect(captures, plans, permit["rows"])
    return _publish(folder, "last", public, keys, parent, check)


def _pair(a, b):
    common = ("identity", "question_id", "sample", "cell", "background", "line", "position",
              "job", "window", "feedback", "message", "numeric_opportunity")
    row = {k: a[k] for k in common}
    require(a["identity"] == b["identity"] and a["second_seed"] == b["seed"] and
            a["window"] == b["window"], "P4 pair mismatch")
    fields = ("reader_stage", "index", "tokens", "input_tokens", "reason", "at_cap", "stop_at_cap",
              "strict", "parsed", "single_line", "correct", "incorrect", "seed", "reward",
              "label", "label_a", "label_b", "disagreement", "passage", "input_hash",
              "text_hash", "output_hash")
    for prefix, r in (("first_", a), ("last_", b)):
        row.update({prefix+k: r[k] for k in fields})
        row[prefix+"usable"] = bool(r["parsed"] and not r["at_cap"])
        row[prefix+"below_cap"] = not r["at_cap"]
    delta = b["reward"]-a["reward"]
    kind = ("loss" if delta < 0 else "no_gain" if delta == 0 else
            "uncertain" if b["label"] != "correct" else
            "format" if a["label"] == "correct" and a["strict"] == "format" else
            "semantic" if a["label"] == "wrong" else "uncertain")
    return dict(row, history=b["history"], appended=b["appended"], gain=delta, change=kind,
                semantic_pair=a["label"]+"_to_"+b["label"],
                strict_pair=a["strict"]+"_to_"+b["strict"],
                text_pair=digest([a["passage"], b["passage"]]))


def _counts(rows):
    """Always count assigned identities, even repeated texts and stop-at-cap outputs."""
    n = len(rows)
    by_question = sorted({r["question_id"] for r in rows})
    result = dict(trajectories=n, questions=len(by_question),
                  unique_question_pairs=len({r["text_pair"] for r in rows}),
                  numeric_opportunities=sum(r["numeric_opportunity"] for r in rows),
                  gained=sum(r["gain"] > 0 for r in rows), lost=sum(r["gain"] < 0 for r in rows),
                  reward_change=sum(r["gain"] for r in rows),
                  both_known=sum("ambiguous" not in r["semantic_pair"] for r in rows))
    for s in _STATUS:
        result["feedback_"+s] = sum(r["feedback"] == s for r in rows)
    for s in ("format", "semantic", "uncertain"):
        result["gain_"+s] = sum(r["change"] == s for r in rows)
    for round_name in ("first", "last"):
        k = round_name+"_"
        for metric in ("tokens", "input_tokens", "at_cap", "stop_at_cap", "below_cap", "parsed",
                       "single_line", "usable", "correct", "incorrect", "reward", "disagreement"):
            result[k+metric] = sum(r[k+metric] for r in rows)
        result[k+"usable_rate"] = result[k+"usable"]/n
        result[k+"unique_texts"] = len({r[k+"text_hash"] for r in rows})
        result[k+"unique_passages"] = len({r[k+"passage"] for r in rows})
        for v in ("stop", "length"):
            result[k+v] = sum(r[k+"reason"] == v for r in rows)
        for v in sorted(previous.LABELS):
            result[k+"semantic_"+v] = sum(r[k+"label"] == v for r in rows)
        for v in ("correct", "incorrect", "single_line"):
            result[k+"below_cap_"+v] = sum(r[k+v] and r[k+"below_cap"] for r in rows)
    for a in sorted(previous.LABELS):
        for b in sorted(previous.LABELS):
            name = a+"_to_"+b
            result[name] = sum(r["semantic_pair"] == name for r in rows)
    return result


def _summary(permit, readings):
    rows = [_pair(a, b) for a, b in zip(permit["rows"], readings, strict=True)]
    questions = sorted({r["question_id"] for r in rows})
    require(len(questions) == 16, "seen question count")
    groups, conditions, pairwise = [], [], []
    for cell in range(4):
        assigned = [r for r in rows if r["cell"] == cell]
        require(len(assigned) == 32, "P4 assigned denominator")
        for q in questions:
            pair = [r for r in assigned if r["question_id"] == q]
            require(len(pair) == 2 and {r["sample"] for r in pair} == {0, 1}, "P4 samples")
            group = dict(cell=cell, question_id=q, **_counts(pair))
            for t in ("first", "last"):
                group[t+"_at_least_one"] = int(group[t+"_usable"] >= 1)
                group[t+"_both"] = int(group[t+"_usable"] == 2)
            groups.append(group)
        c = dict(cell=cell, background=cell < 2, line=bool(cell % 2), **_counts(assigned))
        for t in ("first", "last"):
            for quantifier in ("at_least_one", "both"):
                k = t+"_"+quantifier
                c[k] = sum(g[k] for g in groups if g["cell"] == cell)
                c[k+"_rate"] = c[k]/len(questions)
        conditions.append(c)
    # Descriptive, matched comparisons. Removing the background changes length too.
    index = {(r["question_id"], r["sample"], r["cell"]): r for r in rows}
    for changed, base in ((1, 0), (3, 2), (2, 0), (3, 1)):
        pairs = [(index[q, i, changed], index[q, i, base]) for q in questions for i in (0, 1)]
        for metric in ("first_usable", "first_single_line", "first_correct", "first_below_cap",
                       "last_usable", "last_correct"):
            diffs = [int(x[metric])-int(y[metric]) for x, y in pairs]
            pairwise.append(dict(changed=changed, base=base, metric=metric, n=len(pairs),
                                 improved=diffs.count(1), tied=diffs.count(0),
                                 worsened=diffs.count(-1), delta=sum(diffs)/len(pairs)))
    combined = permit["rows"] + readings
    distinct = []
    for key in sorted({r["passage"] for r in combined}):
        group = [r for r in combined if r["passage"] == key]
        rep = group[0]
        require(len({(r["reader_stage"], r["index"], r["label"]) for r in group}) == 1,
                "inconsistent repeated passage")
        distinct.append(dict(question_id=rep["question_id"], passage=key, text_hash=rep["text_hash"],
                             reader_stage=rep["reader_stage"], index=rep["index"], label=rep["label"],
                             first=[r["identity"] for r in group if "second_seed" in r],
                             last=[r["identity"] for r in group if "second_seed" not in r]))
    total = dict(**_counts(rows), unique_passages=len(distinct),
                 unique_texts=len({r["text_hash"] for r in combined}),
                 reused_last_identities=sum(r["reader_stage"] == "first" for r in readings))
    return dict(trajectories=rows, conditions=conditions, groups=groups, totals=[total],
                distinct=distinct, pairwise=pairwise, second_readings=readings)


def report(folder, sources, *, check=False):
    """Analyze the paired outcomes only once both rounds have complete, valid readings."""
    folder = Path(folder)
    permit = _eligibility(folder)
    readings, header, hashes = _labels(folder, "last", sources, permit)
    result = _summary(permit, readings)
    tables = {}
    for key, rows in result.items():
        path = folder/("last-"+key+".csv")
        table(path, rows, check)
        tables[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
    result.update(first_seal=permit["first"], eligibility=permit["seal"],
                  last_seal=header["seal"], labels=hashes, sources=sources, replay=False)
    add(folder/"last-results.json", packed(result)+b"\n", check)
    _stamp(folder/"receipt.json", dict(requires=header["requires"], last=header["seal"],
           labels=hashes, sources=sources, tables=tables, result=digest(result), replay=False),
           check, [header["at"], *(s["at"] for s in sources)])
    return result


def verify(raws, plans, folder, receipt):
    """Read-only reconstruction, including the exact tables, sources, times and dependencies."""
    folder = Path(folder)
    last(raws, plans, folder, receipt, check=True)
    return report(folder, _read(folder/"receipt.json")["sources"], check=True)
