"""Frozen math and reading tasks with model-native chat templates and exact budgets."""

from __future__ import annotations

import hashlib
import json
import operator
import re
from decimal import Decimal
from fractions import Fraction
from functools import lru_cache
from pathlib import Path

DATA = Path(__file__).resolve().parents[1] / "data" / "round3"
TEST_LINES = (2, 3, 4, 6, 7, 18, 19, 22, 24, 29, 31, 35, 36, 37, 39, 41)
SHA256 = {
    "test": "5263130a4a50242e929fb77e5e49f49fd52d5f6ee77ef44ddf2966d42c2d2dfd",
    "train": "a8480866bf871ed292eb77ad21f8ea9e55f3b718ddc1e59143a2420a2910f5e3",
    "reading": "5f94513184c8d051b3387e4e2c4e5db973941e0c6a1f7cb54e575837712a3a9c",
}


@lru_cache
def _records(split):
    raw = (DATA / (split + ".jsonl")).read_bytes().replace(b"\r\n", b"\n")
    if hashlib.sha256(raw).hexdigest() != SHA256[split]:
        raise ValueError(f"Corrupt frozen sample: {split}")
    return tuple(json.loads(line) for line in raw.splitlines())


def _calculator(answer: str) -> str:
    """Evaluate the fixed annotation grammar using exact rational arithmetic."""
    match = re.search(r"<<([^<>]+)>>", answer)
    if not match:
        raise ValueError("No annotated calculator step")
    calc = re.fullmatch(r"(\d+)([-+*/])(\d*\.?\d+)(?:\*(\d+))?=(\d+)", match[1])
    if not calc or (calc[4] and calc[2] not in "*/"):
        raise ValueError("Unsupported arithmetic")
    op = {"+": operator.add, "-": operator.sub, "*": operator.mul, "/": operator.truediv}
    result = op[calc[2]](Fraction(calc[1]), Fraction(calc[3])) * int(calc[4] or 1)
    if result != int(calc[5]):
        raise ValueError("Annotation and computed intermediate result differ")
    return f"{match[1].split('=')[0]} = {result}"


def _chat(tokenizer, messages):
    return tokenizer.apply_chat_template(
        [{"role": role, "content": text} for role, text in messages],
        tokenize=False, add_generation_prompt=True,
    )


def _encode(tokenizer, text):
    return list(tokenizer.encode(text, add_special_tokens=False))


@lru_cache(maxsize=4)
def _examples(tokenizer):
    entries = []
    for n, example in enumerate(_records("train"), start=1):
        text = f"Q: {example['question']}\nA: {example['answer']}\n\n"
        entries.append((n, text, len(_encode(tokenizer, text))))
    return entries


def _pack(entries, space, index):
    """Deterministic 0/1 subset sum over complete train examples."""
    start = 17 * index % len(entries)
    candidates = entries[start:] + entries[:start]
    fits = {0: ()}
    for n, _, cost in candidates:
        if cost > space:
            continue
        for occupied, rows in tuple(fits.items()):
            total = occupied + cost
            if total <= space and total not in fits:
                fits[total] = rows + (n,)
        if space in fits:
            break
    return fits[max(fits)]


def _align(tokenizer, question, target, index):
    base = _chat(tokenizer, [("user", question)])
    tokens = _encode(tokenizer, base)
    if not target:
        return tokens, [], 0
    if target < len(tokens):
        raise ValueError(f"Prompt needs {len(tokens)} tokens, target {target}")
    # Tokenize role delimiters and complete examples at stable boundaries.
    # Some BPEs merge a trailing newline differently when followed by a question.
    left, right = base.rsplit(question, 1)
    prefix = _encode(tokenizer, left)
    suffix = _encode(tokenizer, question + right)
    examples = _examples(tokenizer)
    space = target - len(prefix) - len(suffix)
    lines = _pack(examples, space, index)
    for n in lines:
        prefix.extend(_encode(tokenizer, examples[n - 1][1]))
    if not lines and space > 0:
        # For short prompts, fit a checklist after the question (never before it).
        before, instruction = question.rsplit("\n", 1)
        for hint in ("Keep track of the units for each quantity.",
                     "Identify the unknown before choosing the operations.",
                     "Use only the facts in the question.",
                     "Check each arithmetic step for mistakes.",
                     "Be concise and avoid unnecessary repetition.",
                     "Include any necessary conversions.", "Check the result.", "Be clear."):
            trial = _encode(tokenizer, f"{before}\n{hint}\n{instruction}" + right)
            if len(prefix) + len(trial) <= target:
                before += "\n" + hint
                suffix = trial
    remaining = target - len(prefix) - len(suffix)
    pad = _encode(tokenizer, "\n")
    if remaining < 0 or len(pad) != 1:
        raise ValueError("Cannot align prompt with this tokenizer")
    ids = prefix + pad * remaining + suffix
    return ids, list(lines), remaining


def _observation(tokenizer, calculation):
    """User relays an external calculation after the first assistant turn."""
    marker = "assistant-output-placeholder"
    followup = f"Calculator result: {calculation}. Now solve the original problem. End with #### <number>."
    rendered = _chat(tokenizer, [("user", "Problem"), ("assistant", marker), ("user", followup)])
    if rendered.count(marker) != 1:
        raise ValueError("Chat template did not retain the first assistant turn")
    return _encode(tokenizer, rendered.split(marker)[1])


def _reading(tokenizer, index, target):
    item = _records("reading")[index]
    question = f"\n\n{item['question']} Answer with #### <number>."
    marker = "source-passage"
    front, back = _chat(tokenizer, [("user", marker + question)]).split(marker)
    prefix = _encode(tokenizer, front)
    suffix = _encode(tokenizer, back)
    context = _encode(tokenizer, item["passage"])
    evidence = _encode(tokenizer, item["passage"][:item["evidence_chars"]])
    limit = target - len(prefix) - len(suffix) if target else len(context)
    if not len(evidence) <= limit <= len(context):
        raise ValueError("Choose a passage length that retains all the evidence and fits the text")
    return dict(prompt_ids=prefix + context[:limit] + suffix, reference=item["reference"],
                observation_ids=[], source="verne/103", source_line=item["source_line"],
                calculator=None, demonstration_lines=[], alignment_tokens=0, passage_tokens=limit)


def build_task(tokenizer, kind: str, index: int, target: int = 0) -> dict:
    """Retain full questions and evidence. Zero selects the native prompt length."""
    if type(target) is not int or target < 0:
        raise ValueError("target must be a nonnegative integer")
    if kind not in ("math", "tool", "reading"):
        raise ValueError(f"Unknown task {kind}")
    if type(index) is not int or not 0 <= index < len(TEST_LINES):
        raise ValueError(f"Select a problem between 0 and {len(TEST_LINES) - 1}")
    if kind == "reading":
        return _reading(tokenizer, index, target)
    item = _records("test")[index]
    instruction = ("Explain your plan. Wait for a calculator result." if kind == "tool"
                   else "Think step by step. End with #### <number>.")
    question = f"Q: {item['question']}\n{instruction}"
    ids, demos, pad = _align(tokenizer, question, target, index)
    calc = _calculator(item["answer"]) if kind == "tool" else None
    return dict(prompt_ids=ids, reference=item["answer"].split("#### ")[-1].strip(),
                observation_ids=_observation(tokenizer, calc) if calc else [],
                source="gsm8k/test", source_line=TEST_LINES[index], calculator=calc,
                demonstration_lines=demos, alignment_tokens=pad)


def reward(text: str, reference: str) -> int:
    """Strict final-answer format. No credit for numbers only in the reasoning."""
    line = text.strip().splitlines()[-1] if text.strip() else ""
    match = re.fullmatch(r"\s*####\s*\$?([-+]?(?:\d+|\d{1,3}(?:,\d{3})+)(?:\.\d+)?)\.?\s*", line)
    return int(bool(match) and Decimal(match[1].replace(",", "")) == Decimal(reference.replace(",", "")))
