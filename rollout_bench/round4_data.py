"""Round 4 holdout and format intervention. No network access during sampling."""

from __future__ import annotations

import hashlib
import json
import os
import random
from functools import lru_cache

from .feedback import _STATUS, build_feedback
from .round3_data import DATA, TEST_LINES, _align, _chat, _encode, _records
from .study3 import plan_for, scenario

HELDOUT_LINES = (42, 43, 44, 45)
HELDOUT_SHA256 = "33421669a217c293e1ae66bf94d3012bd1dc1b2787a6166e33c50865cc2d003b"


@lru_cache
def heldout():
    raw = (DATA.parent / "round4" / "heldout.jsonl").read_bytes().replace(b"\r\n", b"\n")
    if hashlib.sha256(raw).hexdigest() != HELDOUT_SHA256:
        raise ValueError("Held-out sample checksum mismatch")
    rows = tuple(json.loads(line) for line in raw.splitlines())
    seen = {r["question"] for split in ("test", "train") for r in _records(split)}
    questions = {r["question"] for r in rows}
    if (not set(HELDOUT_LINES).isdisjoint(TEST_LINES) or seen & questions or
            len(questions) != len(rows) or len(rows) != len(HELDOUT_LINES)):
        raise ValueError("Repeated or missing holdout problems")
    return rows


def _holdout_task(tokenizer, group, target):
    record = heldout()[group]
    question = f"Q: {record['question']}\nThink step by step. End with #### <number>."
    prompt, demos, pad = _align(tokenizer, question, target, group)
    return dict(prompt_ids=prompt, reference=record["answer"].split("#### ")[-1].strip(),
                observations=[], source="gsm8k/test", source_line=HELDOUT_LINES[group],
                demonstration_lines=demos, alignment_tokens=pad, calculator=None)


def _example_task(tok, group, target):
    """Keep the original complete train demonstrations, changing only the instructions."""
    task = build_feedback(tok, group, target)
    if task["reference"] == "17":
        raise ValueError("Illustrative number overlaps a reference")
    q = f"Q: {_records('test')[group]['question']}\n"
    original = q + "Think step by step. End with #### <number>."
    example = q + "Final line example:\n#### 17"
    if target:
        # For aligned prompts, _align tokenizes the final question separately
        # from train demonstrations. Fail if the old task inserted extra hints.
        right = _chat(tok, [("user", original)]).rsplit(original, 1)[1]
        old = _encode(tok, original + right)
        new = _encode(tok, example + right)
        pad = len(old) - len(new)
        newline = _encode(tok, "\n")
        if task["prompt_ids"][-len(old):] != old or pad < 0 or len(newline) != 1:
            raise ValueError(f"Cannot retain the original demonstrations for group {group}: "
                             f"suffix match={task['prompt_ids'][-len(old):] == old}, "
                             f"padding={pad}, newline length={len(newline)}")
        task["prompt_ids"][-len(old):] = newline * pad + new
        task["alignment_tokens"] += pad
    else:
        task["prompt_ids"] = _encode(tok, _chat(tok, [("user", example)]))
    marker = "assistant-output-placeholder"
    options = {}
    for status, message in _STATUS.items():
        prompt = (message + " Use your own answer. Example final line for a different "
                  "problem:\n#### 17")
        rendered = _chat(tok, [("user", "Problem"), ("assistant", marker), ("user", prompt)])
        if rendered.count(marker) != 1:
            raise ValueError("Missing assistant turn in chat template")
        ids = _encode(tok, rendered.split(marker)[1])
        if not ids or ids[0] != task["feedback_options"][status][0]:
            raise ValueError("Invalid assistant closing token")
        options[status] = ids
    if len({tuple(ids) for ids in options.values()}) != len(options):
        raise ValueError("Verifier messages must be distinct")
    task.pop("observation_ids")
    task.update(feedback_options=options, observations=[max(options.values(), key=len).copy()])
    return task


def plan_for4(case, tokenizer, seed):
    """Preserve the legacy generator and dispatch only explicit new variants."""
    if "variant" not in case:
        return plan_for(case, tokenizer, seed)
    spec = scenario(case)
    key = case["kind"], case["variant"]
    builder = {("math", "heldout"): _holdout_task,
               ("feedback", "example"): _example_task}.get(key)
    if builder is None or spec.groups > 4:
        raise ValueError("Unknown task variant or too many groups")
    plan = []
    for i in range(spec.groups):
        task = builder(tokenizer, i, case["prompt_tokens"])
        group = f"g{i:04d}"
        for j in range(spec.samples_per_prompt):
            index = len(plan)
            pattern = spec.output_tokens
            budgets = pattern if spec.turns == 2 else (pattern[index % len(pattern)],)
            if len(task["prompt_ids"]) + sum(map(len, task["observations"])) + sum(budgets) > 2048:
                raise ValueError("Would exceed model context, refusing to truncate")
            plan.append(dict(id=f"{group}-s{j:03d}", group_id=group, sample_id=j,
                             budgets=budgets, seed=(seed + index) % 2**31, **task))
    if case["ordering"] == "interleaved":
        plan.sort(key=lambda item: (item["sample_id"], item["group_id"]))
    elif case["ordering"] == "random":
        random.Random(seed).shuffle(plan)
    return plan


def freeze4(args, cases):
    previous = os.environ.get("USE_TORCH")
    os.environ["USE_TORCH"] = "0"
    try:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(args.model_dir, local_files_only=True)
        return {c["name"]: plan_for4(c, tok, args.seed) for c in cases}
    finally:
        if previous is None:
            os.environ.pop("USE_TORCH", None)
        else:
            os.environ["USE_TORCH"] = previous
