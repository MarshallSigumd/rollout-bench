"""Closed-loop GSM8K rollouts with local, answer-dependent feedback."""

from __future__ import annotations

import re

from .round3_data import _chat, _encode, build_task, reward


# The verifier checks only the final line. It makes no claim about the reasoning.
_STATUS = {
    "format": "The final answer could not be read. Check the format and solve again.",
    "incorrect": "The final number is incorrect. Recheck your reasoning and correct it.",
    "correct": "The final number is correct. Verify your reasoning and restate the solution.",
}


def judge(text: str, reference: str) -> str:
    """Return a feedback key without interpreting model output as code."""
    if reward(text, reference):
        return "correct"
    # Mirror the exact-match reward grammar to distinguish a parse failure
    # from a well-formed answer that earned zero. Never search earlier lines.
    lines = text.strip().splitlines()
    if not lines or not re.fullmatch(
        r"\s*####\s*\$?[-+]?(?:\d+|\d{1,3}(?:,\d{3})+)(?:\.\d+)?\.?\s*", lines[-1]
    ):
        return "format"
    return "incorrect"


def build_feedback(tokenizer, index: int, target: int = 0) -> dict:
    """Freeze all possible follow-ups, reserving space for the longest one.

    Append the selected option after the actual first-turn output IDs. If
    generation returned the assistant's closing ID, omit just that duplicate
    ID from the observation. Never trim the generated history.
    """
    task = build_task(tokenizer, "math", index, target)
    marker = "assistant-output-placeholder"
    options = {}
    for key, message in _STATUS.items():
        prompt = f"{message} End with #### <number> on a separate line."
        rendered = _chat(tokenizer, [("user", "Problem"), ("assistant", marker), ("user", prompt)])
        if rendered.count(marker) != 1:
            raise ValueError("Chat template failed to retain the assistant message")
        ids = _encode(tokenizer, rendered.split(marker)[1])
        if not ids or (getattr(tokenizer, "eos_token_id", None) is not None
                       and ids[0] != tokenizer.eos_token_id):
            raise ValueError("Expected the assistant closing token before verifier feedback")
        options[key] = ids
    if len({tuple(ids) for ids in options.values()}) != len(options):
        raise ValueError("Chat template dropped distinct verifier messages")
    task["feedback_options"] = options
    task["observation_ids"] = max(options.values(), key=len).copy()
    return task
