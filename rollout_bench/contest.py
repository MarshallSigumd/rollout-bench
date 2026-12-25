"""Short, independently checked mathematical restatements from the PRM800K split."""

from __future__ import annotations

import hashlib
import json
from functools import lru_cache

from .round3_data import DATA, _chat, _encode


SOURCE = "prm800k/math_splits/test"
LINES = (4, 80, 260, 441, 349, 193, 47, 264)
SHA256 = "fa7f23a0efeda64f64d5d300223ed574d30701eaae81770f5ce309cc8326acdb"


@lru_cache(maxsize=1)
def _items():
    raw = (DATA / "contest" / "problems.jsonl").read_bytes().replace(b"\r\n", b"\n")
    if hashlib.sha256(raw).hexdigest() != SHA256:
        raise ValueError("Corrupt contest snapshot")
    rows = tuple(json.loads(line) for line in raw.splitlines())
    if tuple(row["source_line"] for row in rows) != LINES:
        raise ValueError("Unexpected contest question order")
    return rows


def build_contest(tokenizer, index: int, target: int = 0) -> dict:
    """Use the native template and keep the restated problem free of examples."""
    if type(target) is not int or target != 0:
        raise ValueError("Contest tasks require target=0 (native length)")
    if type(index) is not int or not 0 <= index < len(LINES):
        raise ValueError("Select a contest task from 0 to 7")
    item = _items()[index]
    prompt = item["question"] + "\nShow your reasoning. End with #### <number> on a separate line."
    ids = _encode(tokenizer, _chat(tokenizer, [("user", prompt)]))
    if not ids:
        raise ValueError("Empty tokenized contest prompt")
    return dict(prompt_ids=ids, reference=item["reference"], observation_ids=[],
                source=SOURCE, source_line=item["source_line"], unique_id=item["unique_id"],
                subject=item["subject"], level=item["level"], calculator=None,
                demonstration_lines=[], alignment_tokens=0)
