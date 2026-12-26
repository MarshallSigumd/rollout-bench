"""Verify the four previously unused GSM8K rows against the pinned upstream file."""

import hashlib
import runpy
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent
LINES = (42, 43, 44, 45)


def fetch():
    spec = runpy.run_path(str(ROOT.parent / "round3" / "fetch_gsm8k.py"))
    source, _, old_rows, checksum = spec["FILES"][1]
    if set(old_rows).intersection(LINES):
        raise ValueError("A holdout problem is present in Round 3")
    with urllib.request.urlopen(spec["BASE"] + source, timeout=40) as response:
        raw = response.read()
    if hashlib.sha256(raw).hexdigest() != checksum:
        raise ValueError("Unexpected upstream GSM8K test file")
    lines = raw.splitlines()
    return b"".join(lines[n - 1] + b"\n" for n in LINES)


if __name__ == "__main__":
    local = (ROOT / "heldout.jsonl").read_bytes().replace(b"\r\n", b"\n")
    if local != fetch():
        raise ValueError("Held-out sample differs from pinned upstream rows")
    print("Verified", LINES, hashlib.sha256(local).hexdigest())
