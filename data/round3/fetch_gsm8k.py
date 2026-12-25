"""Rebuild only the frozen GSM8K sample. No network access during benchmarks."""

import hashlib
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent
REV = "3101c7d5072418e28b9008a6636bde82a006892c"
BASE = f"https://raw.githubusercontent.com/openai/grade-school-math/{REV}/"
TEST_LINES = (2, 3, 4, 6, 7, 18, 19, 22, 24, 29, 31, 35, 36, 37, 39, 41)
FILES = [
    ("LICENSE", "LICENSE.gsm8k", None,
     "86bbb73e855821d7c401912fd4bf82e34313e6e3b6fd6f909f2b6cc9e209a53b"),
    ("grade_school_math/data/test.jsonl", "test.jsonl", TEST_LINES,
     "3730d312f6e3440559ace48831e51066acaca737f6eabec99bccb9e4b3c39d14"),
    ("grade_school_math/data/train.jsonl", "train.jsonl", range(1, 145),
     "17f347dc51477c50d4efb83959dbb7c56297aba886e5544ee2aaed3024813465"),
]


def rebuild():
    for path, dest, indices, checksum in FILES:
        with urllib.request.urlopen(BASE + path, timeout=40) as stream:
            raw = stream.read()
        if hashlib.sha256(raw).hexdigest() != checksum:
            raise ValueError(f"Unexpected upstream digest for {path}")
        if indices:
            lines = raw.splitlines()
            raw = b"".join(lines[i - 1] + b"\n" for i in indices)
        (ROOT / dest).write_bytes(raw)
        print(dest, hashlib.sha256(raw).hexdigest())


if __name__ == "__main__":
    rebuild()
