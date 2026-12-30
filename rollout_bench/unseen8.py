"""Reproduce an additional GSM8K selection at the original pinned revision."""
import hashlib
import json
import runpy
import urllib.request
from .round3_data import _calculator, DATA
from .archive5 import add

TARGET = DATA.parent/"round8"/"test.jsonl"


def select(raw):
    expected = runpy.run_path(str(DATA/"fetch_gsm8k.py"))["FILES"][1][-1]
    if hashlib.sha256(raw).hexdigest()!=expected:
        raise ValueError("wrong upstream archive")
    out = []
    for line,s in enumerate(raw.splitlines(),1):
        if line<=200:
            continue
        row = json.loads(s)
        try:
            calc = _calculator(row["answer"])
        except ValueError:
            continue
        ref = row["answer"].split("#### ")[-1].strip()
        if not ref.isdecimal() or ref==calc.split()[-1]:
            continue
        out.append(dict(line=line,question=row["question"],calculator=calc,reference=ref))
        if len(out)==48:
            break
    if len({x["question"] for x in out})!=48:
        raise ValueError("question count")
    return b"".join((json.dumps(x,sort_keys=True)+"\n").encode() for x in out)


if __name__=="__main__":
    source = runpy.run_path(str(DATA/"fetch_gsm8k.py"))
    with urllib.request.urlopen(source["BASE"]+source["FILES"][1][0],timeout=30) as stream:
        add(TARGET,select(stream.read()))
