"""Append-only scope and implementation seals for the CPU study. No service imports."""
from __future__ import annotations
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "experiments/round10"
FROZEN = OUT / "frozen"
OLD = {8: "3a4a0261ea45bfabdb718b08dd24e1eff5eedba21186d298a0c0ea05e2e2f515",
       9: "6d0173aead83ba3cfb74bf5384b1d466faf39ea14fff1f95deddab16b4d73beb"}
PARTS = {
    "actual": ("rollout_bench/actual10*.py", "tests/test_actual10.py"),
    "factor": ("rollout_bench/factor10*.py", "tests/test_factor10.py"),
    "design": ("rollout_bench/design10*.py", "tests/test_design10.py"),
    "observer": ("rollout_bench/observe10.py", "rollout_bench/supervise10*.py",
                 "rollout_bench/fault10*.py", "tests/test_observe10.py"),
    "capability": ("rollout_bench/observe10.py", "rollout_bench/idle10.py", "tests/test_idle10.py"),
}


def require(test, what):
    if not test:
        raise ValueError(what)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def rel(p):
    return p.relative_to(ROOT).as_posix()


def read(path):
    return json.loads(path.read_bytes())


def publish(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as f:
        f.write(data)


def encoded(obj):
    return (json.dumps(obj, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False)+"\n").encode()


def inputs():
    files = [ROOT/"docs/round10-protocol.md", ROOT/"docs/round9-protocol.md",
             ROOT/"data/round3/fetch_gsm8k.py", Path(__file__)]
    old_code = [p for p in sorted((ROOT/"rollout_bench").glob("*.py")) if "10" not in p.name]
    require(len(old_code) == 150, "legacy source inventory")
    files += old_code
    windows = []
    for n in (8, 9):
        base = ROOT / f"experiments/round{n}"
        inv = base/"sha256.txt"
        require(sha(inv) == OLD[n], "archive header")
        files.append(inv)
        idx = {p: h for h,p in (s.split("  ",1) for s in inv.read_text("utf8").splitlines())}

        def ref(name):
            f = base/name
            require(sha(f) == idx[name], name)
            files.append(f)
            return f
        lock = read(ref("frozen/lock.json"))
        if n == 8:
            for name in ("protocol.json", "qwen.json.gz"):
                require(sha(ref("frozen/"+name)) == lock["files"][name], name)
            jobs = [f"{a}-{i:02}" for a in ("dev", "aa") for i in range(4)]
        else:
            for name in ("status.md", "cal-00/attempt-000/owners.json", "cal-00/attempt-000/checked.json",
                         "cal-01/attempt-000/failure.json", "analysis/observer-diagnostic.json"):
                ref(name)
            jobs = ["cal-00"]
        for job in jobs:
            pre = job+"/attempt-000/"
            manifest = read(ref(pre+"manifest.json"))
            done = read(ref(pre+"finished.json"))["rows"]
            require(manifest["protocol"] == lock["protocol"] and
                    len(done)==len(manifest["order"]), "protocol or count")
            for entry, finished in zip(manifest["order"], done):
                _,case,_,label,role = entry
                if n == 8 and role != "test":
                    continue
                require(n==8 or case=="four" and role in ("before","middle","after"), label)
                p = ref(pre+"raw/"+label+".json.gz")
                require(label==finished["window"] and sha(p)==finished["sha"], label)
                windows.append(rel(p))
    require(len(set(windows)) == len(windows) == 83, "historical denominator")
    return dict(history="494953729790e172f5c15ddba4b1da37660f1180", window_order=windows,
                counts=dict(dev=64, aa=16, primary=16, other_partial=56, copies=8, references=3,
                            reference_calls=48, reference_outputs=6144, reference_steps=1546,
                            main_fault_classes=28, mappings=7, event_faults=72,
                            templates=768, maps=8, strata=1296, independent_bits=32,
                            draws=0, services=0, warmups=0, new_windows=0),
                files={rel(f):sha(f) for f in files})


def verify(name):
    p = FROZEN/(name+".json")
    obj = read(p)
    require(obj["part"] == name and obj["scope"]=="cpu-only", "seal name")
    for fn,h in obj["files"].items():
        require(sha(ROOT/fn)==h, fn)
    if name!="base":
        require(obj["base"]==sha(FROZEN/"base.json"), "base digest")
    return obj


def seal(name):
    if name == "base":
        payload = inputs()
    else:
        verify("base")
        filemap = {}
        for pattern in PARTS[name]:
            matches = sorted(ROOT.glob(pattern))
            require(matches, "absent "+pattern)
            for f in matches:
                filemap[rel(f)] = sha(f)
        payload = dict(base=sha(FROZEN/"base.json"), files=filemap)
    p = FROZEN/(name+".json")
    publish(p, encoded(dict(payload, part=name, scope="cpu-only",
                            utc=datetime.now(timezone.utc).isoformat())))
    print(name, len(verify(name)["files"]), sha(p))


if __name__ == "__main__":
    seal(sys.argv[1])
