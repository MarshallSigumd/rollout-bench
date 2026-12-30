"""R10 append-only local receipts and the common owner predicate.

No device or server dependencies. Only a caller-supplied reader performs I/O
against an instrument. Raw journals are private, including exception details.
"""
from __future__ import annotations

import base64
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import threading
import time

MS = 1_000_000
PERIOD, SKEW, LIMIT, SPAN = (v * MS for v in (3000, 100, 800, 4000))
BOARD, BOARD_GAP = 200 * MS, 400 * MS
STARTUP, DRAIN = 480_000 * MS, 2_000 * MS


class Rejected(Exception):
    """A fail-closed stop. A later valid observation cannot reset it."""


def require(test, reason):
    if not test:
        raise Rejected(reason)


def canonical(value):
    return json.dumps(value, ensure_ascii=True, allow_nan=False, sort_keys=True,
                      separators=(",", ":")).encode("ascii")


def digest(value):
    return hashlib.sha256(canonical(value)).hexdigest()


def command(argv, timeout=0.5):
    """One subprocess invocation. Journal.capture retains partial timeout data."""
    result = subprocess.run(list(argv), capture_output=True, timeout=timeout, check=False,
                            stdin=subprocess.DEVNULL, shell=False)
    return dict(rc=result.returncode, stdout=result.stdout, stderr=result.stderr)


def _raw(query):
    try:
        value = query()
        require(type(value) is dict and type(value.get("rc")) is int, "no_result")
        result = dict(value)
        if result["rc"] != 0:
            result["error"] = "exit"
        else:
            result.setdefault("error", None)
    except Exception as exc:
        error = ("timeout" if isinstance(exc, (subprocess.TimeoutExpired, TimeoutError))
                 else "unavailable" if isinstance(exc, FileNotFoundError)
                 else "permission" if isinstance(exc, PermissionError)
                 else "exit" if isinstance(exc, subprocess.CalledProcessError)
                 else "exception")
        result = dict(rc=getattr(exc, "returncode", None), error=error, detail=repr(exc),
                      stdout=getattr(exc, "stdout", None), stderr=getattr(exc, "stderr", None))
    return result


def _streams(result):
    for field in ("stdout", "stderr"):
        data = result.get(field)
        if data is None:
            result[field] = result[field + "_b64"] = None
            continue
        raw = data.encode("utf-8") if isinstance(data, str) else bytes(data)
        result[field + "_b64"] = base64.b64encode(raw).decode("ascii")
        result[field] = raw.decode("utf-8", "replace")
        result[field + "_invalid"] = result[field].encode("utf-8") != raw
    result["lines"] = None if result["stdout"] is None else len(result["stdout"].splitlines())
    return result


class Journal:
    """Exclusive attempt directory, serialized publication and independent veto.

    inject is an optional pre-publication storage fault for CPU qualification.
    A working reader must use the returned, reread row and never its input object.
    """
    def __init__(self, path, attempt, plan, *, now=time.monotonic_ns, inject=None):
        require(isinstance(attempt, str) and attempt and type(plan) is dict, "attempt")
        self.path, self.attempt, self.now = Path(path), attempt, now
        self._writer, self._gate = threading.RLock(), threading.RLock()
        self._inject = inject
        self._tip = "0" * 64
        self._n = self._calls = 0
        self.first, self.pending, self.closed = None, None, False
        self.io_ns = self.cpu_ns = 0
        self.path.mkdir(parents=True, exist_ok=False)
        # Preallocate before opening the service. This is a best-effort fallback
        # for disk-full errors, not a claim of power-loss durability.
        self._emergency = self.path / "veto.bin"
        with self._emergency.open("xb") as f:
            f.write(b" " * 2048)
            f.flush()
            os.fsync(f.fileno())
        self.plan = self.append("reserve", "outer", plan=plan)["plan"]

    def stop(self, reason):
        # Do not wait for a blocked writer to close the submission gate.
        with self._gate:
            if self.first is not None:
                return
            self.first = dict(reason=str(reason)[:200], at_ns=self.now(), through=self._n)
        try:
            with self._emergency.open("r+b") as f:
                f.write(canonical(self.first).ljust(2048, b" "))
                f.flush()
                os.fsync(f.fileno())
        except OSError:
            pass

    def guarded(self, enqueue):
        """Single nonblocking enqueue only. Never wait for work under this lock."""
        with self._gate:
            require(not self.closed and self.first is None, "latched")
            return enqueue()

    def append(self, kind, stage, **data):
        phase = stage
        with self._writer:
            require(not self.closed, "closed")
            entry = dict(seq=self._n + 1, previous=self._tip, attempt=self.attempt,
                         at_ns=self.now(), kind=kind, phase=phase, data=data)
            self.pending = entry["at_ns"]
            start, cpu = time.monotonic_ns(), time.thread_time_ns()
            try:
                target = self.path / ("%06d.json" % entry["seq"])
                tmp = target.with_suffix(".part")
                fault = self._inject(entry) if self._inject else None
                if fault == "full":
                    raise OSError(28, "injected full storage")
                if fault == "failed":
                    entry["failed"] = True
                raw = canonical(dict(event=entry, digest=digest(entry))) + b"\n"
                if fault != "omit":
                    with tmp.open("xb") as f:
                        f.write(raw[:len(raw) // 2] if fault == "partial" else raw)
                        f.flush()
                        os.fsync(f.fileno())
                    if fault == "partial":
                        raise OSError(5, "injected short write")
                    require(not target.exists(), "overwrite")
                    os.replace(tmp, target)
                readback = target.read_bytes()
                require(raw == readback, "publication")
                published = json.loads(readback)
                self._tip = published["digest"]
                self._n += 1
                require(not published["event"].get("failed"), "failed_receipt")
                return published["event"]["data"]
            except BaseException:
                self.stop("storage/" + phase + "/" + kind)
                raise
            finally:
                self.pending = None
                self.io_ns += time.monotonic_ns() - start
                self.cpu_ns += time.thread_time_ns() - cpu

    def capture(self, phase, source, query, meta=None):
        """Persist the intent, invoke the reader once, persist raw, then reread."""
        with self._writer:
            self._calls += 1
            number = self._calls
            self.append("intent", phase, call=number, source=source, meta=meta)
        started = self.now()
        value = _raw(query)
        end = self.now()
        return self.append("raw", phase, **dict(_streams(value), call=number,
                           start_ns=started, end_ns=end, phase=phase, source=source))

    def close(self):
        with self._writer:
            result = self.append("close", "outer", first=self.first, calls=self._calls,
                                 io_ns=self.io_ns, io_cpu_ns=self.cpu_ns)
            self.closed = True
            return result


def _read(path):
    root = Path(path)
    events, first, problems = [], None, []
    try:
        veto = (root / "veto.bin").read_bytes()
        require(len(veto) == 2048, "emergency")
        if veto.strip():
            first = json.loads(veto)
            require(isinstance(first["reason"], str), "veto")
        tip = "0" * 64
        attempt = None
        for n, file in enumerate(sorted(root.glob("*.json")), 1):
            envelope = json.loads(file.read_bytes())
            item = envelope["event"]
            if n == 1:
                attempt = item["attempt"]
            require(file.name == "%06d.json" % n and item["seq"] == n and
                    item["attempt"] == attempt and item["previous"] == tip and
                    envelope["digest"] == digest(item), "chain")
            if item.get("failed"):
                problems.append("failed_receipt")
            tip = envelope["digest"]
            events.append(item)
        require(not any(root.glob("*.part")), "partial")
    except Exception as exc:
        problems.append(str(exc) if isinstance(exc, Rejected) else "unreadable")
    return events, first, problems


def audit(path):
    """Restart-safe receipt verification. Service grants require replay() as well."""
    events, first, problems = _read(path)
    intents, raw = {}, {}
    try:
        require(events and events[0]["kind"] == "reserve" and
                sum(e["kind"] == "reserve" for e in events) == 1, "reserve")
        for event in events:
            item, phase = event["data"], event["phase"]
            if event["kind"] == "intent":
                require(item["call"] == len(intents) + 1, "call_gap")
                intents[item["call"]] = event
            if event["kind"] == "raw":
                i = item["call"]
                require(i in intents and i not in raw and
                        intents[i]["data"]["source"] == item["source"] and
                        intents[i]["phase"] == phase == item["phase"] and
                        intents[i]["at_ns"] <= item["start_ns"] <= item["end_ns"]
                        <= event["at_ns"], "call_order")
                raw[i] = event
        require(intents.keys() == raw.keys(), "unknown_result")
        require(events[-1]["kind"] == "close" and
                sum(e["kind"] == "close" for e in events) == 1, "missing_close")
        close = events[-1]["data"]
        require(close["calls"] == len(raw) and close["first"] == first, "seal")
    except Exception as exc:
        problems.append(str(exc) if isinstance(exc, Rejected) else "schema")
    return dict(valid=not problems, passed=not problems and first is None,
                reason=first["reason"] if first and "reason" in first else next(iter(problems), None),
                errors=problems, events=len(events), calls=len(intents), returned=len(raw),
                unknown=sorted(intents.keys() - raw.keys()),
                digest=digest(events[-1]) if events else None)


def parse_table(row, mib=True):
    """Strict no-header PID[,MiB] parser. A valid empty table is not authority."""
    text = row.get("stdout")
    rows = text.splitlines() if isinstance(text, str) else []
    issues = []
    pids, memory, missing, duplicates = [], [], [], []
    if row.get("error") or row.get("rc") != 0:
        issues.append(row.get("error") or "exit")
    if text is None:
        issues.append("no_output")
    if row.get("stderr") or row.get("stdout_invalid") or row.get("stderr_invalid"):
        issues.append("diagnostic_text")
    for line in rows:
        cells = [c.strip() for c in line.split(",")]
        if len(cells) > (2 if mib else 1):
            issues.append("columns")
        if not re.fullmatch("[1-9][0-9]{0,9}", cells[0]):
            issues.append("invalid_pid")
            continue
        pid = int(cells[0])
        if pid in pids:
            duplicates.append(pid)
            issues.append("duplicate")
        pids.append(pid)
        value, absent = None, None
        if not mib:
            absent = "not_requested"
        elif len(cells) == 1 or not cells[1]:
            absent = "missing"
        elif cells[1] in ("[N/A]", "N/A"):
            absent = "unsupported"
        elif re.fullmatch("[0-9]{1,16}", cells[1]):
            value = int(cells[1])
        else:
            issues.append("mib_corrupt")
        memory.append(value)
        missing.append(absent)
    return dict(pids=pids, mib=memory, missing=missing, duplicates=duplicates,
                lines=row.get("lines"), nonblank=sum(bool(line.strip()) for line in rows),
                issues=issues, error=next(iter(issues), None))


def support(plan):
    scope = plan["scope"]
    for key in ("uuid", "instance", "domain", "permissions", "range", "mapping", "source"):
        require(type(scope.get(key)) is str and scope[key].strip() and
                scope[key] not in {"unknown", "aggregate"}, "scope_" + key)
    for key in ("supported", "sees_extra", "mapped", "access", "empty_known"):
        require(scope.get(key) is True, "capability_" + key)
    require(plan["expected_workers"] == 1 and plan["role"] == "compute", "declaration")
    require(type(plan["port"]) is int and 0 < plan["port"] <= 65535, "port")
    require(plan["memory"] in {"separate", "absent"}, "memory_plan")


def identity(plan, snapshot):
    """Verify the immutable pre-query binding as well as both live snapshots."""
    require(snapshot["run"] == plan["run"] and snapshot["role"] == plan["role"], "run_role")
    require(snapshot["scope"] == plan["scope"], "device_scope")
    tree = snapshot["tree"]  # leaf to root, in one guest clock domain
    require(len(tree) >= 2 and len({x["pid"] for x in tree}) == len(tree), "tree")
    root, leaf = tree[-1], tree[0]
    for node in tree:
        require(type(node["pid"]) is int and node["pid"] > 0 and
                type(node["start"]) is int and node["start"] > 0 and node["alive"] is True and
                node["boot"] == plan["boot"] and node["namespace"] == plan["namespace"]
                and node["boot"] and node["namespace"], "generation")
    require(all(x["ppid"] == y["pid"] for x, y in zip(tree, tree[1:])), "parent")
    require(all(x["start"] >= y["start"] for x, y in zip(tree, tree[1:])), "inversion")
    require(snapshot["root"] == root and snapshot["handle_live"] is True, "root_handle")
    require(snapshot["port"] == plan["port"] and snapshot["responder"] == root, "port_owner")
    require(snapshot["worker"] == leaf and snapshot["target"] == leaf, "worker")
    host = snapshot["host"]
    require(host["scope"] == plan["scope"] and type(host["pid"]) is int and host["pid"] > 0
            and type(host["start"]) is int and host["start"] > 0 and host["boot"] and
            host["namespace"] and snapshot["bridge"] == plan["scope"]["mapping"], "bridge")
    # No subtraction/comparison across the host and guest boot clocks.
    return host["pid"]


def decide(plan, phase, binding, rows):
    """Pure replay over published raw rows. Auxiliary errors never repair ownership."""
    support(plan)
    active = phase not in {"idle", "post"}
    tags = []
    owner = rows["owner"]
    table = parse_table(owner, mib=False)
    for side in ("before", "after"):
        snap = rows[side]
        require(not snap["error"] and snap["rc"] == 0, "snapshot_" + side)
        if active:
            identity(plan, snap["payload"])
            require(snap["payload"] == binding, "changed_" + side)
        else:
            require(snap["payload"] == {"scope": plan["scope"], "empty": True}, "residue")
    require(not table["error"], "owner_" + str(table["error"]))
    require(owner["scope"] == plan["scope"], "owner_scope")
    if not active:
        require(not table["pids"], "nonempty_" + phase)
        return dict(verdict="allow", tags=[], mib=None)
    pid = identity(plan, binding)
    require(table["pids"], "empty_active")
    require(len(table["pids"]) == 1, "multiple")
    require(table["pids"] == [pid] and owner["subject"] == binding["host"], "unmapped")
    value = None
    if plan["memory"] == "absent":
        tags.append("mib_not_requested")
    else:
        aux = rows["memory"]
        # No reply to a separately scoped optional call is missing evidence.
        # A reply that names a different scope is positive conflicting evidence.
        if "scope" in aux or not aux["error"] or aux.get("stdout"):
            require(aux.get("scope") == plan["scope"], "aux_scope")
        mem = parse_table(aux)
        # A separate failure with no data is missing, conflicting evidence is fatal.
        if mem["pids"]:
            require(mem["pids"] == [pid] and aux.get("subject") == binding["host"], "aux_conflict")
        if any(issue in {"diagnostic_text", "columns", "duplicate", "mib_corrupt", "invalid_pid"}
               for issue in mem["issues"]):
            raise Rejected("aux_corrupt")
        if mem["error"] or not mem["pids"]:
            tags.append("mib_missing")
        elif mem["missing"][0]:
            tags.append("mib_" + mem["missing"][0])
        else:
            value = mem["mib"][0]
    return dict(verdict="mark" if tags else "allow", tags=tags, mib=value)
