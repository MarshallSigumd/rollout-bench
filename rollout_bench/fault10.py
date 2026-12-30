"""CPU-only qualification of the observer, supervisor, submit gate and restart reader.

No device reader, network, model or server is available to this module. The two
subprocesses in the live fixture communicate solely through inherited pipes.
"""
from __future__ import annotations

from collections import Counter
import csv
from copy import deepcopy
import gzip
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from . import lock10
from .observe10 import (MS, PERIOD, SKEW, LIMIT, SPAN, BOARD, BOARD_GAP, STARTUP,
                        Rejected, _read, canonical, digest, require)
from .supervise10 import Supervisor, replay, timing

LOCAL = lock10.ROOT / "results/r10-local/observer"
PUBLIC = lock10.OUT / "observer"
LEGACY = lock10.ROOT / "experiments/round9/analysis/observer-diagnostic.json"
MAIN = """complete no_mib pid_only empty multiple unmapped invalid_pid query_error
broken_tree start_time_inversion idle_empty post_empty post_residue idle_no_support
duplicate mib_corrupt pid_reuse root_changed wrong_uuid wrong_namespace child_exit
split_snapshot timeout stale worker_dead late unreadable receipt_gap""".split()
MAP = """host_collision generation_change root_substitution wrong_worker vanishing
duplicate_host other_device""".split()
POINTS = "ready warm1 warm2 warm3 warm4 window terminal post".split()
PREFIX = dict(zip(POINTS, [0, 0, 1, 2, 3, 4, 6, 6]))
REAL = {"cpu_short", "cpu_period", "cpu_exit", "cpu_intruder", "cpu_thread",
        "cpu_hang", "cpu_write", "cpu_missing_tick"}
REASONS = {
    "empty": "empty_active", "multiple": "multiple", "unmapped": "unmapped",
    "invalid_pid": "owner_invalid_pid", "query_error": "owner_exception",
    "broken_tree": "parent", "start_time_inversion": "inversion",
    "post_residue": "nonempty_post", "idle_no_support": "capability_supported",
    "duplicate": "owner_duplicate", "mib_corrupt": "aux_corrupt",
    "pid_reuse": "changed_after", "root_changed": "changed_before",
    "wrong_uuid": "owner_scope", "wrong_namespace": "generation", "child_exit": "tree",
    "split_snapshot": "changed_after", "timeout": "owner_timeout", "stale": "port_owner",
    "worker_dead": "SystemExit", "late": "late_start", "unreadable": "snapshot_before",
    "receipt_gap": "storage/ready/raw", "host_collision": "unmapped",
    "generation_change": "changed_after", "root_substitution": "changed_before",
    "wrong_worker": "worker", "vanishing": "tree", "duplicate_host": "owner_duplicate",
    "other_device": "owner_scope", "fallback_exit": "owner_exit",
    "fallback_timeout": "owner_timeout", "missing_command": "owner_unavailable",
    "internal_timeout": "owner_timeout", "stale_port": "port_owner",
    "startup_crash": "startup", "startup_limit": "deadline", "broken_handshake": "run_role",
    "full": "storage/ready/raw", "partial": "storage/ready/raw",
    "write_intent": "storage/ready/intent", "no_permission": "capability_access",
    "unsupported": "capability_supported", "unknown_range": "capability_sees_extra",
    "aggregate": "scope_range", "no_mapping": "capability_mapped",
    "ambiguous_empty": "capability_empty_known", "host_permission": "owner_scope",
    "extra_column": "owner_columns", "header": "owner_invalid_pid", "blank": "owner_invalid_pid",
    "invalid_utf8": "owner_diagnostic_text", "wrong_instance": "owner_scope",
    "mismatched_scope": "owner_scope", "aux_pid": "aux_conflict", "aux_device": "aux_scope",
    "aux_generation": "aux_conflict", "aux_columns": "aux_corrupt",
    "before_error": "snapshot_before", "after_error": "snapshot_after",
    "zero_pid": "owner_invalid_pid", "leaf_boot": "generation", "host_reuse": "unmapped",
    "side_effect": "owner_diagnostic_text", "wrong_run": "run_role", "incorrect_role": "run_role",
    "no_result": "owner_exception", "slow_commit": "late_commit", "idle_busy": "nonempty_idle",
    "idle_error": "owner_unavailable", "missing_handle": "root_handle",
    "cpu_exit": "snapshot_before", "cpu_intruder": "multiple",
    "cpu_write": "write_timeout|inflight_timeout", "terminal_empty": "empty_active",
    "last_expired": "late_commit", "post_expired": "late_commit", "exit_residue": "residue",
    "exit_early": "early_exit", "exit_unknown": "cleanup", "close_missing": "storage/outer/close",
    "close_failed": "storage/outer/close", "period_missed": "period_missing",
    "period_late": "late_start", "cpu_thread": "SystemExit", "cpu_hang": "inflight_timeout",
    "cpu_missing_tick": "period_missing", "warm_interrupt": "InterruptedError",
    "unsafe_board": "unsafe", "idle_exit_support": "owner_scope", "no_ready_tick": "ready_clock",
    "no_reap_tick": "reap_clock", "repeat_after_reject": "dispatch",
    "aux_empty_conflict": "aux_conflict", "unknown_safety": "unsafe",
    "reap_unwritten": "storage/exit/intent",
}


def expectations():
    """Deterministic, pre-registered classes and accepted dispatch prefixes."""
    cases = []

    def add(group, name, label="stop", sent=0, **fields):
        reasons = []
        if label == "stop":
            if group == "receipt":
                reasons = ["missing_close" if fields["fault"] == "cut" else
                           "storage/" + "/".join(fields["location"])]
            else:
                reasons = REASONS[name].split("|")
        cases.append(dict(group=group, case=name, expected=label,
                          sent=sent if label == "stop" else (9 if name.startswith("ref_") else 6),
                          clock="monotonic" if name in REAL else "fixed", reasons=reasons, **fields))

    for name in MAIN:
        label = ("allow" if name in {"complete", "idle_empty", "post_empty"}
                 else "mark" if name in {"no_mib", "pid_only"} else "stop")
        add("classification", name, label, 6 if name == "post_residue" else 0)
    for name in MAP:
        add("identity", name)
    for phase in POINTS:
        for kind in ("begin", "valid", "committed"):
            for mode in ("cut", "omit", "failed"):
                add("receipt", "-".join((mode, phase, kind)), sent=PREFIX[phase],
                    location=[phase, kind], fault=mode)
    for name in """fallback_exit fallback_timeout missing_command internal_timeout stale_port
        startup_crash startup_limit broken_handshake full partial write_intent no_permission
        unsupported unknown_range aggregate no_mapping ambiguous_empty host_permission
        extra_column header blank invalid_utf8 wrong_instance mismatched_scope aux_pid
        aux_device aux_generation aux_columns before_error after_error zero_pid leaf_boot
        host_reuse side_effect wrong_run incorrect_role no_result slow_commit idle_busy
        idle_error missing_handle cpu_exit cpu_intruder cpu_write""".split():
        add("extension", name)
    for name in ("terminal_empty", "last_expired", "post_expired", "exit_residue",
                 "exit_early", "exit_unknown", "close_missing", "close_failed"):
        add("extension", name, sent=6)
    for name in ("period_missed", "period_late", "cpu_thread", "cpu_hang", "cpu_missing_tick"):
        add("extension", name, sent=5)
    add("extension", "warm_interrupt", sent=2)
    add("extension", "unsafe_board")
    add("extension", "idle_exit_support", sent=6)
    for name in ("no_ready_tick", "aux_empty_conflict", "unknown_safety"):
        add("extension", name)
    add("extension", "no_reap_tick", sent=6)
    add("extension", "repeat_after_reject", sent=4)
    add("extension", "reap_unwritten", sent=6)
    for name in """cpu_short cpu_period period_collision startup_edge on_time zero_mib
        board_edge psi_edge ref_edge""".split():
        add("extension", name, "allow")
    for name in """aux_timeout aux_empty aux_missing board_missing board_gap psi_excess
        ref_mid ref_end ref_negative""".split():
        add("extension", name, "mark")
    require(len({c["case"] for c in cases}) == len(cases), "duplicate case")
    return dict(cases=cases, limits_ns=dict(period=PERIOD, tolerance=SKEW, processing=LIMIT,
                envelope=SPAN, board=BOARD, board_gap=BOARD_GAP, startup=STARTUP),
                device_commands=0, devices=0, models=0, gpu_trials=0)


class Fixed:
    def __init__(self):
        self.value = 10_000 * MS

    def __call__(self):
        return self.value


def ok(text="", **fields):
    return dict(rc=0, stdout=text, stderr="", **fields)


def node(pid, parent, start, plan):
    return dict(pid=pid, ppid=parent, start=start, boot=plan["boot"],
                namespace=plan["namespace"], alive=True)


def fixed_plan(name, run):
    scope = dict(uuid="cpu-fixture", instance="whole", domain="fixture-host",
                 permissions="fixture-reader", range="fixture-contexts",
                 mapping="declared-bridge", source="fixture", supported=True,
                 sees_extra=True, mapped=True, access=True, empty_known=True)
    if name in ("idle_no_support", "unsupported"):
        scope["supported"] = False
    if name == "no_mapping":
        scope["mapped"] = False
    if name == "no_permission":
        scope["access"] = False
    if name == "unknown_range":
        scope["sees_extra"] = False
    if name == "aggregate":
        scope["range"] = "aggregate"
    if name == "ambiguous_empty":
        scope["empty_known"] = False
    phases = POINTS[1:6]
    if name.startswith("ref_"):
        phases = [*phases[:4], "ref1", "window", "ref2", "ref3"]
    return dict(kind="service", fixture=True, run=run, scope=scope, expected_workers=1,
                port=24128, role="compute", boot="fixed-epoch", namespace="fixture-guest",
                memory="absent" if name == "pid_only" else "separate",
                phases=phases, work_limit_ns=10_000 * MS,
                requests={phase: 2 if phase == "window" else 1 for phase in phases})


class Fixture:
    """Script only the external boundary. All predicates and sends are production."""
    def __init__(self, spec, run, *, cut=False):
        self.spec, self.name, self.cut = spec, spec["case"], cut
        self.plan = fixed_plan(self.name, run)
        self.clock = Fixed() if spec["clock"] == "fixed" else None
        self.sent, self.reaps, self.launched = [], 0, False
        self.foreign, self.proc = None, None
        self.foreign_survived = None
        if self.name in {"fallback_exit", "fallback_timeout"}:
            self.diagnostic = lambda: ok("412\n")

    def inject(self, event):
        phase, kind = event["phase"], event["kind"]
        if self.spec.get("location") == [phase, kind]:
            fault = self.spec["fault"]
            if fault == "cut":
                require(self.cut, "cut only in isolated child")
                os._exit(73)
            return fault
        if kind == "ready" and self.name in {"late", "on_time"}:
            self.clock.value += SKEW + int(self.name == "late")
        if phase == "ready" and kind == "committed" and self.name in {"slow_commit", "on_time"}:
            self.clock.value += LIMIT + int(self.name == "slow_commit")
        if (phase, kind, self.name) in {("terminal", "committed", "last_expired"),
                                       ("post", "committed", "post_expired")}:
            self.clock.value += LIMIT + 1
        if phase == "ready" and kind == "raw" and event["data"]["source"] == "owner":
            if self.name in {"full", "partial"}:
                return self.name
            if self.name == "receipt_gap":
                return "omit"
            if self.name == "cpu_write":
                time.sleep(.94)
        if phase == "ready" and kind == "intent" and self.name == "write_intent":
            return "full"
        if phase == "exit" and kind == "intent" and self.name == "reap_unwritten":
            return "full"
        if kind == "close" and self.name in {"close_missing", "close_failed"}:
            return "omit" if self.name == "close_missing" else "failed"

    def launch(self):
        self.launched = True
        name = self.name
        if name == "startup_crash":
            raise ChildProcessError("startup fixture")
        if name in {"startup_edge", "startup_limit"}:
            self.clock.value += STARTUP + int(name == "startup_limit")
        if self.clock:
            self.root, self.leaf = node(100, 7, 23, self.plan), node(42, 100, 40, self.plan)
        else:
            self._launch_cpu()
        self.binding = self._binding()
        if name == "broken_handshake":
            self.binding["role"] = "other"
        if name == "cpu_exit":
            self._close_cpu()
        if name == "no_ready_tick":
            return ok(payload=deepcopy(self.binding))
        return ok(payload=deepcopy(self.binding),
                  received_ns=self.clock() if self.clock else self.received)

    def _binding(self):
        scope = self.plan["scope"]
        root, leaf = self.root, self.leaf
        if self.proc is not None:
            root, leaf = self._tree_cpu()
        host = dict(pid=412, start=18, boot="fixture-host-epoch", namespace="fixture-origin",
                    scope=scope)
        return dict(tree=[leaf, root], worker=leaf, target=leaf, root=root,
                    handle_live=True, port=self.plan["port"], responder=root, role="compute",
                    scope=scope, host=host, bridge=scope["mapping"], run=self.plan["run"])

    def _snapshot(self, phase, side):
        n = self.name
        if phase in {"idle", "post"}:
            return ok(payload=dict(scope=self.plan["scope"], empty=not (
                n == "exit_residue" and phase == "post")))
        value = deepcopy(self._binding())
        if phase != "ready":
            return ok(payload=value)
        if n == side + "_error" or n == "unreadable":
            raise PermissionError("snapshot")
        if n == "broken_tree":
            value["tree"][0]["ppid"] += 1
        if n == "start_time_inversion":
            value["tree"][0]["start"] = 1
        if n in {"pid_reuse", "generation_change"} and side == "after":
            value["tree"][0]["start"] += 1
        if n in {"root_changed", "root_substitution"}:
            value["tree"][-1]["start"] -= 1
        if n == "wrong_namespace":
            value["tree"][0]["namespace"] = "elsewhere"
        if n in {"child_exit", "vanishing"} and side == "after":
            value["tree"] = []
        if n == "split_snapshot" and side == "after":
            value["tree"][-1]["ppid"] += 1
        if n in {"stale", "stale_port"}:
            value["responder"] = dict(value["root"], pid=66)
        if n == "wrong_run":
            value["run"] += "-stale"
        if n == "incorrect_role":
            value["role"] = "sibling"
        if n == "wrong_worker":
            value["target"] = dict(value["worker"], pid=43)
        if n == "leaf_boot":
            value["tree"][0]["boot"] += "-new"
        if n == "missing_handle":
            value["handle_live"] = False
        return ok(payload=value)

    def _owner(self, phase):
        n = self.name
        scope = deepcopy(self.plan["scope"])
        if phase in {"idle", "post"}:
            if (n, phase) in {("post_residue", "post"), ("idle_busy", "idle")}:
                return ok("412\n", scope=scope)
            if n == "idle_error" and phase == "idle":
                raise FileNotFoundError("reader")
            if n == "idle_exit_support" and phase == "post":
                scope["supported"] = False
            return ok(scope=scope)
        subject = deepcopy(self.binding["host"])
        text = "412\n"
        if phase == "terminal" and n == "terminal_empty":
            text = ""
        if phase == "period-1":
            if n == "cpu_thread":
                raise SystemExit(2)
            if n == "cpu_hang":
                time.sleep(.94)
        if phase == "ready":
            text = {"empty": "", "multiple": "412\n701\n", "unmapped": "13\n",
                    "invalid_pid": "42?\n", "duplicate": "412\n412\n",
                    "duplicate_host": "412\n412\n", "host_collision": "42\n",
                    "extra_column": "412,123\n", "header": "pid\n412\n", "blank": "\n",
                    "invalid_utf8": b"412\n\xff\n", "zero_pid": "0\n"}.get(n, text)
            if n == "cpu_intruder":
                text += str(self.foreign.pid) + "\n"
            if n in {"timeout", "fallback_timeout"}:
                raise subprocess.TimeoutExpired("fixture", .1, output=b"412")
            if n == "internal_timeout":
                raise TimeoutError("injected")
            if n == "query_error":
                raise OSError("query")
            if n == "missing_command":
                raise FileNotFoundError("fixture")
            if n == "worker_dead":
                raise SystemExit(2)
            if n == "fallback_exit":
                raise subprocess.CalledProcessError(1, "fixture", stderr=b"unavailable")
            if n == "side_effect":
                return dict(rc=0, stdout=text, stderr="warning", subject=subject, scope=scope)
            if n == "no_result":
                return None
            if n in {"wrong_uuid", "other_device"}:
                scope["uuid"] += "-other"
            if n == "wrong_instance":
                scope["instance"] = "slice"
            if n == "host_permission":
                scope["permissions"] = "unknown"
            if n == "mismatched_scope":
                scope["domain"] = "guest"
            if n == "host_reuse":
                subject["start"] += 1
        return ok(text, scope=scope, subject=subject)

    def read(self, phase, source):
        n = self.name
        if source == "board":
            value = {"psi_excess": 10_001, "psi_edge": 10_000}.get(n, 40)
            board = dict(psi_full_ppm=value, board_mib=248, unsafe=n == "unsafe_board")
            if n == "board_missing":
                board.pop("board_mib")
            if n == "unknown_safety":
                board.pop("unsafe")
            return ok(scope=self.plan["scope"], payload=board)
        if source in ("before", "after"):
            return self._snapshot(phase, source)
        if source == "owner":
            return self._owner(phase)
        require(source == "memory", "source")
        text, subject, scope = "412,128\n", deepcopy(self.binding["host"]), deepcopy(self.plan["scope"])
        if phase == "ready":
            if n == "aux_timeout":
                raise TimeoutError("optional")
            text = {"no_mib": "412,[N/A]\n", "aux_empty": "", "aux_missing": "412\n",
                    "mib_corrupt": "412,not-a-number\n", "aux_pid": "314,128\n",
                    "aux_columns": "412,128,0\n", "zero_mib": "412,0\n"}.get(n, text)
            if n == "aux_device":
                scope["uuid"] = "second"
            if n == "aux_generation":
                subject["start"] += 1
            if n == "aux_empty_conflict":
                subject["start"] += 1
                text = ""
        return ok(text, subject=subject, scope=scope)

    def _move(self, ns):
        end = self.clock() + ns
        s = self.supervisor
        while min(s.next_board, s.next_period) <= end:
            point = min(s.next_board, s.next_period)
            self.clock.value = max(point, self.clock.value)
            if self.name in {"board_edge", "board_gap"} and point == s.ready + 400 * MS:
                self.clock.value += 200 * MS + int(self.name == "board_gap")
            if self.name == "period_missed" and point == s.next_period:
                self.clock.value += SKEW + 1
                s._require()
            if self.name == "period_late" and point == s.next_period:
                self.clock.value += SKEW + 1
            s.pump()
        self.clock.value = end

    def work(self, phase, dispatch):
        def enqueue():
            self.sent.append(phase)
            return ok(accepted=True)

        def send_one():
            count = len(self.sent)
            try:
                dispatch(enqueue)
            finally:
                if len(self.sent) > count:
                    witness()

        def witness():
            # Independent CPU endpoint witness, durable even if the controller
            # subprocess is then interrupted at the following receipt.
            with (self.supervisor.j.path / "endpoint.log").open("ab") as stream:
                stream.write(phase.encode("ascii") + b"\n")
                stream.flush()
                os.fsync(stream.fileno())
            if self.proc is not None:
                self.proc.stdin.write("item\n")
                self.proc.stdin.flush()
        n = self.name
        if n == "repeat_after_reject" and phase == "window":
            try:
                dispatch(lambda: ok(accepted=False))
            except Rejected:
                send_one()
        send_one()
        if n == "warm_interrupt" and phase == "warm2":
            raise InterruptedError("work")
        if self.clock:
            duration = 1050 if phase == "window" else 50
            if n == "period_collision" and phase.startswith("warm"):
                duration = 750
            if n in {"period_late", "period_missed"} and phase == "window":
                duration = 3100
            self._move(duration * MS)
        else:
            if phase == "window":
                length = .15 if n == "cpu_short" else 4.3
                until = time.monotonic() + length
                while time.monotonic() < until and not self.supervisor.j.first:
                    time.sleep(.005)
        if phase == "window":
            send_one()
        tokens = 100
        if phase == "ref2" and n == "ref_mid":
            tokens = 111
        if phase == "ref3":
            tokens = {"ref_edge": 110, "ref_end": 111, "ref_negative": 89}.get(n, tokens)
        return dict(completed=True, tokens=tokens, allocator_mib=16)

    def reap(self):
        self.reaps += 1
        if self.name == "exit_unknown":
            return ok(reaped=False, early=True)
        if self.name == "no_reap_tick":
            return ok(reaped=True, early=False)
        early = self.name == "exit_early"
        if self.proc is not None:
            early = self.proc.poll() is not None
            self._close_cpu()
        if self.foreign is not None:
            self.foreign_survived = self.foreign.poll() is None
            self.foreign.stdin.close()
            self.foreign.wait(timeout=1)
        return ok(reaped=True, early=early,
                  reaped_ns=self.clock() if self.clock else (time.monotonic_ns() if early else self.reaped))

    def _launch_cpu(self):
        import psutil
        # A logical response channel is declared in the handshake. No sockets.
        leaf = ("import sys,os,json; print(json.dumps([os.getpid(),os.getppid(),"
                "sys.argv[1],int(sys.argv[2])]),flush=True); sys.stdin.read()")
        root = ("import sys,subprocess\n"
                "child=subprocess.Popen([sys.executable,'-B','-S','-c',*sys.argv[1:]],"
                "stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True)\n"
                "try:\n"
                " print(child.stdout.readline().strip(),flush=True)\n"
                " for line in sys.stdin:\n"
                "  if line=='stop\\n': break\n"
                "finally:\n"
                " child.stdin.close(); child.wait(timeout=1)\n")
        self.proc = subprocess.Popen([sys.executable, "-B", "-S", "-c", root, leaf,
                                      self.plan["run"], str(self.plan["port"])],
                                     stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
        line = self.proc.stdout.readline()
        self.received = time.monotonic_ns()
        pid, parent, run, port = json.loads(line)
        require(parent == self.proc.pid and run == self.plan["run"] and
                port == self.plan["port"], "CPU_handshake")
        self._os_root, self._os_leaf = psutil.Process(parent), psutil.Process(pid)
        self.root, self.leaf = self._tree_cpu()
        if self.name == "cpu_intruder":
            self.foreign = subprocess.Popen([sys.executable, "-B", "-S", "-c",
                                             "import sys; sys.stdin.read()"], stdin=subprocess.PIPE)

    def _tree_cpu(self):
        require(self.proc.poll() is None, "exited")
        result = []
        for item in (self._os_root, self._os_leaf):
            require(item.is_running(), "cpu_liveness")
            result.append(node(item.pid, item.ppid(), round(item.create_time() * 1e6), self.plan))
        return tuple(result)

    def _close_cpu(self):
        if self.proc.poll() is None:
            self.proc.stdin.write("stop\n")
            self.proc.stdin.flush()
            require(self.proc.wait(timeout=1.5) == 0, "own_exit")
            self.reaped = time.monotonic_ns()
        self.proc.stdin.close()
        self.proc.stdout.close()
        require(not self._os_root.is_running() and not self._os_leaf.is_running(), "process_residue")


class MissingTick(Supervisor):
    """Simulate a live but unscheduled periodic collector under the actual watchdog."""
    def _loop(self, periodic):
        if periodic:
            self._halt.wait(5)
        else:
            super()._loop(periodic)


def _child(*arguments, timeout=60):
    return subprocess.run([sys.executable, "-B", "-m", "rollout_bench.fault10", *arguments],
                          cwd=lock10.ROOT, timeout=timeout, capture_output=True)


def _attempt(path, spec, *, cut=False):
    fixture = Fixture(spec, path.name, cut=cut)
    controller = MissingTick if fixture.name == "cpu_missing_tick" else Supervisor
    s = controller(path, path.name, fixture.plan, fixture, clock=fixture.clock, inject=fixture.inject)
    fixture.supervisor = s
    start, cpu = time.monotonic_ns(), time.process_time_ns()
    report = s.run()
    return dict(wall_ns=time.monotonic_ns() - start, cpu_ns=time.process_time_ns() - cpu,
                launched=fixture.launched, reaps=fixture.reaps, sent=fixture.sent,
                foreign_survived=fixture.foreign_survived, first=s.j.first,
                immediate=report, io_ns=s.j.io_ns, io_cpu_ns=s.j.cpu_ns)


def _classification(report):
    return ("stop" if not report["passed"] else "mark" if report.get("tags") else "allow")


def _restart(path, spec):
    report = replay(path)
    events, first, issues = _read(path)
    metrics = lock10.read(path / "metrics.local")
    witness = path / "endpoint.log"
    sent = witness.read_text("ascii").splitlines() if witness.is_file() else []
    phases = events[0]["data"]["plan"]["phases"]
    requests = events[0]["data"]["plan"]["requests"]
    expected = [phase for phase in phases for _ in range(requests[phase])][:spec["sent"]]
    accepted = [e for e in events if e["kind"] == "raw" and
                e["data"]["source"] == "dispatch" and e["data"].get("accepted") is True]
    raw = [e for e in events if e["kind"] == "raw"]
    fallback = [e for e in raw if e["data"]["source"] == "fallback"]
    elapsed = [e["data"]["sample"] for e in events if e["kind"] == "elapsed"]
    start = events[0]["at_ns"]
    cut = spec.get("fault") == "cut"
    stable = (metrics["returncode"] == 73 and "missing_close" in report["errors"]
              if cut else metrics["first"] == first and metrics["immediate"] == report)
    # The child that truly died cannot claim to know the exception after its
    # last durable event. Recover the prefix and leave the final cause unknown.
    stage = {p: [e["kind"] for e in events if e["phase"] == p and
                 e["kind"] in ("begin", "valid", "committed") and not e.get("failed")]
             for p in POINTS}
    prefix_ok = True
    if spec["group"] == "receipt":
        phase, kind = spec["location"]
        required = ["begin", "valid", "committed"]
        prefix_ok = (stage[phase] == required[:required.index(kind)] and
                     all(stage[p] == required for p in POINTS[:POINTS.index(phase)]) and
                     (cut or report["reason"] == "storage/" + phase + "/" + kind))
    send_ok = (sent == expected and sent == [e["phase"] for e in accepted] and
               (cut or sent == metrics["sent"]) and
               (not first or all(e["seq"] <= first["through"] for e in accepted)))
    cleanup_ok = (cut or metrics["reaps"] == int(metrics["launched"])) and (
        spec["case"] != "cpu_intruder" or metrics["foreign_survived"] is True)
    fallback_ok = (len(fallback) == 1 and fallback[0]["data"]["rc"] == 0 and first and
                   first["through"] < fallback[0]["seq"] and first["reason"] in
                   {"owner_timeout", "owner_exit"} if spec["case"].startswith("fallback_")
                   else not fallback)
    label = _classification(report)
    reason_ok = report["reason"] in spec["reasons"] if spec["reasons"] else not report["reason"]
    match = (label == spec["expected"] and stable and reason_ok and prefix_ok and send_ok and
             cleanup_ok and fallback_ok and (cut or first is not None or report["passed"]))
    calls = [dict(call=e["data"]["call"], phase=e["phase"], source=e["data"]["source"],
                  start_ns=e["data"]["start_ns"] - start, end_ns=e["data"]["end_ns"] - start,
                  status=e["data"]["error"], lines=e["data"]["lines"], raw=digest(e["data"]))
             for e in raw]
    samples = [dict(x, start=x["start"] - start, due=x["due"] - start, end=x["end"] - start)
               for x in elapsed]
    sync = [x["end"] - x["start"] for x in samples if x["phase"] in phases]
    public = dict(number=path.name, group=spec["group"], case=spec["case"],
                  clock=spec["clock"], expected=spec["expected"], observed=label, matched=bool(match),
                  reason=report["reason"], errors=report["errors"], tags=report.get("tags", []),
                  reason_ok=reason_ok, prefix_ok=prefix_ok, stable=stable, cleanup_ok=cleanup_ok,
                  send_ok=send_ok, fallback_ok=bool(fallback_ok), sent=sent,
                  first_durable=first is not None, cut=cut,
                  first_event=first["through"] if first else None,
                  first_ns=first["at_ns"] - start if first else None,
                  final_seal=bool(events and events[-1]["kind"] == "close"),
                  raw_chain=report["digest"], events=report["events"],
                  calls=report["calls"], returned=report["returned"], unknown=report["unknown"],
                  stage=stage, samples=samples, raw=calls,
                  runtime={k: metrics.get(k) for k in ("wall_ns", "cpu_ns", "io_ns", "io_cpu_ns")},
                  scheduled={k: report.get(k) for k in ("ready_to_cut_ns", "worker_cpu_ns",
                             "envelope_ns", "periodic", "board", "board_gap_ns", "cleanup_ns")},
                  sync_ns=sum(sync), calls_ns=sum(x["end_ns"] - x["start_ns"] for x in calls))
    if spec["case"] == "cpu_intruder":
        public["foreign_survived"] = metrics["foreign_survived"]
    return public


def _legacy(rows):
    index = {r["case"]: r for r in rows}
    old = lock10.read(LEGACY)["examples"]
    require([r["scenario"] for r in old] == MAIN[:10], "legacy names")
    # The old pid_only example actually followed a failed two-field invocation.
    # Stand-alone PID-only classification is a separate fixture.
    return [dict(old=e["scenario"], old_accepted=e["accepted"],
                 tested=("fallback_exit" if e["scenario"] == "pid_only" else e["scenario"]),
                 new=index["fallback_exit" if e["scenario"] == "pid_only"
                           else e["scenario"]]["observed"]) for e in old]


def _timing_edges():
    rows = []
    for offset, processing, distance, expected in [
            (SKEW, LIMIT, PERIOD, True), (SKEW + 1, LIMIT, PERIOD, False),
            (-1, 0, PERIOD, False), (0, LIMIT + 1, PERIOD, False),
            (0, LIMIT, SPAN - LIMIT, True), (0, LIMIT, SPAN - LIMIT + 1, False)]:
        seq = [dict(slot=0, start=0, due=0, end=0),
               dict(slot=1, start=distance + offset, due=distance,
                    end=distance + offset + processing)]
        try:
            timing(seq)
            observed = True
        except Rejected:
            observed = False
        rows.append(dict(offset_ns=offset, processing_ns=processing, distance_ns=distance,
                         expected=expected, observed=observed))
    return rows


def _csv(rows):
    output = io.StringIO(newline="")
    writer = csv.DictWriter(output, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return output.getvalue().encode("utf8")


def _products(rows, plan):
    table, times = [], []
    for row in rows:
        data = {k: row[k] for k in ("number", "group", "case", "clock", "expected", "observed",
                "matched", "reason", "reason_ok", "prefix_ok", "stable", "cleanup_ok", "send_ok", "fallback_ok",
                "first_durable", "final_seal", "events", "calls", "returned", "raw_chain")}
        table.append(dict(data, sends=len(row["sent"]), unknown_calls=len(row["unknown"]),
                          errors="/".join(row["errors"]), tags="/".join(row["tags"])))
        times.append(dict(number=row["number"], case=row["case"], clock=row["clock"],
                    **row["runtime"], **row["scheduled"], sync_ns=row["sync_ns"],
                    summed_call_ns=row["calls_ns"], max_commit_ns=max(
                        (x["end"] - x["start"] for x in row["samples"]), default=None)))
    by_group = {}
    for group in sorted({row["group"] for row in rows}):
        subset = [r for r in rows if r["group"] == group]
        by_group[group] = dict(total=len(subset), matched=sum(r["matched"] for r in subset),
                               observed=dict(Counter(r["observed"] for r in subset)))
    edges = _timing_edges()
    summary = dict(scope="CPU fixtures only", devices=0, gpu_services=0, real_model_calls=0,
                   trials=0, source_lock=lock10.sha(lock10.FROZEN / "observer.json"),
                   expectations=digest(plan), portable=digest(rows),
                   total=len(rows), matched=sum(row["matched"] for row in rows),
                   failed=[r["case"] for r in rows if not r["matched"]], groups=by_group,
                   false_sends=sum(not row["send_ok"] for row in rows),
                   restart_disagreements=sum(not row["stable"] for row in rows),
                   wall_ns=sum(r["runtime"]["wall_ns"] for r in rows),
                   process_cpu_ns=sum(r["runtime"]["cpu_ns"] or 0 for r in rows),
                   io_ns=sum(r["runtime"]["io_ns"] or 0 for r in rows),
                   true_interrupts=sum(r["cut"] for r in rows),
                   live_cpu=len(REAL), legacy=_legacy(rows), edges=edges,
                   all_edges=all(r["expected"] == r["observed"] for r in edges),
                   uninterrupted_exclusivity=False, device_qualified=False)
    return {"faults.csv": _csv(table), "timing.csv": _csv(times),
            "summary.json": lock10.encoded(summary)}


def _local_recheck(plan):
    root = LOCAL / "matrix"
    return [_restart(root / f"u{i:03}", spec) for i, spec in enumerate(plan["cases"], 1)]


def run():
    lock10.verify("observer")
    plan = expectations()
    root = LOCAL / "matrix"
    root.mkdir(parents=True, exist_ok=False)
    lock10.publish(PUBLIC / "expectations.json", lock10.encoded(plan))
    for i, spec in enumerate(plan["cases"], 1):
        path = root / f"u{i:03}"
        if spec.get("fault") == "cut":
            start = time.monotonic_ns()
            result = _child("_cut", str(i))
            metrics = dict(returncode=result.returncode, wall_ns=time.monotonic_ns() - start)
        else:
            metrics = _attempt(path, spec)
        lock10.publish(path / "metrics.local", lock10.encoded(metrics))
        if i % 20 == 0 or spec["case"] in REAL:
            print(i, spec["case"], flush=True)
    check = _child("_recheck", timeout=600)
    require(check.returncode == 0, "fresh interpreter recheck")
    rows = lock10.read(root / "rechecked.local")
    lock10.publish(PUBLIC / "receipts.json.gz", gzip.compress(canonical(rows), mtime=0))
    for name, data in _products(rows, plan).items():
        lock10.publish(PUBLIC / name, data)
    verify(False)


def verify(local=False):
    lock10.verify("observer")
    plan = expectations()
    require(lock10.read(PUBLIC / "expectations.json") == plan, "expectation drift")
    rows = json.loads(gzip.decompress((PUBLIC / "receipts.json.gz").read_bytes()))
    require(len(rows) == len(plan["cases"]), "count")
    for i, (row, spec) in enumerate(zip(rows, plan["cases"]), 1):
        require(row["number"] == f"u{i:03}" and all(spec[k] == row[k] for k in
                ("case", "group", "clock", "expected")), "case")
        require(row["returned"] == len(row["raw"]) and
                all(x["start_ns"] <= x["end_ns"] for x in row["raw"]), "time")
        if row["observed"] != "stop":
            samples = [s for s in row["samples"] if s["phase"] not in ("idle", "post")]
            require(timing(samples) == row["scheduled"]["envelope_ns"] and row["final_seal"]
                    and not row["first_durable"] and not row["unknown"], "pass")
        if row["matched"]:
            require(row["observed"] == row["expected"] and len(row["sent"]) == spec["sent"]
                    and row["stable"] and row["prefix_ok"] and row["cleanup_ok"] and row["send_ok"]
                    and row["fallback_ok"] and row["reason_ok"] and
                    (row["reason"] in spec["reasons"] if spec["reasons"] else not row["reason"]),
                    "positive")
    if local:
        require(_local_recheck(plan) == rows, "private replay differs")
    for name, data in _products(rows, plan).items():
        require((PUBLIC / name).read_bytes() == data, "derivative " + name)
    report = lock10.read(PUBLIC / "summary.json")
    print(report["matched"], "/", report["total"], report["failed"], report["groups"])
    return report


def main(args):
    if args == ["plan"]:
        print(json.dumps(expectations(), indent=2))
    elif args == ["run"]:
        run()
    elif args in (["verify"], ["verify-local"]):
        verify(args == ["verify-local"])
    elif args == ["_recheck"]:
        lock10.verify("observer")
        lock10.publish(LOCAL / "matrix/rechecked.local",
                       lock10.encoded(_local_recheck(expectations())))
    elif len(args) == 2 and args[0] == "_cut":
        lock10.verify("observer")
        i = int(args[1])
        require(i > 0, "case index")
        spec = expectations()["cases"][i - 1]
        require(spec.get("fault") == "cut", "only cut allowed")
        _attempt(LOCAL / "matrix" / f"u{i:03}", spec, cut=True)
    else:
        raise SystemExit("plan | run | verify | verify-local")


if __name__ == "__main__":
    main(sys.argv[1:])
