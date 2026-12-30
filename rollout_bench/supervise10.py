"""Service-independent outer supervisor. No instrument is selected by default.

Every adapter method returning evidence returns a raw dict (rc, stdout, stderr,
and metadata). A service may enqueue work only through the supplied dispatch.
See docs/round10-observer.md for the adapter contract and qualification limits.
"""
from __future__ import annotations

from fractions import Fraction
import threading
import time

from .observe10 import (MS, PERIOD, SKEW, LIMIT, SPAN, BOARD, BOARD_GAP, STARTUP,
                        DRAIN, Rejected, Journal, _read, audit, decide, digest,
                        identity, parse_table, require, support)


def _reason(error):
    return str(error) if isinstance(error, Rejected) else type(error).__name__


def _serial(rows):
    return sorted(rows, key=lambda d: (d["start"], d["slot"]))


def timing(samples):
    """Use unrounded controller nanoseconds, including the final publication."""
    ordered = _serial(samples)
    for sample in ordered:
        require(0 <= sample["start"] - sample["due"] <= SKEW, "late_start")
        require(0 <= sample["end"] - sample["start"] <= LIMIT, "late_commit")
    intervals = [b["end"] - a["start"] for a, b in zip(ordered, ordered[1:])]
    require(all(0 <= v <= SPAN for v in intervals), "coverage_gap")
    return max(intervals, default=0)


def gap(start, end, times):
    data = [start, *sorted(x for x in times if start <= x <= end), end]
    return max(b - a for a, b in zip(data, data[1:]))


def disturbance(works, board):
    """Board readings are separate from owner and allocator memory."""
    tags, refs, gaps = set(), [], {}
    times = []
    for row in board:
        item = row.get("payload", {})
        if item.get("unsafe") is not False:
            raise Rejected("unsafe")
        if row["error"] or any(type(item.get(k)) is not int or item[k] < 0
                               for k in ("board_mib", "psi_full_ppm")):
            tags.add("board_missing")
            continue
        times.append(row["end_ns"])
        if item["psi_full_ppm"] > 10_000:
            tags.add("psi")
    for work in works:
        phase = work["phase"]
        gaps[phase] = gap(work["start"], work["end"], times)
        if gaps[phase] > BOARD_GAP:
            tags.add("board_gap")
        if phase.startswith("ref"):
            value = work.get("tokens")
            if type(value) is int and value > 0 and work["end"] > work["start"]:
                refs.append((work["start"] + work["end"],
                             Fraction(value, work["end"] - work["start"])))
    if any(w["phase"].startswith("ref") for w in works):
        if len(refs) == 3 and refs[0][0] < refs[1][0] < refs[2][0]:
            (a, first), (b, middle), (c, last) = refs
            interp = first + (last - first) * Fraction(b - a, c - a)
            if abs(last / first - 1) > Fraction(1, 10):
                tags.add("end_drift")
            if abs(middle / interp - 1) > Fraction(1, 10):
                tags.add("mid_drift")
        else:
            tags.add("reference_missing")
    return sorted(tags), gaps


def eligible(previous, *, confirmation=False, current_memory_available=None):
    """Call before each new attempt, supplying every prior service in this domain."""
    reports = [replay(path) for path in previous]
    return all(x["passed"] for x in reports) and (
        not confirmation or current_memory_available is True)


def admit(plan, previous, *, review=None, confirmation=False, current_memory_available=None):
    """A supporting document, exact scope and an external approval are prerequisites.

    The trusted caller supplies the review authority and the complete previous
    attempt registry. No CLI in this release grants authority for real devices.
    """
    support(plan)
    require(plan.get("fixture") is not True and callable(review) and
            review(plan) is True, "incremental_review_required")
    require(not confirmation or plan["memory"] == "separate", "confirmation_memory")
    require(eligible(previous, confirmation=confirmation,
                     current_memory_available=current_memory_available), "environment_closed")
    return True


class Supervisor:
    """One attempt. The service handle stays inside the adapter, never a query PID."""
    def __init__(self, path, attempt, plan, backend, *, clock=None, inject=None,
                 previous=None, review=None, confirmation=False, current_memory_available=None):
        self.fake = clock is not None
        self.now = clock if self.fake else time.monotonic_ns
        self.j = Journal(path, attempt, plan, now=self.now, inject=inject)
        self.backend, self.plan = backend, self.j.plan
        self.admission = (previous, review, confirmation, current_memory_available)
        self.ready = self.binding = self.cut = None
        self.next_period = self.next_board = None
        self._lock = threading.RLock()
        self._watch_stop = threading.Event()
        self._halt = threading.Event()
        self._workers = {}
        self._cpu = 0
        self._live_jobs = []
        self.opened, self.checked, self.works, self.board = {}, [], [], []
        self.awaiting_reader = {}
        self._slots = 0
        self._active = None
        self._count = 0
        self._reaping = False

    def _bounded(self, fn, deadline, *, cleanup=False):
        """Bound even a reader that ignores its own timeout. Reap only our workers."""
        if self.fake:
            result = fn()
        else:
            box = {}

            def invoke():
                start = time.thread_time_ns()
                try:
                    box["result"] = fn()
                except BaseException as exc:
                    box["error"] = exc
                finally:
                    with self._lock:
                        self._cpu += time.thread_time_ns() - start

            thread = threading.Thread(target=invoke, daemon=True)
            self._live_jobs.append(thread)
            thread.start()
            while thread.is_alive():
                require(self.now() <= deadline, "deadline")
                if not cleanup and self.j.first:
                    raise Rejected("latched")
                thread.join(.005)
            if "error" in box:
                raise box["error"]
            result = box["result"]
        require(self.now() <= deadline, "deadline")
        return result

    def _run_worker(self, name, task):
        def loop():
            cpu = time.thread_time_ns()
            try:
                task()
            except BaseException as exc:
                self.j.stop(name + "/" + _reason(exc))
            finally:
                if not self._halt.is_set() and not self._watch_stop.is_set():
                    self.j.stop(name + "/died")
                with self._lock:
                    self._cpu += time.thread_time_ns() - cpu
        thread = threading.Thread(target=loop, name="r10-" + name, daemon=True)
        thread.start()
        self._workers[name] = thread

    def _watch(self):
        while not self._watch_stop.wait(.005) and not self.j.first:
            self._poll()

    def _poll(self):
        now = self.now()
        pending = self.j.pending
        if pending is not None and now - pending > LIMIT:
            self.j.stop("write_timeout")
        with self._lock:
            if any(now > due + SKEW for due in self.awaiting_reader.values()):
                self.j.stop("late_first_reader")
            if any(now - t > LIMIT for t in self.opened.values()):
                self.j.stop("inflight_timeout")
            if self.next_period is not None and (self.cut is None or self.next_period <= self.cut):
                if now > self.next_period + SKEW:
                    self.j.stop("period_missing")
        for name, worker in list(self._workers.items()):
            if not self._halt.is_set() and not worker.is_alive():
                self.j.stop(name + "/died")
        require(not self.j.first, "latched")

    def _require(self):
        try:
            self._poll()
        except BaseException as exc:
            self.j.stop(_reason(exc))
            raise

    def _check(self, phase, due):
        """The initial, periodic, synchronous and final checks use one code path."""
        start = self.now()
        with self._lock:
            self._slots += 1
            slot = self._slots
            self.opened[slot] = start
            self.awaiting_reader[slot] = due
            if phase.startswith("period-"):
                require(self.next_period == due, "period_drift")
                self.next_period += PERIOD
        try:
            self.j.append("begin", phase, slot=slot, start=start, due=due)
            require(0 <= start - due <= SKEW, "late_start")
            rows = {}
            sources = ["before", "owner", "after"]
            if phase not in ("idle", "post") and self.plan["memory"] == "separate":
                sources.append("memory")
            for source in sources:
                def reader():
                    if source == "before":
                        with self._lock:
                            if self.now() > self.awaiting_reader.pop(slot) + SKEW:
                                self.j.stop("late_first_reader")
                    return self.backend.read(phase, source)
                rows[source] = self.j.capture(phase, source, reader, meta=dict(slot=slot))
                if source == "before" and rows[source]["start_ns"] > due + SKEW:
                    self.j.stop("late_first_reader")
                if source == "owner":
                    # Seal any known ownership error before collecting supplemental
                    # diagnostics. A later good snapshot cannot reopen submissions.
                    row = rows[source]
                    raw = parse_table(row, mib=False)
                    if raw["error"]:
                        self.j.stop("owner_" + str(raw["error"]))
                    elif row.get("scope") != self.plan["scope"]:
                        self.j.stop("owner_scope")
                    elif phase in ("idle", "post"):
                        if raw["pids"]:
                            self.j.stop("nonempty_" + phase)
                    elif not raw["pids"]:
                        self.j.stop("empty_active")
                    elif len(raw["pids"]) != 1:
                        self.j.stop("multiple")
                    elif raw["pids"] != [self.binding["host"]["pid"]] or (
                            row.get("subject") != self.binding["host"]):
                        self.j.stop("unmapped")
                if source == "memory" and rows[source].get("subject") is not None:
                    if rows[source]["subject"] != self.binding["host"]:
                        self.j.stop("aux_conflict")
                if source in ("before", "after"):
                    row = rows[source]
                    if row["error"]:
                        self.j.stop("snapshot_" + source)
                    elif phase not in ("idle", "post"):
                        try:
                            identity(self.plan, row["payload"])
                            require(row["payload"] == self.binding, "changed_" + source)
                        except Exception as exc:
                            self.j.stop(_reason(exc))
            tables = {"owner": parse_table(rows["owner"], mib=False)}
            if "memory" in rows:
                tables["memory"] = parse_table(rows["memory"])
            self.j.append("parse", phase, slot=slot, tables=tables)
            try:
                if "memory" in rows:
                    require(rows["memory"].get("subject") in (None, self.binding["host"]),
                            "aux_conflict")
                verdict = decide(self.plan, phase, self.binding, rows)
            except Exception as exc:
                self.j.stop(_reason(exc))
                self.j.append("denied", phase, slot=slot, reason=_reason(exc))
                raise
            value = self.j.append("valid", phase, slot=slot, verdict=verdict,
                                  calls={k: v["call"] for k, v in rows.items()})
            require(value["verdict"]["verdict"] in {"allow", "mark"}, "invalid_decision")
            self.j.append("committed", phase, slot=slot, validation=digest(value))
            # The decision has now been reread. The timing receipt is an extra
            # fence, never authority for a late commit.
            end = self.now()
            sample = dict(slot=slot, start=start, due=due, end=end, phase=phase)
            timing([sample])
            with self._lock:
                if phase not in ("idle", "post"):
                    timing([x for x in self.checked if x["phase"] != "idle"] + [sample])
                self.checked.append(sample)
                self.opened.pop(slot)
            self.j.append("elapsed", phase, sample=sample)
            return sample
        except BaseException as exc:
            self.j.stop(_reason(exc))
            raise

    def _sync(self, phase, due, *, cleanup=False):
        if not cleanup:
            self._require()
        return self._bounded(lambda: self._check(phase, due), due + SKEW + LIMIT,
                             cleanup=cleanup)

    def _pulse(self, due):
        row = self.j.capture("board", "board", lambda: self.backend.read("board", "board"),
                             meta={"due": due})
        if row.get("payload", {}).get("unsafe") is not False:
            raise Rejected("unsafe")
        if row.get("scope") != self.plan["scope"]:
            raise Rejected("board_scope")
        self.board.append(row)

    def _advance(self, periodic):
        with self._lock:
            due = self.next_period if periodic else self.next_board
            if self.cut is not None and due > self.cut:
                return False
            if self.now() < due:
                return False
            if not periodic:
                self.next_board += BOARD
        if periodic:
            self._check("period-" + str((due - self.ready) // PERIOD), due)
        else:
            self._pulse(due)
        return True

    def _loop(self, periodic):
        while not self.j.first:
            if not self._advance(periodic):
                if self._halt.wait(.002):
                    # A slot exactly at terminal is still due.
                    while self._advance(periodic):
                        pass
                    return

    def pump(self):
        """The deterministic driver advances both clocks through these same slots."""
        require(self.fake, "only_fixed_clock")
        while min(self.next_period, self.next_board) <= self.now():
            self._advance(self.next_period <= self.next_board)
        self._require()

    def _dispatch(self, phase, enqueue):
        def checked_enqueue():
            require(self._active == phase, "phase_closed")
            require(self._count < self.plan["requests"][phase], "work_limit")
            self._count += 1
            return enqueue()

        def submit():
            self._require()
            return self.j.guarded(checked_enqueue)

        try:
            require(phase == self._active and phase is not None, "unauthorized_send")
            self._require()
            row = self.j.capture(phase, "dispatch", submit)
            require(row["error"] is None and row.get("accepted") is True, "dispatch")
            self._require()
        except BaseException as exc:
            # The adapter must not be able to catch this and submit again.
            self.j.stop(_reason(exc))
            raise

    def _exercise(self, phase):
        due = self.now()
        self._sync(phase, due)
        self._require()
        self._count = 0
        self._active = phase
        start = self.now()
        try:
            dispatch = lambda enqueue: self._dispatch(phase, enqueue)
            reply = self._bounded(lambda: self.backend.work(phase, dispatch),
                                  start + self.plan["work_limit_ns"])
        finally:
            self._active = None
        end = self.now()
        self._require()
        require(reply.get("completed") is True, "work_incomplete")
        require(self._count == self.plan["requests"][phase], "work_count")
        record = dict(phase=phase, start=start, end=end, tokens=reply.get("tokens"),
                      allocator_mib=reply.get("allocator_mib"))
        self.works.append(record)
        self.j.append("work", phase, work=record)
        return end

    def _drain(self):
        with self._lock:
            self.cut = self.now()
        self._halt.set()
        deadline = time.monotonic_ns() + DRAIN
        for name in ("periodic", "board"):
            if name in self._workers:
                t = self._workers[name]
                t.join(max(0, deadline - time.monotonic_ns()) / 1e9)
                if t.is_alive():
                    self.j.stop(name + "/unreaped")
        for t in self._live_jobs:
            if t.is_alive():
                t.join(max(0, deadline - time.monotonic_ns()) / 1e9)
                if t.is_alive():
                    self.j.stop("reader_unreaped")

    def _finish(self):
        self._watch_stop.set()
        for t in [*self._workers.values(), *self._live_jobs]:
            if t.is_alive():
                t.join(.01)
                if t.is_alive():
                    self.j.stop("unreaped")
        if any(t.is_alive() for t in [*self._workers.values(), *self._live_jobs]):
            return  # no seal with a writer outstanding
        self.j.close()

    def _launch(self):
        begin = self.now()
        row = self._bounded(lambda: self.j.capture("startup", "launch", self.backend.launch),
                            begin + STARTUP)
        require(not row["error"] and row["end_ns"] - begin <= STARTUP, "startup")
        # R comes exclusively from the returned ready handshake, never from owner data.
        self.ready = row.get("received_ns")
        require(type(self.ready) is int and row["start_ns"] <= self.ready <= row["end_ns"],
                "ready_clock")
        self.binding = row["payload"]
        identity(self.plan, self.binding)
        self.j.append("ready", "startup", anchor=self.ready, begin=begin, call=row["call"])
        self.next_period, self.next_board = self.ready + PERIOD, self.ready
        if not self.fake:
            self._run_worker("periodic", lambda: self._loop(True))
            self._run_worker("board", lambda: self._loop(False))
        else:
            self.pump()
        self._sync("ready", self.ready)

    def run(self):
        started = False
        if not self.fake:
            self._run_worker("watchdog", self._watch)
        try:
            require(self.plan["run"] == self.j.attempt and self.plan["kind"] == "service", "plan")
            require(self.plan["phases"] and len(set(self.plan["phases"])) ==
                    len(self.plan["phases"]), "work_plan")
            if self.plan.get("fixture") is not True:
                previous, review, confirm, memory = self.admission
                require(previous is not None and not self.fake and self.j._inject is None,
                        "production_registry")
                admit(self.plan, previous, review=review, confirmation=confirm,
                      current_memory_available=memory)
                self.j.append("admitted", "outer", previous=len(previous), confirmation=confirm,
                              memory=memory, scope=digest(self.plan["scope"]))
            support(self.plan)
            self._sync("idle", self.now())
            self._require()
            started = True
            self._launch()
            for phase in self.plan["phases"]:
                end = self._exercise(phase)
            self._sync("terminal", end)
            self._active = None
        except BaseException as exc:
            self.j.stop(_reason(exc))
        finally:
            self._active = None
            self._drain()
            if started:
                try:
                    if self.j.first and getattr(self.backend, "diagnostic", None):
                        # A *separate* optional diagnostic, never a substitute for ready.
                        self._bounded(lambda: self.j.capture("diagnostic", "fallback",
                                      self.backend.diagnostic, meta={"first": self.j.first}),
                                      self.now() + LIMIT, cleanup=True)
                except BaseException as exc:
                    self.j.stop(_reason(exc))
                try:
                    self._cleanup()
                except BaseException as exc:
                    self.j.stop(_reason(exc))
                    # A broken writer can prevent even the cleanup intent from
                    # being published. Still release only the retained handle.
                    if not self._reaping:
                        try:
                            self._bounded(self._reap_once, self.now() + DRAIN, cleanup=True)
                        except BaseException:
                            pass
            try:
                self._finish()
            except BaseException as exc:
                self.j.stop(_reason(exc))
        return replay(self.j.path)

    def _reap_once(self):
        with self._lock:
            require(not self._reaping, "duplicate_reap")
            self._reaping = True
        return self.backend.reap()

    def _cleanup(self):
        # Only the adapter's retained launch handle may be used. Never pass an
        # observed process ID to shutdown, even when ownership failed.
        start = self.now()
        stop = lambda: self.j.capture("exit", "reap", self._reap_once)
        row = self._bounded(stop, start + DRAIN, cleanup=True)
        require(not row["error"] and row.get("reaped") is True, "cleanup")
        if row.get("early") is not False:
            self.j.stop("early_exit")
        anchor = row.get("reaped_ns")
        require(type(anchor) is int and row["start_ns"] <= anchor <= row["end_ns"], "reap_clock")
        self._sync("post", anchor, cleanup=True)
        if not self.j.first:
            self._require()
            require(not self.opened, "inflight")
        tags, gaps = disturbance(self.works, self.board)
        self.j.append("finish", "outer", cut=self.cut, cleanup_start=start,
                      cleanup_end=self.now(), worker_cpu_ns=self._cpu, tags=tags, gaps=gaps)


def _recompute(events):
    """Rebuild authority from durable records, not a sealed summary bit."""
    plan = events[0]["data"]["plan"]
    support(plan)
    require(plan["kind"] == "service" and plan["run"] == events[0]["attempt"], "run")
    by_kind = {}
    for e in events:
        by_kind.setdefault(e["kind"], []).append(e)

    def only(kind, phase=None, source=None):
        matches = [e for e in by_kind[kind] if (phase is None or e["phase"] == phase)
                   and (source is None or e["data"]["source"] == source)]
        require(len(matches) == 1, "cardinality_" + kind)
        return matches[0]

    if plan.get("fixture") is not True:
        admitted = only("admitted")
        permit = admitted["data"]
        require(admitted["seq"] < only("begin", "idle")["seq"] and
                permit["scope"] == digest(plan["scope"]) and type(permit["previous"]) is int and
                permit["previous"] >= 0 and (not permit["confirmation"] or
                (permit["memory"] is True and plan["memory"] == "separate")), "admission")
    ready = only("ready")["data"]
    launch = only("raw", "startup", "launch")
    startup = launch["data"]
    binding = startup["payload"]
    identity(plan, binding)
    anchor = ready["anchor"]
    require(startup["start_ns"] <= anchor <= startup["end_ns"] and
            startup["received_ns"] == anchor and not startup["error"] and
            ready["call"] == startup["call"] and 0 <= anchor - ready["begin"] <= STARTUP, "R")
    finish = only("finish")["data"]
    cut = finish["cut"]
    expected = ["idle", "ready", *plan["phases"], "terminal", "post"]
    periodic = ["period-" + str(n) for n in range(1, (cut - anchor) // PERIOD + 1)]
    require([e["phase"] for e in by_kind["begin"] if not e["phase"].startswith("period-")]
            == expected, "check_order")
    require([e["phase"] for e in by_kind["begin"] if e["phase"].startswith("period-")]
            == periodic, "period_slots")
    samples, tags, allowed = {}, set(), {}
    previous = 0
    for phase in expected + periodic:
        begin, parse, valid, committed, elapsed = [
            only(kind, phase) for kind in ("begin", "parse", "valid", "committed", "elapsed")]
        sample = elapsed["data"]["sample"]
        require(sample["phase"] == phase and all(sample[k] == begin["data"][k]
                for k in ("slot", "start", "due")) and
                all(t["data"]["slot"] == sample["slot"] for t in (parse, valid, committed)),
                "slot")
        require(begin["seq"] < parse["seq"] < valid["seq"] < committed["seq"] < elapsed["seq"]
                and sample["start"] <= begin["at_ns"] <= committed["at_ns"]
                <= sample["end"] <= elapsed["at_ns"], "receipt_order")
        require(committed["data"]["validation"] == digest(valid["data"]), "receipt")
        sources = ["before", "owner", "after"]
        if phase not in {"idle", "post"} and plan["memory"] == "separate":
            sources.append("memory")
        rows = {}
        last = begin["seq"]
        for source in sources:
            intent, raw = only("intent", phase, source), only("raw", phase, source)
            require(last < intent["seq"] < raw["seq"] < parse["seq"] and
                    intent["data"]["meta"]["slot"] == sample["slot"], "raw_order")
            rows[source] = raw["data"]
            last = raw["seq"]
        tables = {k: parse_table(rows[k], mib=k == "memory") for k in ("owner", "memory")
                  if k in rows}
        if "memory" in rows:
            require(rows["memory"].get("subject") in (None, binding["host"]), "aux_conflict")
        require(sample["start"] <= rows["before"]["start_ns"] <= sample["due"] + SKEW,
                "reader_anchor")
        require(parse["data"]["tables"] == tables and valid["data"]["calls"] ==
                {k: v["call"] for k, v in rows.items()}, "parse")
        verdict = decide(plan, phase, binding, rows)
        require(verdict == valid["data"]["verdict"], "verdict")
        tags.update(verdict["tags"])
        samples[phase] = sample
        allowed[phase] = elapsed["seq"]
        timing([sample])
        if phase in expected:
            require(previous < begin["seq"], "overlap")
            previous = elapsed["seq"]
    live = [v for k, v in samples.items() if k not in {"idle", "post"}]
    envelope = timing(live)
    require(samples["ready"]["due"] == anchor and
            all(samples[p]["due"] == anchor + i * PERIOD for i, p in enumerate(periodic, 1)),
            "period_anchor")
    works = [e["data"]["work"] for e in by_kind["work"]]
    require([w["phase"] for w in works] == plan["phases"], "work_order")
    sends = [e for e in by_kind["raw"] if e["data"]["source"] == "dispatch"]
    require(all(e["phase"] in plan["phases"] for e in sends), "foreign_send")
    for work in works:
        phase = work["phase"]
        work_event = only("work", phase)
        submitted = [x for x in sends if x["phase"] == phase]
        require(len(submitted) == plan["requests"][phase], "work_count")
        require(all(allowed[phase] < e["seq"] < work_event["seq"] and
                    work["start"] <= e["data"]["start_ns"] <= e["data"]["end_ns"] <= work["end"]
                    and e["data"].get("accepted") is True and not e["data"]["error"]
                    for e in submitted), "send_order")
    reap = only("raw", "exit", "reap")
    require(allowed["idle"] < launch["seq"] and
            samples["terminal"]["due"] == works[-1]["end"] and
            samples["terminal"]["end"] <= cut <= reap["data"]["start_ns"] and
            samples["post"]["due"] == reap["data"]["reaped_ns"] and
            reap["data"]["start_ns"] <= reap["data"]["reaped_ns"] <= reap["data"]["end_ns"] and
            reap["data"]["reaped"] is True and reap["data"]["early"] is False and
            not reap["data"]["error"] and
            finish["cleanup_start"] <= reap["data"]["start_ns"] <=
            samples["post"]["end"] <= finish["cleanup_end"], "exit")
    board = [e["data"] for e in by_kind["raw"] if e["phase"] == "board"]
    intent = [e["data"]["meta"]["due"] for e in by_kind["intent"] if e["phase"] == "board"]
    require(intent == list(range(anchor, cut + 1, BOARD)) and
            all(b["scope"] == plan["scope"] and b["payload"]["unsafe"] is False
                for b in board), "board_slots")
    mark, gaps = disturbance(works, board)
    require(finish["tags"] == mark and finish["gaps"] == gaps, "board_verdict")
    tags.update(mark)
    return dict(tags=sorted(tags), envelope_ns=envelope, board_gap_ns=max(gaps.values()),
                ready_to_cut_ns=cut - anchor, periodic=len(periodic), board=len(board),
                cleanup_ns=finish["cleanup_end"] - finish["cleanup_start"],
                worker_cpu_ns=finish["worker_cpu_ns"])


def replay(path):
    chain = audit(path)
    if chain["passed"]:
        try:
            events, first, issues = _read(path)
            require(not issues and first is None and digest(events[-1]) == chain["digest"], "changed")
            chain.update(_recompute(events))
        except Exception as exc:
            chain.update(passed=False, reason="replay/" + _reason(exc))
    return chain
