"""Portable R9 fault injection. The vLLM CPU integration is tests/smoke9.py."""
from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace as Obj
import unittest

from rollout_bench import protect6, protect9, server9
from rollout_bench.probe5 import _Publisher
from rollout_bench.probe9 import Probe9
from rollout_bench.protect9 import Pending, assert_config9, config9, publish9, read_config9


class Queue(list):
    @property
    def num_free_blocks(self):
        return len(self)

    def get_all_free_blocks(self):
        return self.copy()


def request(seed, ids):
    return Obj(request_id=str(seed), sampling_params=Obj(seed=seed), all_token_ids=ids,
               prompt_token_ids=ids)


class TreatmentTests(unittest.TestCase):
    def setUp(self):
        self.policy = Pending()
        self.blocks = self.policy.blocks = [Obj(block_id=i, ref_cnt=0, block_hash=bytes([i]))
                                             for i in range(7)]
        self.queue = Queue(self.blocks[i] for i in (3, 2, 4, 1, 5, 6))
        for k, path in ((1, [1, 2, 3]), (2, [1, 4, 5])):
            self.policy.finish(request(k, [k] * 49), [self.blocks[i] for i in path], k)

    def test_modes_and_legacy_behavior(self):
        before = [3, 2, 4, 1, 5, 6]
        expected = dict(off=before, original=[6, 5, 3, 4, 2, 1], stable=[6, 3, 2, 4, 1, 5],
                        depth=[6, 3, 5, 2, 4, 1])
        for mode in expected:
            queue = Queue(self.queue)
            result = self.policy.reorder(queue, 3, mode)
            self.assertEqual([b.block_id for b in queue], expected[mode])
            self.assertEqual(result["eligible"], 5)
            self.assertEqual(result["moved"], 0 if mode == "off" else 5)
            if mode in ("off", "original"):
                legacy = protect6.Pending()
                legacy.blocks, legacy.histories = self.blocks, self.policy.histories.copy()
                old_queue = Queue(self.queue)
                old = legacy.reorder(old_queue, 3, mode == "original")
                self.assertEqual(result, dict(old, mode=mode))
                self.assertEqual(queue, old_queue)

    def test_chain_duplicates_rebirth_and_no_eligible(self):
        b = self.blocks
        b[6].block_hash = b[2].block_hash
        b[2].block_hash = b"replacement"
        self.policy.reorder(self.queue, 3, "off")
        # A different copy cannot extend the release policy's original chain.
        self.assertEqual(self.policy.order9["eligible"], [4, 1, 5])
        b[2].block_hash = b[6].block_hash
        b[2].generation = 2
        self.assertEqual(self.policy.reorder(self.queue, 4, "off")["eligible"], 5)
        b[1].block_hash = None
        for mode in ("original", "stable", "depth", "off"):
            g = self.policy.reorder(self.queue, 5, mode)
            self.assertEqual((g["eligible"], g["changed_positions"]), (0, 0))

    def test_expiry_and_acceptance_before_touch(self):
        a = self.policy.reorder(self.queue, 2049, "off")
        self.assertEqual(a["pending"], 2)
        b = self.policy.reorder(self.queue, 2050, "off")
        self.assertEqual((b["pending"], b["eligible"]), (1, 3))
        later = request(21, [2] * 49 + [81])
        self.assertEqual(self.policy.start(later), 2)
        self.assertFalse(self.policy.owners)
        self.assertEqual(self.policy.reorder(self.queue, 2050, "original")["moved"], 0)
        self.assertEqual(self.policy.finish(later, [], 2052), 2)
        self.assertFalse(self.policy.resumed)

    def test_first_identical_history_only(self):
        self.policy.finish(request(3, [1] * 49), self.blocks[1:4], 4)
        self.assertEqual(self.policy.start(request(4, [1] * 50)), 1)
        self.assertEqual(self.policy.owners, [2, 3])
        self.assertIsNone(self.policy.start(request(5, [1] * 48 + [7])))
        self.assertEqual(self.policy.start(request(6, [1] * 51)), 3)

    def test_duplicate_and_live_slot_never_moved(self):
        self.queue.append(self.blocks[1])
        with self.assertRaisesRegex(ValueError, "duplicate"):
            self.policy.reorder(self.queue, 4, "original")
        self.queue.pop()
        self.blocks[6].ref_cnt = 1
        with self.assertRaisesRegex(ValueError, "live"):
            self.policy.reorder(self.queue, 4, "off")
        with self.assertRaisesRegex(ValueError, "mode"):
            self.policy.reorder(self.queue, 4, "typo")


class PublicationTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.probe = Path(tmp.name) / "scheduler.jsonl"
        self.file = self.probe.with_name("config9.json")
        self.live = _Publisher(self.probe.with_name("live.bin"))
        self.addCleanup(self.live.close)

    def test_initial_readback_stale_snapshot_and_reuse(self):
        with self.assertRaisesRegex(ValueError, "live state"):
            publish9(self.probe, "cold", "A0")
        self.live.publish(0, "idle", 0, 0, {})
        self.assertEqual(publish9(self.probe, "cold", "A0"), config9("cold", "A0"))
        with self.assertRaisesRegex(ValueError, "same-salt"):
            publish9(self.probe, "cold", "A1")
        with self.assertRaisesRegex(ValueError, "configuration"):
            read_config9(self.file, "other")
        self.live.publish(1, "scheduled", 1, 0, {})
        with self.assertRaisesRegex(ValueError, "live state"):
            publish9(self.probe, "new", "H1")
        req = Obj(sampling_params=Obj(seed=0), num_output_tokens=0)
        self.live.publish(2, "released", 0, 0, {"unreported": req})
        with self.assertRaisesRegex(ValueError, "live state"):
            publish9(self.probe, "new", "H1")
        self.live.publish(3, "released", 0, 1, {})
        with self.assertRaisesRegex(ValueError, "live state"):
            publish9(self.probe, "new", "H1")
        self.live.publish(4, "released", 0, 0, {})
        self.live._mem[23] ^= 1
        with self.assertRaisesRegex(ValueError, "live state"):
            publish9(self.probe, "new", "H1")
        self.assertEqual(read_config9(self.file, "cold")[0]["mode"], "off")

    def test_readback_mode_and_same_salt_drift(self):
        self.live.publish(0, "idle", 0, 0, {})
        for arm, (client, mode) in protect9.ARMS.items():
            cfg = publish9(self.probe, arm, arm)
            self.assertEqual((cfg["client"], cfg["mode"]), (client, mode))
        cfg, stamp = read_config9(self.file, "AD")
        controller = Obj(_config9=cfg, _stamp9=stamp, _mode9="depth")
        Probe9._verify9(controller, (cfg, stamp))
        for altered in ((cfg, None), (config9("AD", "AS"), stamp)):
            with self.assertRaisesRegex(ValueError, "drift"):
                Probe9._verify9(controller, altered)
        controller._mode9 = "off"
        with self.assertRaisesRegex(ValueError, "drift"):
            Probe9._verify9(controller, (cfg, stamp))
        self.file.write_text(json.dumps(dict(cfg, mode="original")))
        with self.assertRaisesRegex(ValueError, "configuration"):
            read_config9(self.file, "AD")
        with self.assertRaises(ValueError):
            config9("x", "unknown")

    def test_engine_side_cross_salt_and_pool(self):
        with self.assertRaisesRegex(ValueError, "drain"):
            Probe9._open9(Obj(_salts9={"old"}), "old", None)
        with self.assertRaisesRegex(ValueError, "drain"):
            Probe9._open9(Obj(_salts9=set(), _events9=[], _positions={"busy": 1}), "new", None)
        self.assertEqual(server9.flags9(Obj(pool=148, kv_bytes=149 * 196608), "on")[-1],
                         "rollout_bench.protect9.GuardedScheduler")
        for n in (147, 152):
            with self.assertRaises(ValueError):
                server9.flags9(Obj(pool=n, kv_bytes=(n + 1) * 196608), "on")


def trace(arm):
    """Two same-step arrivals, one old hash, one live hit and a second copy."""
    cfg = config9("test", arm)
    mode = cfg["mode"]
    events = []

    def emit(tag, **kw):
        ns = 10 * (len(events) + 1)
        e = dict(event=tag, ns=ns, start_ns=ns - 5, seq=len(events), **kw)
        events.append(e)
        return e

    emit("config", queue=list(range(1, 149)), hashed=[2], group=0, active=[], previous_step=0)
    for k in (0, 1):
        emit("receive", seed=k, id=str(k), prompt=32, budget=1, keys=[1, 2],
             matched=None, pending=[])
        emit("enqueue", seed=k, waiting=list(range(k + 1)))
    emit("before", waiting=[0, 1], running=[])
    for k in (0, 1):
        hits, fresh = ([1], [3]) if k else ([], [1, 2])
        emit("lookup", seed=k, keys=[1], copies=[[[1, 1]]] if k else [[]],
             slots=hits, versions=hits)
        begin = emit("touch", seed=k, slots=hits, versions=hits, refs=hits, after=[2] if k else [])
        emit("take", seed=k, free=148 - 2*k, waiting=[] if k else [1], slots=fresh,
             versions=[1]*len(fresh), evicted=[] if k else [2],
             refs=[0]*len(fresh), after=[1]*len(fresh))
        emit("complete", seed=k, start=k, slots=fresh, keys=[1, 2][k:], versions=[1]*len(fresh))
        alloc = emit("allocate", seed=k, hits=hits, fresh=fresh, tokens=32 - 16*k,
                     success=True, free_before=148 - 2*k, free=146 - k)
        alloc["start_ns"] = begin["start_ns"] - 1
    emit("execute", first=[0, 1], waiting=[], running=[0, 1])
    rows = [dict(event="step", ns=events[-1]["ns"] + 1, step=1, active=3, usable=148, free=145,
                 tasks=[[0, 0, 32], [1, 16, 16]], running=2, waiting=0, scheduled=48,
                 prefill=48, decode=0, replay=0, replay_prefill=0, preemptions=0, preempted=[],
                 allocated=3, evicted=1, evicted_same=0, hits_live=1, hits_idle=0,
                 blocks=[[0, [], [1, 0], [0]], [1, [1], [2], []]],
                 probe9=dict(config=cfg, events=events.copy(), active=[0, 1]))]
    for k in (0, 1):
        zero = [3, 1] if k else [2]
        eligible = [2, 3, 1] if k else [2]
        queue = list(range(4, 149)) + eligible
        moved = [] if mode == "off" else eligible
        release = emit("release", seed=k, mode=mode, slots=[1, 2 + k], versions=[1, 1],
                       refs=[2 - k, 1], after=[1 - k, 0], zero=zero, queue=queue,
                       before=queue.copy(), pending=list(range(k + 1)), eligible=eligible,
                       moved=moved, guard_ns=1, freed_ns=events[-1]["ns"] + 7)
        guard = dict(turn=1, mode=mode, enabled=mode != "off", pending=k + 1,
                     eligible=len(eligible), moved=len(moved), changed_positions=0,
                     head_changed=0, free=len(queue))
        rows.append(dict(event="done", ns=release["ns"] + 1, step=1, id=str(k), seed=k,
                         status="FINISHED_LENGTH_CAPPED", prompt=32, output=1, budget=1,
                         cached=16*k, resume_cached=0, resume_gain=0, prefill=32 - 16*k,
                         decode=0, replay=0, replay_prefill=0, preemptions=0, released=k+1,
                         guard6=guard, probe9=dict(config=cfg, events=[release],
                                                  active=[] if k else [1])))
    return deepcopy(rows)


def raw(rows):
    return dict(cache_salt="test", steps="\n".join(map(json.dumps, rows)))


class EvidenceTests(unittest.TestCase):
    def test_reference_trace_and_faults(self):
        for arm in protect9.ARMS:
            report = assert_config9(raw(trace(arm)), arm)
            self.assertEqual((report["versions"], report["waiting_takes"]), (3, 1))
        for expected, observed in (("A1", "A0"), ("A0", "A1"), ("H0", "H1"), ("A0", "H0")):
            with self.assertRaisesRegex(ValueError, "configuration"):
                assert_config9(raw(trace(observed)), expected)
        rows = trace("A0")
        rows[-1]["probe9"]["config"] = config9("test", "A1")
        with self.assertRaisesRegex(ValueError, "drift"):
            assert_config9(raw(rows), "A0")
        for name, field, value in (
            ("config", "active", [4]), ("config", "hashed", []),
            ("receive", "start_ns", 0), ("receive", "keys", [1]),
            ("enqueue", "waiting", [88]), ("before", "running", [0]),
            ("lookup", "slots", [1]), ("lookup", "copies", [[[2, 0]]]),
            ("touch", "after", [2]), ("take", "versions", [1, 2]),
            ("take", "waiting", []), ("take", "slots", [1, 1]),
            ("take", "free", 149), ("complete", "keys", [1, 4]),
            ("complete", "seq", 0), ("allocate", "success", False),
            ("allocate", "start_ns", 1),
            ("execute", "first", [1, 0]), ("execute", "ns", 1),
            ("release", "refs", [1, 1]), ("release", "zero", [1, 2]),
            ("release", "mode", "original"), ("release", "queue", []),
            ("release", "eligible", []), ("release", "versions", [2, 1]),
        ):
            rows = trace("A0")
            target = next(e for r in rows for e in r["probe9"]["events"] if e["event"] == name)
            target[field] = value
            with self.subTest(event=name, field=field), self.assertRaises(ValueError):
                assert_config9(raw(rows), "A0")

    def test_live_ownership_and_hard_limits(self):
        rows = trace("A0")
        data = raw(rows)
        sample = dict(step=1, ns=rows[0]["ns"] + 1, phase="scheduled", used=3,
                      preemptions=0, progress={"0": 0, "1": 0})
        base = dict(step=0, ns=1, phase="idle", used=0, preemptions=0, progress={})
        data["trace"] = dict(base=base, decisions=[dict(sample=sample)])
        assert_config9(data, "A0")
        sample["progress"] = {"0": 0, "foreign": 0}
        with self.assertRaises(ValueError):
            assert_config9(data, "A0")
        sample["progress"] = {"0": 0, "8": 0}
        with self.assertRaisesRegex(ValueError, "provenance"):
            assert_config9(data, "A0")
        rows[0]["probe9"]["events"][1]["budget"] = 2017
        with self.assertRaisesRegex(ValueError, "geometry"):
            assert_config9(raw(rows), "A0")


if __name__ == "__main__":
    unittest.main()
