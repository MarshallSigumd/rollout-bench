"""Cross-check client snapshots with allocation and release events."""

import unittest
from copy import deepcopy

from rollout_bench.live_audit5 import audit_live


def _sample(ns, step, used, progress, phase="scheduled", preemptions=0):
    return dict(ns=ns, age_ms=1.5, step=step, phase=phase, used=used,
                progress=progress, preemptions=preemptions)


def _window():
    # 12 waits outside the first batch. 11 contributes an output before 12
    # ends in step 21. 13 receives its first output after that release.
    steps = [
        dict(ns=100, step=20, active=2, running=1, waiting=1,
             preemptions=0, tasks=[[11, 0, 24]]),
        dict(ns=200, step=21, active=5, running=3, waiting=0,
             preemptions=0, tasks=[[11, 24, 1], [12, 16, 8], [13, 0, 24]]),
        dict(ns=300, step=22, active=2, running=1, waiting=1,
             preemptions=1, tasks=[[13, 24, 1]]),
        dict(ns=400, step=23, active=2, running=1, waiting=0,
             preemptions=0, tasks=[[11, 0, 26]]),
    ]
    done = [
        dict(ns=210, step=21, seed=12, prompt=24, output=1, released=1),
        dict(ns=310, step=22, seed=13, prompt=24, output=2, released=2),
        dict(ns=410, step=23, seed=11, prompt=24, output=3, released=2),
    ]
    samples = [
        None, _sample(75, 19, 0, {}, "released"),
        _sample(102, 20, 2, {"11": 0, "12": 0}),
        _sample(201, 21, 5, {"11": 1, "12": 0, "13": 0}),
        _sample(211, 21, 4, {"11": 2, "13": 0}, "released"),
        _sample(302, 22, 2, {11: 2, 13: 1}, preemptions=1),
        _sample(311, 22, 0, {11: 2}, "released", 1),
        _sample(401, 23, 2, {11: 2}, preemptions=1),
        _sample(411, 23, 0, {}, "released", 1),
    ]
    return samples, steps, done


class AuditLiveTests(unittest.TestCase):
    def test_stale_initial_and_duplicate_reads(self):
        samples, steps, done = _window()
        samples.append(dict(samples[-1], age_ms=20.5))
        got = audit_live(samples, steps, done)
        self.assertEqual(got, dict(live_samples=10, live_missing=1, live_initial=1,
                                   live_scheduled=4, live_released=4, live_distinct=8,
                                   live_used_peak=5, live_age_ms_max=20.5,
                                   live_busy_age_ms_max=1.5))
        missing = audit_live([None, None], steps, done)
        self.assertIsNone(missing["live_age_ms_max"])
        self.assertEqual(missing["live_distinct"], 0)

    def test_bad_read_rejected(self):
        samples, steps, done = _window()
        for number, changes in [
            (1, dict(used=1)), (1, dict(progress={11: 1})),
            (2, dict(progress={11: 0})), (2, dict(progress={11: 0, 12: 1})),
            (2, dict(progress={"11": 0, "011": 0})), (3, dict(age_ms=-1)),
            (3, dict(age_ms=float("nan"))), (3, dict(phase="released")),
            (4, dict(ns=207)), (4, dict(step=22)), (4, dict(used=5)),
            (4, dict(progress={11: 2, 13: 1})), (4, dict(progress={11: 1, 13: 0})),
            (4, dict(progress={11: 2, 12: 1, 13: 0})), (5, dict(preemptions=0)),
            (6, dict(progress={11: 0})), (7, dict(preemptions=2)),
            (8, dict(used=1)), (8, dict(progress={9: 1})),
        ]:
            invalid = deepcopy(samples)
            invalid[number].update(changes)
            with self.subTest(sample=number, changes=changes), self.assertRaises(ValueError):
                audit_live(invalid, steps, done)
        with self.assertRaises(ValueError):
            audit_live(samples + [samples[2]], steps, done)
        with self.assertRaises(ValueError):
            audit_live(samples + [dict(samples[-1], ns=425)], steps, done)

    def test_prefill_chunk_and_multiple_releases_in_one_step(self):
        steps = [
            dict(ns=10, step=1, active=1, running=1, waiting=0,
                 preemptions=0, tasks=[[7, 0, 16]]),
            dict(ns=20, step=2, active=4, running=2, waiting=0,
                 preemptions=0, tasks=[[7, 16, 16], [8, 0, 32]]),
        ]
        done = [dict(ns=t, step=2, seed=s, prompt=32, output=1, released=2)
                for t, s in [(21, 7), (23, 8)]]
        snapshots = [
            _sample(1, 0, 0, {}, "idle"), _sample(20, 2, 4, {7: 0, 8: 0}),
            _sample(22, 2, 2, {8: 0}, "released"), _sample(24, 2, 0, {}, "released"),
        ]
        self.assertEqual(audit_live(snapshots, steps, done)["live_released"], 2)
        snapshots[1]["progress"][7] = 1
        with self.assertRaises(ValueError):
            audit_live(snapshots, steps, done)
