"""Unit checks. These deliberately do not launch the formal matrix."""
import json
import tempfile
import unittest
from pathlib import Path

from rollout_bench.fault10 import (Fixture, LOCAL, _timing_edges, expectations,
                                  fixed_plan, ok)
from rollout_bench.observe10 import Journal, MS, Rejected, audit, parse_table
from rollout_bench.supervise10 import Supervisor, admit, disturbance, eligible, gap, replay


class ObservationTests(unittest.TestCase):
    def setUp(self):
        LOCAL.mkdir(parents=True, exist_ok=True)
        temp = tempfile.TemporaryDirectory(dir=LOCAL)
        self.addCleanup(temp.cleanup)
        self.path = Path(temp.name) / "unit"

    def test_frozen_counts(self):
        rows = expectations()["cases"]
        self.assertEqual(len(rows), 191)
        self.assertEqual([sum(r["group"] == name for r in rows) for name in
                          ("classification", "identity", "receipt", "extension")],
                         [28, 7, 72, 84])
        self.assertEqual([sum(r["expected"] == result for r in rows[:28])
                          for result in ("allow", "mark", "stop")], [3, 2, 23])
        self.assertTrue(all(r["expected"] == "stop" for r in rows[28:107]))
        self.assertEqual(sum(r.get("fault") == "cut" for r in rows), 24)

    def test_reader_and_veto(self):
        trial = Journal(self.path, "unit", {"kind": "unit"})

        def reader():
            intent = json.loads((self.path / "000002.json").read_bytes())
            self.assertEqual(intent["event"]["kind"], "intent")
            return ok("7, [N/A]\n")

        table = parse_table(trial.capture("x", "unit", reader))
        self.assertEqual((table["pids"], table["missing"]), ([7], ["unsupported"]))
        trial.stop("original")
        trial.capture("x", "diagnostic", lambda: ok("7\n"))
        trial.stop("later")
        trial.close()
        result = audit(self.path)
        self.assertTrue(result["valid"])
        self.assertFalse(result["passed"])
        self.assertEqual(result["reason"], "original")
        self.assertRaises(Rejected, trial.guarded, lambda: self.fail("foreign send"))
        self.assertRaises(FileExistsError, Journal, self.path, "unit", {})

    def test_work_replay(self):
        backend = Fixture(dict(case="unit-service", clock="fixed"), "unit")
        service = Supervisor(self.path, "unit", backend.plan, backend, clock=backend.clock)
        backend.supervisor = service
        report = service.run()
        self.assertTrue(report["passed"], report)
        self.assertEqual(report, replay(self.path))
        self.assertEqual(len(backend.sent), 6)
        self.assertEqual(backend.reaps, 1)
        self.assertFalse(eligible([self.path], confirmation=True))
        self.assertTrue(eligible([self.path], confirmation=True, current_memory_available=True))
        # Damage only this private unit-test copy. The published data stay immutable.
        file = self.path / "000003.json"
        file.write_bytes(file.read_bytes()[:-17])
        self.assertFalse(eligible([self.path]))
        self.assertFalse(replay(self.path)["passed"])

    def test_private_scope(self):
        plan = fixed_plan("unit", "x")
        self.assertRaises(Rejected, admit, plan, [], review=lambda p: True)
        plan.pop("fixture")
        self.assertRaises(Rejected, admit, plan, [])
        plan["memory"] = "absent"
        self.assertRaises(Rejected, admit, plan, [], review=lambda p: True,
                          confirmation=True, current_memory_available=True)
        plan["scope"]["access"] = False
        self.assertRaises(Rejected, admit, plan, [], review=lambda p: True)

    def test_table_separation(self):
        for bad in ("1, 10\n1, 11", "8,??", "0,0", "n/a", "1,2,3", "2,0\n\n"):
            self.assertIsNotNone(parse_table(ok(bad))["error"])
        self.assertEqual(parse_table(ok("9, 0"))["mib"], [0])
        self.assertEqual(parse_table(ok("9"))["missing"], ["missing"])
        self.assertEqual(parse_table(ok("9"), mib=False)["missing"], ["not_requested"])
        self.assertEqual(parse_table(ok(""))["pids"], [])

    def test_integer_limits(self):
        self.assertTrue(all(t["expected"] == t["observed"] for t in _timing_edges()))
        self.assertEqual(gap(10, 900, [1, 11, 123, 500, 1200]), 400)
        works = [{"phase": "test", "start": 1000, "end": 400 * MS + 1000}]
        board = [dict(end_ns=1000, payload=dict(board_mib=1, psi_full_ppm=10000,
                                               unsafe=False), error=None)]
        self.assertFalse(disturbance(works, board)[0])
        works[0]["end"] += 1
        self.assertEqual(disturbance(works, board)[0], ["board_gap"])
        board[0]["payload"].pop("unsafe")
        self.assertRaises(Rejected, disturbance, works, board)


if __name__ == "__main__":
    unittest.main()
