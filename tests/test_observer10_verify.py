"""Negative guards for the post-collection reader, using invented public rows."""
from copy import deepcopy
import unittest

from rollout_bench.observer10_verify import calls
from rollout_bench.observe10 import Rejected


class PrefixTests(unittest.TestCase):
    def setUp(self):
        self.case = dict(case="write_intent", expected="stop", observed="stop", errors=["call_gap"],
                         reason="storage/ready/intent", sent=[], first_durable=True,
                         calls=5, returned=5, unknown=[])
        self.case["raw"] = [dict(call=i, phase=p, source=s, start_ns=i, end_ns=i + 1, status=None)
                            for i, p, s in [(1, "idle", "before"), (2, "idle", "owner"),
                            (3, "idle", "after"), (4, "startup", "launch"), (5, "board", "board"),
                            (7, "exit", "reap"), (8, "post", "before"), (9, "post", "owner"),
                            (10, "post", "after")]]

    def test_tail_is_mandatory(self):
        self.assertEqual(calls(self.case)["diagnostic_tail"], 4)
        for index in range(9):
            bad = deepcopy(self.case)
            bad["raw"].pop(index)
            self.assertRaises(Rejected, calls, bad)
        for change in (dict(observed="allow"), dict(errors=[]), dict(returned=9), dict(sent=["bad"])):
            self.assertRaises(Rejected, calls, dict(self.case, **change))
        for change in (dict(call=6), dict(phase="ready"), dict(source="dispatch"),
                       dict(status="exit"), dict(end_ns=0)):
            bad = deepcopy(self.case)
            bad["raw"][-1].update(change)
            self.assertRaises(Rejected, calls, bad)

    def test_unreturned_separate_from_absent_intent(self):
        other = dict(case="other", raw=self.case["raw"][:5], errors=[], calls=6, returned=5,
                     unknown=[6])
        self.assertIsNone(calls(other))
        self.assertRaises(Rejected, calls, dict(other, unknown=[]))
        self.assertRaises(Rejected, calls, dict(other, unknown=[5]))
        self.assertRaises(Rejected, calls, dict(other, returned=6))
