import unittest
from rollout_bench.actual10 import envelope, tails, performance


class ActualTest(unittest.TestCase):
    def test_envelope(self):
        a = dict(ns=500,until=800)
        self.assertEqual(envelope(a,dict(ns=3500,until=4500)),4000)
        with self.assertRaises(ValueError):
            envelope(a,dict(ns=600,until=4500))

    def test_tied(self):
        rows = [dict(trajectory=str(i), group=i, turn=2, end_ms=end, first_step=step,
                     history_refill_tokens=16*i) for i,(end,step) in enumerate([(7,3),(6,3),(7,2)])]
        self.assertEqual(tails(rows), dict(last_return_step=3,end_ms=7,slowest="0|2",
                                           last_return_ids="0|1",peak_refill=32))

    def test_weight(self):
        res = performance([(0,2),(2,4),(8,10)], [100,110,140])
        self.assertEqual(res["middle"],0)
