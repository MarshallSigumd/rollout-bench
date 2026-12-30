import unittest
from rollout_bench.actual10_refs import tails


class ReferenceTest(unittest.TestCase):
    def test_ref(self):
        calls = [dict(case="four",turn=1,history_tokens=0,history_refill_tokens=0,end_ms=i,group=i//4)
                 for i in range(16)]
        self.assertIsNone(tails(calls)["last_return_step"])
        self.assertEqual(tails(calls)["slowest"], "3")
        calls[0]["case"] = "fixed0"
        with self.assertRaises(ValueError):
            tails(calls)
