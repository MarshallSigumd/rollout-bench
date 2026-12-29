"""Boundaries of analysis-only gates. No inference."""
import unittest
from rollout_bench.comparisons7 import effect,bound


class ComparisonTests(unittest.TestCase):
    def test_lengths(self):
        def f(k):
            return bound("arrival","mixed_c8","short7","span",k)
        self.assertEqual(f("p95_64"),("<=",.85))
        self.assertEqual(f("p95_128"),("<=",1.1))
        self.assertEqual(f("ready_latency_ms_p95"),("<=",1.05))
        self.assertIsNone(f("p95_step_ms"))
        self.assertIsNone(f("first_p95"))

    def test_paired_not_unpaired(self):
        def side(k,n):
            return dict(job=k,n=str(n),flags="",reverse="False",day="01",pos="1")
        def run(v):
            result,_=effect([dict(a=side(i,a),b=side(i,b)) for i,(a,b) in enumerate(v)],"a","b","n",False)
            return result
        self.assertEqual(run([(1,1),(10,5),(11,100)])["estimate"],1)
        self.assertEqual(run([(1,0),(0,0)])["quantity"],"positive_over_zero")
        self.assertEqual(run([(0,0)])["quantity"],"both_zero")
