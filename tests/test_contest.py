"""Recompute every contest reference without reading any published solution."""
import hashlib
import math
import unittest

from rollout_bench.contest import LINES, SOURCE, build_contest
from rollout_bench.round3_data import DATA, reward
from test_round3_data import CharacterTokenizer


def first_unity_power():
    # z^4 = -z^2-1. Multiplying a+bz+cz^2+dz^3 by z gives
    # -d+az+(b-d)z^2+cz^3. All four roots are distinct.
    a, b, c, d = 1, 0, 0, 0
    for n in range(1, 7):
        a, b, c, d = -d, a, b-d, c
        if (a, b, c, d) == (1, 0, 0, 0):
            return n
    raise AssertionError("No common power found")


class ContestTests(unittest.TestCase):
    def test_independent_numeric_references(self):
        polynomial = lambda u: (u+4)*(u-1) - (u-3)*(u+6)
        # Equality at three points determines this polynomial of degree at most two.
        self.assertEqual(len({polynomial(u) for u in (-1, 0, 1)}), 1)
        refs = {
            4: sum(196 % n == 0 for n in range(1, 197)),
            80: next(x for x in range(10) if 2**3 * 3**x == 72),
            260: 5**2-3,
            441: polynomial(0),
            349: math.comb(31, 28),
            193: math.isqrt(34**2-(32//2)**2),
            47: first_unity_power(),
            264: next(n for n in range(3, 100) if 2*(n-2)*180 == 13*360),
        }
        self.assertEqual(tuple(refs), LINES)
        tokenizer = CharacterTokenizer()
        tasks = [build_contest(tokenizer, i) for i in range(8)]
        self.assertEqual(len({t["subject"] for t in tasks}), 7)
        self.assertEqual(len({t["unique_id"] for t in tasks}), 8)
        self.assertEqual(len({tuple(t["prompt_ids"]) for t in tasks}), 8)
        for index, t in enumerate(tasks):
            self.assertEqual(t["source"], SOURCE)
            self.assertEqual(t["source_line"], LINES[index])
            self.assertEqual(t["reference"], str(refs[t["source_line"]]))
            self.assertEqual(reward("#### "+t["reference"], t["reference"]), 1)
            text = tokenizer.decode(t["prompt_ids"])
            self.assertTrue(text.startswith("<user>") and text.endswith("</end><assistant>"))
            self.assertEqual(text.count("####"), 1)
            self.assertIn("#### <number>", text)
            self.assertEqual(t["alignment_tokens"], 0)
            self.assertFalse(t["observation_ids"] or t["demonstration_lines"])

    def test_bounds_and_licenses(self):
        for index, target in ((-1, 0), (8, 0), (True, 0), (0, 32), (0, False)):
            with self.assertRaises(ValueError):
                build_contest(CharacterTokenizer(), index, target)
        for name, expected in (
            ("prm800k", "22d61a2226e035da51c56149c3358c36d1f61716435866bc6e6fe0e54c7270db"),
            ("math", "8f6401fb0b1fbfcac17aac8d61e4e1b0d2de9aa190d8aa655fedc5fd783b2ace")
        ):
            raw = (DATA / "contest" / ("LICENSE."+name)).read_bytes().replace(b"\r\n", b"\n")
            self.assertEqual(hashlib.sha256(raw).hexdigest(), expected)
