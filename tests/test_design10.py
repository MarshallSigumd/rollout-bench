"""No question bank, formal draw, experiment output, model or device access."""
from dataclasses import replace
from fractions import Fraction as F
import unittest
from unittest.mock import patch

from rollout_bench import design10_matrix as m, design10_work as w, design10_rules as r


class Design(unittest.TestCase):
    def test_bad_assignment(self):
        with self.assertRaisesRegex(ValueError, "assignment"):
            m.inspect((), (0, 0, 1, 2))

    def test_bad_wait_balance(self):
        dummy = [(m.ARMS,) * 4] * 2
        with self.assertRaisesRegex(ValueError, "wait/condition"):
            m.inspect(dummy, (0, 2, 3, 1))

    def test_bad_rows(self):
        with self.assertRaisesRegex(ValueError, "duplicate"):
            m.inspect([(m.ARMS,) * 4] * 2, (0, 1, 2, 3))

    def test_crossed_blind(self):
        labels = m.blind_layout()
        for name in ("long_tool", "partial7"):
            self.assertEqual(sorted(x["labels"] for row in labels for x in row if x["load"] == name),
                             ["AB", "AB", "BA", "BA"])

    def test_costs(self):
        ledger = m.costs()
        self.assertEqual(ledger["base"]["tests"], 80)
        self.assertEqual(ledger["additional"]["services"], 16)
        self.assertEqual(ledger["all"]["projected_seconds_excluding_new_observation"], [3909.6, 5061.6])

    def test_release_requires_external_proof(self):
        self.assertFalse(any(r.eligibility().values()))
        kw = dict(approved=True, capability=True, cal=True, mechanism=True, aa_complete=True,
                  aa_confirm=True, questions_frozen=True, dev_pass=True, p4_ready=True, process_mib=True)
        self.assertTrue(all(r.eligibility(**kw).values()))
        self.assertFalse(any(r.eligibility(shared_failure=True, **kw).values()))
        for key in ("mechanism", "aa_complete", "dev_pass", "process_mib", "questions_frozen"):
            route = r.eligibility(**{**kw, key: False})
            self.assertTrue(route["p4"])
            self.assertFalse(route["confirm"])
        self.assertTrue(r.eligibility(**{**kw, "p4_ready": False})["confirm"])


class Work(unittest.TestCase):
    def test_synthetic_tokenization(self):
        values = w.template_fixture()
        self.assertFalse(values["native_tokenizer_verified"])
        self.assertEqual(len(values["synthetic_lengths"]), 16)

    def test_fixed_geometry_and_content(self):
        args = w.simulation()
        result = w.contract(*args)
        self.assertEqual((result["calls"], result["output"]), (16, 2048))
        args[2][0]["second"][0] += 1
        self.assertNotEqual(result["generated_sha256"], w.contract(*args)["generated_sha256"])
        args[2][0]["second"].pop()
        with self.assertRaises(ValueError):
            w.contract(*args)

    def test_tool_contract(self):
        for key, value in (("wait_ms", 1), ("seed", (0, 1)), ("followup", []), ("full_blocks", (36, 49)),
                           ("prompt", []), ("tool", []), ("budgets", (63, 193)), ("first", [])):
            with self.subTest(field=key):
                args = w.simulation()
                args[2][0][key] = value
                with self.assertRaises(ValueError):
                    w.contract(*args)

    def test_duplicate_input(self):
        args = w.simulation(long_tool=True)
        self.assertEqual(w.contract(*args)["geometry"]["within"], [512] * 4)
        with self.assertRaises(ValueError):
            w.geometry(args[0])

    def test_eos_and_limit(self):
        for n, expected in ((18, 50), (34, 51), (50, 52)):
            obs = [99] * n
            self.assertEqual(w.seam([20] * 64, obs, 99), (obs, expected))
            self.assertEqual(w.seam([99] * 64, obs, 99), (obs[1:], expected - 1))
        self.assertEqual(w.price(1280), 128)
        with self.assertRaises(ValueError):
            w.price(1281)
        with self.assertRaises(ValueError):
            w.seam([99] * 64, [20], 99)

    def test_screen_guard(self):
        self.assertEqual(w.fixture_screen()["real_questions_screened"], 0)
        invalid = (w.REVISION, "train", 488, "fixture", "")
        with self.assertRaisesRegex(ValueError, "source"):
            w.candidate_reason(invalid, set(), set(), True)
        with patch.object(w, "_calculator", side_effect=ValueError("implementation error")):
            with self.assertRaisesRegex(ValueError, "implementation error"):
                w.candidate_reason((w.REVISION, "test", 488, "fixture", ""), set(), set(), True)

    def test_known_missing(self):
        for event, expected_some, expected_both in (
            (True, [16, 16], [0, 16]), (False, [0, 16], [0, 0]), (None, [0, 16], [0, 16])
        ):
            d = w.bounds([event, None] * 16)
            self.assertEqual(d["at_least_one"]["range"], expected_some)
            self.assertEqual(d["both"]["range"], expected_both)
        self.assertEqual(len(w.denominator_fixture()["ternary_truth_table"]), 9)
        with self.assertRaises(ValueError):
            w.bounds([True] * 31)

    def test_parse_and_readers(self):
        self.assertFalse(w.answer("#### 12", 192, "12")["usable"])
        self.assertTrue(w.answer("#### 13", 12, "12")["usable"])
        self.assertFalse(w.answer("test\n#### 12", 15, "12")["single_line"])
        self.assertEqual(w.answer("12", 4, "12")["verdict"], "format")
        self.assertIsNone(w.answer(None, None, "12"))
        self.assertEqual(w.adjudicate("wrong", "correct"), "uncertain")
        self.assertEqual(w.adjudicate("correct", None), "missing")
        self.assertEqual(w.turns(["wrong"] * 32, ["uncertain"] * 32)["first_only"], 32)


class Statistics(unittest.TestCase):
    def test_drift(self):
        points = [(2, 100), (4, 89), (10, 110)]
        d = r.drift(points)
        self.assertEqual(d["tail"], F(1, 10))
        self.assertEqual(d["middle"], F(89 * 2, 205) - 1)
        self.assertTrue(d["flagged"] and d["stable"])
        self.assertEqual(r.adjusted(4, 89, points), 100)
        self.assertTrue(r.calibration([(True, points)] * 3))
        self.assertFalse(r.calibration([(True, points)] * 2))
        self.assertFalse(r.calibration([(True, points)] * 2 + [(False, points)]))

    def test_aa_ratio_direction(self):
        services = [dict(safe_complete=True, off_off_zero=True, clean=i > 0, partial7=(98, 100),
                         long_tool=(102, 100), partial_delta=-i) for i in range(4)]
        self.assertTrue(r.placebo(services)["confirmation"])
        for s in services:
            s["partial7"] = (100, 98)
        self.assertFalse(r.placebo(services)["confirmation"])
        self.assertTrue(r.placebo(services)["development"])
        self.assertEqual(r.placebo(services)["noise"], F(3, 2))
        services[0]["off_off_zero"] = False
        with self.assertRaises(ValueError):
            r.placebo(services)

    def test_latest_and_weight(self):
        a, b, e = r.fixture(0)
        self.assertEqual(a.latest(), (13, [6, 7]))
        self.assertEqual(r.p95((0, 0, 1, 1, 2, 2, 6, 9)), F(159, 20))
        with self.assertRaises(ValueError):
            r.pair(a, replace(b, identities=b.identities[::-1]), e)
        with self.assertRaises(ValueError):
            r.pair(a, replace(b, audited=False), e)

    def test_primary_threshold(self):
        a, b, e = r.fixture(0)
        good = r.pair(a, b, e)
        self.assertTrue(good["success"])
        self.assertEqual((good["measured"]["net"], good["shadow"]["net"]), (256, 16))
        self.assertTrue(r.pair(a, replace(b, steps=108), e)["success"])
        self.assertFalse(r.pair(a, replace(b, steps=109), e)["success"])
        self.assertFalse(r.pair(a, replace(b, hits=(432,) + (448,) * 7), e)["success"])
        self.assertFalse(r.pair(*r.fixture(0, "rotate"))["success"])

    def test_versions_and_invalid_shadow(self):
        a, b, e = r.fixture(0)
        for field in ("common_before_split", "off_taken", "off_first_gap", "no_other_copy",
                      "on_same_generation_contiguous", "feasible"):
            self.assertFalse(r.pair(a, b, replace(e, **{field: False}))["success"])
        invalid = r.pair(a, b, replace(e, feasible=False, off_refill=None))
        self.assertIsNone(invalid["shadow"])
        self.assertFalse(r.pair(a, b, replace(e, off_refill=(128,) * 8))["success"])

    def test_zero_and_transfer(self):
        a, b, e = r.fixture(0)
        double_zero = r.pair(replace(a, hits=(576,) * 8), replace(b, hits=(576,) * 8), e)
        self.assertFalse(double_zero["success"])
        self.assertIsNone(double_zero["reduction"])
        self.assertFalse(r.guards([double_zero], "fixed")["passed"])
        result = r.transfer([0, 16] * 4, [16, 0] * 4)
        self.assertEqual((result["C_over_G"], result["net"], result["max_extra"]), (1, 0, 16))
        self.assertIsNone(r.transfer([0] * 8, [16] * 8)["C_over_G"])

    def test_denominator_and_effect(self):
        unopened = r.phase("dev", ["not_run"] * 4)
        self.assertIsNone(unopened["rate"])
        runs = r.synthetic_phase(4, 3)
        self.assertTrue(r.phase("dev", runs, noise=255)["passed"])
        self.assertFalse(r.phase("dev", runs, noise=256)["passed"])
        self.assertFalse(r.phase("dev", r.synthetic_phase(4, 2), noise=0)["passed"])
        partial = r.phase("dev", runs[:3] + ["missing"], noise=0)
        self.assertEqual(partial["rate"], F(3, 4))
        self.assertFalse(partial["passed"])

    def test_protections(self):
        for field, value in (("extra", 9), ("extra_last", 9), ("first_ratio", F(106, 100)),
                             ("second_ratio", F(106, 100)), ("reduction", F(101, 100))):
            runs = r.synthetic_phase(4, 4)
            for i in range(1 if field.startswith("extra") else 4):
                runs[i][1][field] = value
            self.assertFalse(r.phase("dev", runs, noise=0)["passed"], field)

    def test_confirmation_direction(self):
        self.assertTrue(r.phase("confirm", r.synthetic_phase(16, 12))["passed"])
        self.assertFalse(r.phase("confirm", r.synthetic_phase(16, 11))["passed"])
        self.assertFalse(r.phase("confirm", r.synthetic_phase(16, 16, True))["passed"])
        bad = r.synthetic_phase(16, 12)
        for i in range(0, 16, 2):
            bad[i][0]["saved"] = 0
        self.assertFalse(r.phase("confirm", bad)["passed"])

    def test_service_resampling(self):
        stats = r.sensitivity([1, 2, 3, 4], [True] * 4, [0, 0, 1, 1])
        self.assertEqual(stats["repetitions"], 256)
        self.assertEqual(stats["direction"], [F(3, 2), F(7, 2)])
        self.assertEqual(r.quantile([0, 10], F(1, 40)), F(1, 4))
        self.assertEqual(r.half_tail(4, 3), F(5, 16))
        self.assertEqual(r.half_tail(16, 12), F(2517, 65536))
        self.assertIsNone(r.sensitivity([1, 2, 3, None], [True] * 4, [0] * 4)["interval"])


if __name__ == "__main__":
    unittest.main()
