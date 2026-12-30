"""Round-seven correction checks. No inference engine or network required."""
from collections import defaultdict
import csv
import gzip
import json
import unittest

from rollout_bench import errata8 as e


class TestErrata8(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.archive = e.Archive()

    def rows(self, name):
        with (e.DEST/(name+".csv")).open(encoding="utf-8-sig", newline="") as f:
            return list(csv.DictReader(f))

    def test_raw_overlap_and_prices(self):
        filename = "wait-01/attempt-000/raw/291-long_now-E.json.gz"
        raw = json.loads(gzip.decompress(self.archive.bytes(filename)))
        all_rows = defaultdict(list)
        e.attribution("wait", raw, self.archive.plans["long_now"], all_rows)
        fourth, = all_rows["joint"]
        self.assertEqual((fourth["decision"], fourth["candidate"], fourth["submitted"]),
                         (15, 1, 1))
        self.assertEqual((fourth["old_label"], fourth["source"], fourth["L_choice"]),
                         ("L", "early_4", None))
        self.assertEqual((fourth["F"], fourth["D"], fourth["V_price"], fourth["fourth_price"],
                          fourth["L_price"]), (137, 62, 183, 137, 179))
        self.assertEqual((fourth["elapsed"], fourth["actual_first_step"]), (130, 130))
        self.assertEqual([x["decision"] for x in all_rows["interventions"]], [14, 15])
        raw["trace"]["decisions"][15]["detail"]["v7"]["shadow"]["L"] = 1
        with self.assertRaisesRegex(ValueError, "action"):
            list(e.decisions(raw, self.archive.plans["long_now"]))

    def test_choice_and_source(self):
        self.assertEqual(e.select([149, 147, 137], [0, 1, 2], 0, None), ([1, 2], None))
        self.assertEqual(e.select([149, 147, 137], [0, 1, 2], None, None), ([1, 2], 1))
        self.assertEqual(e.select([149], [0], None, 0), ([], 0))
        self.assertEqual(e.classify("tool16", False, True, True), "early_4")
        self.assertEqual(e.classify("G", False, True, True), "policy_G")
        self.assertEqual(e.classify("L_plain", False, False, True), "late_local")

    def test_counts_have_different_denominators(self):
        legacy = self.rows("legacy_L")
        joint = self.rows("joint")
        self.assertEqual((len(legacy), len(joint)), (68, 17))
        self.assertEqual(sum(int(r["L_arm"]) for r in legacy), 26)
        self.assertEqual(sum(r["L_same_submission"] == "1" and r["L_arm"] == "0"
                             for r in legacy), 31)
        self.assertEqual(sum(r["submitted"] == "0" for r in joint), 6)
        self.assertEqual(sum(r["source"] == "early_4" for r in joint), 11)
        actual = self.rows("zero_wait")
        for arm, n in (("E", 1), ("EH", 0)):
            windows = [r for r in actual if r["arm"] == arm]
            self.assertEqual(len(windows), 4)
            self.assertEqual(sum(bool(r["first_vs_V"]) for r in windows), n)

    def test_duration_pairing_and_undefined_ratios(self):
        items = self.rows("time")
        self.assertTrue(all(r["flags"] for r in items))
        values = [float(r["width7_s"])/float(r["sorted7_s"]) for r in items]
        self.assertEqual([round(x, 4) for x in e.ci(values)], [1.0393, 1.0213, 1.1258])
        undefined = self.rows("undefined")
        self.assertEqual(sum(r["quantity"] == "both_zero" for r in undefined), 553)
        self.assertFalse(any(r["ratio"] for r in undefined))
        p1 = [r for r in self.rows("gates") if r["stage"] == "early"]
        self.assertEqual([r["metric"] for r in p1 if r["point"] == "False"],
                         ["output_tokens_s", "second_p95", "history_miss"])

    def test_semantic_and_actual_feedback(self):
        self.assertEqual(e.strict("12\n#### 1", "12"), "incorrect")
        self.assertEqual(e.strict("12", "12"), "format")
        numeric = [r for r in self.rows("feedback") if r["numeric"] == "1"]
        self.assertEqual((len(numeric), len({r["identity"] for r in numeric})), (21, 6))
        pairs = [r for r in self.rows("feedback_pairs") if r["first_reading"] == "wrong"]
        self.assertEqual((len(pairs), sum(r["feedback"] == "incorrect" for r in pairs)), (22, 4))

    def test_hashes_and_decision_rows(self):
        manifest = (e.DEST/"sha256.txt").read_text(encoding="ascii").splitlines()
        for line in manifest:
            h, name = line.split("  ", 1)
            self.assertEqual(e.sha((e.DEST/name).read_bytes()), h)
        with gzip.open(e.DEST/"decisions.csv.gz", "rt", encoding="utf-8-sig", newline="") as src:
            self.assertEqual(sum(1 for _ in csv.DictReader(src)), 9219)
        sample = [dict(a=[1, 2], b={"E": 3})]
        raw = e.csv_bytes(sample, True)
        self.assertEqual(raw, e.csv_bytes(sample, True))
        self.assertEqual(gzip.decompress(raw), e.csv_bytes(sample, False))


if __name__ == "__main__":
    unittest.main()
