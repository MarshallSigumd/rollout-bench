"""Counterbalancing, admission budgets, durable whole groups and closed receipts."""
import json
import unittest
from collections import Counter, defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from rollout_bench.bench import json_file
from rollout_bench.engine6 import ORIGINAL, bracket
from rollout_bench.loads6 import catalog6
from rollout_bench.plans5 import CONFIG, MODELS5
from rollout_bench.study3 import digest, load, save
from rollout_bench.study5 import sha
from rollout_bench.study6 import execute, inputs, record, remaining, schedule


ARMS = {"baseline", "kv", "span", "affinity", "adaptive", "wave", "cohort", "tide"}


def small_design():
    return dict(phase="formal", jobs=[dict(name="tiny", model="qwen", first=100,
                starts=1, repeats=2, blocks=[dict(cases=["four", "grouped"],
                                                 arms=["cohort", "tide"])])])


class TestCampaign(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.design = json.loads((CONFIG/"round6_campaign.json").read_bytes())
        cls.runs = schedule(cls.design)

    def test_formal_and_pilot_counts_with_identical_reference_seeds(self):
        self.assertEqual(len(self.runs), 55)
        self.assertCountEqual(self.design["sequence"], self.runs.keys())
        windows = 0
        for name, job in self.runs.items():
            order = [item for group in job["groups"] for item in group]
            windows += len(order)
            self.assertEqual(len({x[3] for x in order}), len(order))
            self.assertEqual(job["id"], name)
            wrapped = bracket(job["model"], order)
            self.assertEqual(wrapped[1:-1], order)
            ref = "fanout_c32" if job["model"] == "qwen3b" else "four"
            for row, tag in ((wrapped[0], "before"), (wrapped[-1], "after")):
                self.assertEqual(row, (91, ref, "affinity", tag+"-"+ref+"-affinity", tag))
        self.assertEqual(windows, 2112)
        pilot = schedule(json.loads((CONFIG/"round6_pilot.json").read_bytes()))
        self.assertEqual(sum(len(g) for j in pilot.values() for g in j["groups"]), 44)
        self.assertEqual(inputs("formal").keys()-inputs("pilot").keys(), {"tide.py"})

    def test_reversals_cover_groups_as_well_as_arms(self):
        for spec in self.design["jobs"]:
            series = spec["name"]
            repeats = defaultdict(list)
            starts = [job for job in self.runs.values() if job["series"] == series]
            self.assertEqual(len(starts), spec["starts"])
            for job in starts:
                for group in job["groups"]:
                    rep, name = group[0][:2]
                    for r, c, arm, label, role in group:
                        self.assertEqual((r, c, label, role), (rep, name, f"{r:03d}-{c}-{arm}", "test"))
                        repeats[rep].append((name, arm))
            self.assertEqual(sorted(repeats), list(range(spec["first"], spec["first"]+spec["repeats"])))
            expected = [(c, a) for b in spec["blocks"] for c in b["cases"] for a in b["arms"]]
            for order in repeats.values():
                self.assertCountEqual(order, expected)
            pairs = sorted(repeats)
            for i in range(len(pairs)//2):
                self.assertEqual(repeats[pairs[i]], repeats[pairs[-1-i]][::-1], series)

    def test_each_core_arm_occupies_each_position_twice(self):
        positions = defaultdict(Counter)
        for job in self.runs.values():
            if job["series"] != "core":
                continue
            for group in job["groups"]:
                self.assertEqual({a for _, _, a, _, _ in group}, ARMS)
                for i, (_, name, arm, _, _) in enumerate(group):
                    positions[name, i][arm] += 1
        self.assertEqual(len(positions), 8*8)
        for counts in positions.values():
            self.assertEqual(counts, {arm: 2 for arm in ARMS})

    def test_original_geometry_and_repetition_counts(self):
        p = json.loads((ORIGINAL/"protocol.json").read_bytes())
        cases = catalog6()
        starts = defaultdict(set)
        self.assertEqual(MODELS5["qwen"]["pool"], 148)
        self.assertEqual(MODELS5["qwen3b"]["pool"], 1536)
        self.assertEqual(MODELS5["qwen3b"]["shape"], [8192, 32, 4096])
        for model in ("qwen", "qwen3b"):
            plans = load(ORIGINAL/(model+".json.gz"))
            for job in self.runs.values():
                if job["model"] != model or not (job["series"] == "core" or job["series"].startswith("large-")):
                    continue
                for group in job["groups"]:
                    name = group[0][1]
                    starts[model, name].add(job["id"])
                    self.assertEqual({r[2] for r in group}, ARMS)
                    self.assertEqual(cases[name], p["cases"][name])
                    self.assertEqual(digest(plans[name]), p["plans"][model][name])
                    if name in ("mixed_c32", "long_c32", "tool_c32"):
                        expected = {"mixed_c32": (64, 32768), "long_c32": (32, 49152),
                                    "tool_c32": (64, 57344)}[name]
                        self.assertEqual((sum(len(s["budgets"]) for s in plans[name]),
                                          sum(sum(s["budgets"]) for s in plans[name])), expected)
        self.assertEqual(len(starts), 16)
        for (model, name), launches in starts.items():
            primary = name in ("shared_c32", "mixed_c32", "tool_c32", "long_c32")
            self.assertEqual(len(launches), 16 if model == "qwen" else 4 if primary else 2)

    def test_invalid_schedules(self):
        for key, value in (("starts", 0), ("starts", 3), ("repeats", 1),
                           ("blocks", [dict(cases=["four"], arms=["tide", "tide"])]),
                           ("blocks", [dict(cases=["four", "four"], arms=["tide"])])):
            design = small_design()
            design["jobs"][0][key] = value
            with self.subTest(key=key, value=value), self.assertRaises(ValueError):
                schedule(design)


class TestRestart(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.design = small_design()
        self.job = schedule(self.design)["tiny-00"]
        self.groups = self.job["groups"]
        self.folder = self.root/self.job["id"]

    def attempt(self, number=0, offset=0, count=None, closed=False):
        dest = self.folder/f"attempt-{number:03d}"
        (dest/"raw").mkdir(parents=True)
        order = bracket("qwen", [x for g in self.groups[offset:] for x in g])
        json_file(dest/"manifest.json", dict(order=order))
        rows = []
        for _, _, _, label, _ in order[:count]:
            path = dest/"raw"/(label+".json.gz")
            save(path, {"requests": [{"error": None}]})
            rows.append(dict(window=label, sha=sha(path)))
        if closed:
            json_file(dest/"finished.json", dict(rows=rows))
        return dest

    def test_resume_after_incomplete_group_preserves_old_attempt(self):
        self.assertEqual(remaining(self.job, self.folder), (0, 0, False))
        original = self.attempt(count=4)  # reference, both arms of A and one arm of B
        self.assertIsNone(record(original))
        self.assertEqual(remaining(self.job, self.folder), (1, 1, False))
        frozen = self.root/"frozen"
        frozen.mkdir()
        save(frozen/"qwen.json.gz", {})
        protocol = dict(design=self.design, sources=inputs("formal"), jobs=schedule(self.design))
        json_file(frozen/"protocol.json", protocol)
        with patch("rollout_bench.study6.launch") as launch, patch("builtins.print"):
            execute(self.root, [])
            launch.assert_called_once()
            _, _, _, dest, order, _ = launch.call_args.args
            self.assertEqual(dest, self.folder/"attempt-001")
            self.assertEqual(order, bracket("qwen", [x for g in self.groups[1:] for x in g]))
        self.assertEqual(len(list((original/"raw").iterdir())), 4)
        self.attempt(number=1, offset=1, count=4)
        self.assertEqual(remaining(self.job, self.folder), (2, 2, False))
        self.attempt(number=2, offset=2, closed=True)
        self.assertEqual(remaining(self.job, self.folder), (4, 3, True))
        with patch("rollout_bench.study6.launch") as launch, patch("builtins.print"):
            execute(self.root, [])
            launch.assert_not_called()

    def test_reject_protocol_drift_before_any_launch(self):
        frozen = self.root/"frozen"
        frozen.mkdir()
        for changed in ("sources", "order", "sequence"):
            protocol = dict(design=small_design(), sources=inputs("formal"), jobs=schedule(self.design))
            if changed == "sources":
                protocol["sources"]["tide.py"] = "changed"
            elif changed == "order":
                protocol["jobs"]["tiny-00"]["groups"][0].reverse()
            else:
                protocol["design"]["sequence"] = ["tiny-00", "tiny-00"]
            json_file(frozen/"protocol.json", protocol)
            with self.subTest(changed=changed), patch("rollout_bench.study6.launch") as launch:
                with self.assertRaisesRegex(ValueError, "protocol drift|invalid sequence"):
                    execute(self.root, [])
                launch.assert_not_called()

    def test_unclosed_all_groups_still_need_a_reference_launch(self):
        self.attempt(count=9)
        self.assertEqual(remaining(self.job, self.folder), (4, 1, False))
        self.attempt(number=1, offset=4, closed=True)
        self.assertEqual(remaining(self.job, self.folder), (4, 2, True))

    def test_bad_unclosed_capture_invalidates_the_whole_group(self):
        dest = self.attempt(count=4)
        bad = dest/"raw"/(self.groups[1][1][3]+".json.gz")
        for payload in ({"requests": []}, {"requests": [{"error": "failed"}]}, {}):
            save(bad, payload)
            self.assertEqual(remaining(self.job, self.folder), (1, 1, False))
            bad.unlink()
        bad.write_bytes(b"invalid gzip")
        self.assertEqual(remaining(self.job, self.folder), (1, 1, False))

    def test_closed_receipt_detects_order_truncation_and_bytes_changed(self):
        dest = self.attempt(closed=True)
        receipt = record(dest)
        self.assertEqual(len(receipt["rows"]), 10)
        for rows in (receipt["rows"][:-1], receipt["rows"][::-1]):
            json_file(dest/"finished.json", dict(rows=rows))
            with self.assertRaisesRegex(ValueError, "receipt mismatch"):
                remaining(self.job, self.folder)
        json_file(dest/"finished.json", receipt)
        path = dest/"raw"/(self.groups[0][1][3]+".json.gz")
        path.write_bytes(path.read_bytes()[:-1])
        with self.assertRaisesRegex(ValueError, "changed capture"):
            remaining(self.job, self.folder)

    def test_no_attempt_gap_or_restart_after_a_closed_launch(self):
        self.attempt(number=1)
        with self.assertRaisesRegex(ValueError, "attempt gap"):
            remaining(self.job, self.folder)
        self.attempt(number=0, closed=True)
        with self.assertRaisesRegex(ValueError, "repetition after successful launch"):
            remaining(self.job, self.folder)


if __name__ == "__main__":
    unittest.main()
