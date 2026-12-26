"""Offline tests for the holdout split and answer-protocol comparison."""

import json
import os
import runpy
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from rollout_bench.round3_audit import verify_plan
from rollout_bench.round3_data import DATA, TEST_LINES, _records
from rollout_bench.round4_data import HELDOUT_LINES, freeze4, heldout, plan_for4
from rollout_bench.study3 import digest, plan_for


class CharTokenizer:
    eos_token_id = ord("~")

    def encode(self, text, *, add_special_tokens):
        assert not add_special_tokens
        return list(map(ord, text))

    def apply_chat_template(self, messages, *, tokenize, add_generation_prompt):
        assert not tokenize and add_generation_prompt
        return "".join(f"<{m['role']}>{m['content']}~" for m in messages) + "<assistant>"

    @staticmethod
    def decode(tokens):
        return "".join(map(chr, tokens))


class Round4DataTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tok = CharTokenizer()
        config = Path(__file__).resolve().parents[1] / "configs" / "round3.json"
        cls.cases = {c["name"]: c for c in json.loads(config.read_text(encoding="utf-8"))["cases"]}
        cls.new = dict(cls.cases["four"], name="heldout", variant="heldout")
        cls.example = dict(cls.cases["verify"], name="verify_example", variant="example")

    def test_frozen_source_and_references(self):
        manifest = runpy.run_path(str(DATA.parent / "round4" / "verify_source.py"))
        self.assertEqual(HELDOUT_LINES, manifest["LINES"])
        self.assertTrue(set(HELDOUT_LINES).isdisjoint(TEST_LINES))
        questions = {r["question"] for r in heldout()}
        self.assertEqual(len(questions), 4)
        for split in ("train", "test"):
            self.assertTrue(questions.isdisjoint(r["question"] for r in _records(split)))
        expected = [400*3-1000, 5*8-14, (2000-1800)*300//(5*250), 20*2-20//10*10]
        self.assertEqual([int(r["answer"].split("#### ")[-1]) for r in heldout()], expected)

    def test_legacy_identity_and_restore_environment(self):
        cases = [self.cases[key] for key in ("four", "random", "grouped", "fanout", "verify")]
        fake = SimpleNamespace(AutoTokenizer=SimpleNamespace(from_pretrained=lambda *a, **kw: self.tok))
        args = SimpleNamespace(model_dir=Path("."), seed=42)
        with patch.dict(sys.modules, transformers=fake), patch.dict(os.environ, USE_TORCH="1"):
            actual = freeze4(args, cases + [self.new])
            self.assertEqual(os.environ["USE_TORCH"], "1")
            for case in cases:
                self.assertEqual(digest(actual[case["name"]]), digest(plan_for(case, self.tok, 42)))
            self.assertNotEqual(digest(actual["four"]), digest(actual["heldout"]))
            with self.assertRaises(ValueError):
                freeze4(args, [dict(self.new, variant="unknown")])
            self.assertEqual(os.environ["USE_TORCH"], "1")

    def test_permutations_preserve_complete_work(self):
        for order in ("grouped", "interleaved", "random"):
            case = dict(self.new, ordering=order, output_tokens=[128, 64, 192, 64])
            plan = plan_for4(case, self.tok, 42)
            verify_plan(case, json.loads(json.dumps(plan)), 42)
            old = plan_for(dict(case, variant=None), self.tok, 42)
            for p, prior in zip(plan, old):
                group = int(p["group_id"][1:])
                for key in ("seed", "id", "budgets", "sample_id", "group_id"):
                    self.assertEqual(p[key], prior[key])
                self.assertEqual(p["source_line"], HELDOUT_LINES[group])
                text = self.tok.decode(p["prompt_ids"])
                self.assertIn(heldout()[group]["question"], text)
                self.assertNotIn(heldout()[group]["answer"], text)

    def test_feedback_preserves_demos_and_budgets(self):
        for target in (0, 1024):
            case = dict(self.example, prompt_tokens=target)
            plan = plan_for4(case, self.tok, 42)
            verify_plan(case, json.loads(json.dumps(plan)), 42)
            for p, old in zip(plan, plan_for(case, self.tok, 42)):
                for key in ("seed", "id", "reference", "budgets", "source_line", "demonstration_lines"):
                    self.assertEqual(p[key], old[key])
                self.assertNotEqual(p["reference"], "17")
                text = self.tok.decode(p["prompt_ids"])
                self.assertIn("#### 17", text)
                self.assertIn(_records("test")[int(p["group_id"][1:])]["question"], text)
                for n in p["demonstration_lines"]:
                    self.assertIn(_records("train")[n-1]["answer"], text)
                options = p["feedback_options"]
                self.assertEqual(set(options), {"correct", "incorrect", "format"})
                self.assertEqual(p["observations"], [max(options.values(), key=len)])
                for ids in options.values():
                    self.assertEqual(ids[0], self.tok.eos_token_id)
                    self.assertIn("#### 17", self.tok.decode(ids))

    def test_no_silent_truncation_or_fallback(self):
        for case in [dict(self.new, groups=5), dict(self.new, prompt_tokens=8),
                     dict(self.new, output_tokens=[1025]), dict(self.new, variant="example"),
                     dict(self.example, variant="heldout"), dict(self.example, fixed=True),
                     dict(self.example, output_tokens=[900, 900])]:
            with self.subTest(case=case), self.assertRaises(ValueError):
                plan_for4(case, self.tok, 42)


if __name__ == "__main__":
    unittest.main()
