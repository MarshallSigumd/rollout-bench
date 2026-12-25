"""Local, dependency-free checks on the same frozen datasets used by the GPU study."""

import hashlib
import runpy
import unittest

from rollout_bench.round3_data import (
    DATA, TEST_LINES, _calculator, _records, build_task, reward,
)


class CharacterTokenizer:
    """Simple reversible boundary oracle, independent of either real tokenizer."""

    def encode(self, text, *, add_special_tokens):
        assert not add_special_tokens
        return list(map(ord, text))

    @staticmethod
    def decode(tokens):
        return "".join(map(chr, tokens))

    def apply_chat_template(self, messages, *, tokenize, add_generation_prompt):
        assert not tokenize and add_generation_prompt
        return "".join(f"<{x['role']}>{x['content']}</end>" for x in messages) + "<assistant>"


class Round3DataTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tokenizer = CharacterTokenizer()

    def test_snapshots_and_provenance(self):
        script = runpy.run_path(str(DATA / "fetch_gsm8k.py"))
        self.assertEqual(TEST_LINES, script["TEST_LINES"])
        self.assertEqual(len(_records("test")), len(TEST_LINES))
        self.assertEqual(len(_records("train")), 144)
        self.assertTrue({x["question"] for x in _records("train")}.isdisjoint(
            x["question"] for x in _records("test")))
        raw = (DATA / "LICENSE.gsm8k").read_bytes().replace(b"\r\n", b"\n")
        self.assertEqual(hashlib.sha256(raw).hexdigest(), script["FILES"][0][-1])
        reading = runpy.run_path(str(DATA / "fetch_reading.py"))["QUESTIONS"]
        self.assertEqual(len(_records("reading")), len(reading))
        for (line, question, ref, _), item in zip(reading, _records("reading")):
            self.assertEqual((line, question, ref), (item["source_line"], item["question"],
                                                    item["reference"]))

    def test_math_preserves_questions_and_complete_examples(self):
        t = self.tokenizer
        prompts = []
        for index, item in enumerate(_records("test")):
            native = build_task(t, "math", index)
            self.assertFalse(native["demonstration_lines"])
            self.assertFalse(native["observation_ids"])
            self.assertNotIn("A: ", t.decode(native["prompt_ids"]))
            task = build_task(t, "math", index, 2400)
            prompts.append(tuple(task["prompt_ids"]))
            self.assertEqual(task, build_task(t, "math", index, 2400))
            self.assertEqual(len(task["prompt_ids"]), 2400)
            self.assertEqual(task["reference"], native["reference"])
            self.assertEqual(task["source_line"], TEST_LINES[index])
            text = t.decode(task["prompt_ids"])
            self.assertIn(item["question"], text)
            self.assertTrue(text.endswith("</end><assistant>"))
            self.assertTrue(task["demonstration_lines"])
            for n in task["demonstration_lines"]:
                demo = _records("train")[n - 1]
                self.assertIn(f"Q: {demo['question']}\nA: {demo['answer']}", text)
            short = build_task(t, "math", index, len(native["prompt_ids"]) + 25)
            self.assertIn(item["question"], t.decode(short["prompt_ids"]))
            self.assertEqual(len(short["prompt_ids"]), len(native["prompt_ids"]) + 25)
        self.assertEqual(len(set(prompts)), len(prompts))

    def test_two_turn_protocol_and_calculation(self):
        t = self.tokenizer
        for index in range(len(TEST_LINES)):
            task = build_task(t, "tool", index)
            calc = task["calculator"]
            self.assertNotEqual(calc.split(" = ")[1], task["reference"])
            followup = t.decode(task["observation_ids"])
            self.assertTrue(followup.startswith("</end><user>Calculator result: " + calc))
            self.assertTrue(followup.endswith("</end><assistant>"))
        self.assertEqual(_calculator("work <<60/100*5=3>>"), "60/100*5 = 3")
        self.assertEqual(_calculator("work <<4*.25=1>>"), "4*.25 = 1")
        for invalid in ("<<3*2=8>>", "<<1+2*3=9>>", "<<a()=3>>", "no calculation"):
            with self.assertRaises(ValueError):
                _calculator(invalid)

    def test_reading_retains_evidence_and_question(self):
        t = self.tokenizer
        openings = set()
        for index, item in enumerate(_records("reading")):
            task = build_task(t, "reading", index, 1024)
            self.assertEqual(len(task["prompt_ids"]), 1024)
            text = t.decode(task["prompt_ids"])
            openings.add(text[:64])
            self.assertIn(item["passage"][:item["evidence_chars"]], text)
            self.assertIn(item["question"], text)
            self.assertEqual(task["reference"], item["reference"])
            self.assertIn(item["passage"], t.decode(build_task(t, "reading", index)["prompt_ids"]))
        self.assertEqual(len(openings), 16)

    def test_invalid_configuration_never_silently_shortens_tasks(self):
        for args in [("math", 0, 1), ("tool", 0, -1), ("tool", False, 512), ("math", 16, 0),
                     ("math", -1, 128), ("reading", 2, 36), ("reading", 2, 10000),
                     ("unknown", 0, 0)]:
            with self.subTest(args=args), self.assertRaises(ValueError):
                build_task(self.tokenizer, *args)

    def test_strict_final_answer_reward(self):
        self.assertEqual(reward("step 11\n#### $70,000.00.\n", "70000"), 1)
        self.assertEqual(reward("#### 7\n#### 2", "2"), 1)
        for text in ["", "7", "I obtained 7.", "#### 7\ncontinuing", "#### 8",
                     "#### 7\n#### 2", "#### 7/2", "#### 0,07"]:
            self.assertEqual(reward(text, "7"), 0)


if __name__ == "__main__":
    unittest.main()
