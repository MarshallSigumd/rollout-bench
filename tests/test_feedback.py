"""Lightweight checks for the closed-loop verifier, without a model."""

import unittest

from rollout_bench.feedback import build_feedback, judge
from rollout_bench.round3_data import TEST_LINES, build_task, reward


class TestTokenizer:
    eos_token_id = ord("~")

    def encode(self, text, *, add_special_tokens):
        assert not add_special_tokens
        return list(map(ord, text))

    def apply_chat_template(self, messages, *, tokenize, add_generation_prompt):
        assert not tokenize and add_generation_prompt
        return "".join(f"<{m['role']}>{m['content']}~" for m in messages) + "<assistant>"


class FeedbackTests(unittest.TestCase):
    def test_strict_verifier_and_reward_agree(self):
        samples = {
            "format": ["", "  ", "1234", "#### 1,23", "#### 1234\nmore",
                       "#### 1234+0", "#### 1e3", "#### __import__('os')", "#### 1234/1"],
            "incorrect": ["#### 1234\n#### 0", "#### -1234", "#### $1,234.01."],
            "correct": ["#### 1234", "#### 0\n  #### $1,234.00.\n\n", "#### +1234.0"],
        }
        for key, texts in samples.items():
            for text in texts:
                with self.subTest(text=text):
                    self.assertEqual(judge(text, "1,234"), key)
                    self.assertEqual(reward(text, "1,234"), int(key == "correct"))

    def test_frozen_options_preserve_first_prompt_and_hide_the_answer(self):
        tok = TestTokenizer()
        options = build_feedback(tok, 0)["feedback_options"]
        self.assertEqual(set(options), {"format", "incorrect", "correct"})
        for index in range(len(TEST_LINES)):
            for target in (0, 512):
                task = build_feedback(tok, index, target)
                original = build_task(tok, "math", index, target)
                for field in original.keys() - {"observation_ids"}:
                    self.assertEqual(task[field], original[field])
                self.assertEqual(task["feedback_options"], options)
                self.assertEqual(task["observation_ids"], max(options.values(), key=len))
        for ids in options.values():
            text = "".join(map(chr, ids))
            self.assertTrue(text.startswith("~<user>"))
            self.assertTrue(text.endswith("~<assistant>"))
            self.assertIn("#### <number>", text)
            self.assertNotRegex(text, r"\d")

    def test_actual_first_response_selects_a_distinct_second_prompt(self):
        task = build_feedback(TestTokenizer(), 0)
        reference = task["reference"]
        variants = set()
        for answer in ("I am unsure", "#### -42", "#### " + reference):
            status = judge(answer, reference)
            observation = task["feedback_options"][status]
            variants.add(tuple(observation))
            output = list(map(ord, answer))
            prompt = task["prompt_ids"]
            self.assertEqual(prompt + output + observation,
                             prompt + output + [TestTokenizer.eos_token_id] + observation[1:])
        self.assertEqual(len(variants), 3)

    def test_malformed_template_rejected(self):
        tok = TestTokenizer()
        tok.eos_token_id = -1
        with self.assertRaisesRegex(ValueError, "closing token"):
            build_feedback(tok, 0)


if __name__ == "__main__":
    unittest.main()
