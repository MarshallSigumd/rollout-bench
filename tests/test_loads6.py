"""Run without loading a model, changing the frozen fifth round or using a GPU."""
import json
import re
import unittest

from rollout_bench.feedback import judge
from rollout_bench.loads6 import catalog6, plan6
from rollout_bench.plans5 import CONFIG, catalog, plan5
from rollout_bench.round3_audit import verify_plan
from rollout_bench.round3_data import _records
from rollout_bench.round4_data import heldout
from rollout_bench.study3 import responder


class CharacterTokenizer:
    eos_token_id = ord("~")

    def encode(self, text, *, add_special_tokens):
        assert not add_special_tokens
        return list(map(ord, text))

    def apply_chat_template(self, messages, *, tokenize, add_generation_prompt):
        assert not tokenize and add_generation_prompt
        return "".join(f"<{m['role']}>{m['content']}~" for m in messages) + "<assistant>"

    def decode(self, ids, *, skip_special_tokens=True):
        return "".join(map(chr, ids))


class RoundSixLoads(unittest.TestCase):
    def setUp(self):
        self.cases = json.loads(json.dumps(catalog6()))
        self.tok = CharacterTokenizer()

    def plan(self, name):
        c = self.cases[name]
        plan = plan6(c, self.tok, 2048, seed=301)
        verify_plan(c, json.loads(json.dumps(plan)), 301)
        return plan

    def test_original_catalog_and_plans(self):
        for name, c in catalog().items():
            self.assertEqual(c, self.cases[name])
        for name in ("four", "stream_tail", "multi_eos", "verify", "verify_example",
                     "plain", "arith_dev", "arith_eval", "shared_c32"):
            with self.subTest(name=name):
                c = self.cases[name]
                self.assertEqual(plan6(c, self.tok, 8192), plan5(c, self.tok, 8192))

    def test_only_arrivals_change(self):
        old = self.plan("stream_tail")
        for name, factor in (("dense6", 0.2), ("sparse6", 10)):
            expected = [dict(x, arrival_ms=int(factor*x["arrival_ms"])) for x in old]
            self.assertEqual(self.plan(name), expected)
            self.assertEqual(expected[-1]["budgets"], (256,))
            self.assertEqual(sum(x["budgets"][0] for x in expected), 1024)

    def test_only_waits_change(self):
        for prefix, base in (("long", "long_tool"), ("multi", "multi_eos")):
            old = self.plan(base)
            for suffix, short in (("_now", "tool_now"), ("80", "wait80"),
                                  ("1000", "wait1000"), ("_jitter", "jitter")):
                with self.subTest(prefix=prefix, suffix=suffix):
                    expected = [dict(x, wait_ms=t["wait_ms"])
                                for x, t in zip(old, self.plan(short), strict=True)]
                    self.assertEqual(self.plan(prefix+suffix), expected)
                    self.assertEqual(self.cases[prefix+suffix]["fixed"], prefix == "long")
                    self.assertEqual({x["budgets"] for x in expected}, {(64, 192)})

    def test_questions_and_operands_are_independent(self):
        seen = {r["question"] for split in ("train", "test") for r in _records(split)}
        seen.update(r["question"] for r in heldout())
        seen.update(q for q, _ in json.loads((CONFIG/"round5_new.json").read_bytes())["questions"])
        expected = {"unseen6": [83, 13, 143, 63],
                    "feedback_dev6": [69, 52, 113, 180],
                    "feedback_eval6": [15, 24, 336, 671]}
        for name, answers in expected.items():
            rows = self.cases[name]["questions6"]
            self.assertEqual([int(q["reference"]) for q in rows], answers)
            for q in rows:
                self.assertNotIn(q["question"], seen)
                seen.add(q["question"])
            for p in self.plan(name):
                task = rows[p["source_line"]-1]
                text = self.tok.decode(p["prompt_ids"])
                self.assertIn(task["question"], text)
                self.assertEqual(p["reference"], task["reference"])
                self.assertEqual(p["source"], "round6/"+name)
        dev, evaluation = [self.cases[n]["questions6"]
                           for n in ("feedback_dev6", "feedback_eval6")]
        def numbers(items):
            return {v for x in items for v in re.findall(r"\d+", x["question"]+" "+x["reference"])}
        self.assertTrue(numbers(dev).isdisjoint(numbers(evaluation)))
        templates = {x["template"] for x in evaluation}
        self.assertEqual(len(templates), 2)
        self.assertTrue(templates.isdisjoint(x["template"] for x in dev))

    def test_feedback_uses_real_answer_and_longest_observation(self):
        old = self.plan("verify")
        for name in ("feedback_dev6", "feedback_eval6"):
            plan = self.plan(name)
            react = responder(plan, self.tok)
            self.assertEqual(len(plan), 8)
            for p, before in zip(plan, old, strict=True):
                for key in ("id", "seed", "feedback_options", "observations", "budgets"):
                    self.assertEqual(p[key], before[key])
                self.assertEqual((len(p["prompt_ids"]), p["budgets"]), (512, (192, 192)))
                self.assertEqual(p["observations"], [max(p["feedback_options"].values(), key=len)])
                for answer, status in ((p["reference"], "format"), ("#### 0", "incorrect"),
                                       ("#### "+p["reference"], "correct")):
                    row = dict(trajectory=p["id"])
                    self.assertEqual(judge(answer, p["reference"]), status)
                    self.assertEqual(react(row, list(map(ord, answer))), p["feedback_options"][status])
                    self.assertEqual(row["feedback"], status)

    def test_no_shortened_budget_or_truncated_prompt(self):
        for name in ("unseen6", "feedback_dev6", "feedback_eval6"):
            c = self.cases[name]
            old = self.plan(name)
            limit = max(len(x["prompt_ids"])+sum(x["budgets"])+sum(map(len, x["observations"]))
                        for x in old)
            self.assertEqual(plan6(c, self.tok, limit, seed=301), old)
            with self.assertRaises(ValueError):
                plan6(c, self.tok, limit-1)
            with self.assertRaises(ValueError):
                plan6(dict(c, output_tokens=[1]*len(c["output_tokens"])), self.tok, 2048)
            c["questions6"][0]["reference"] = "0"
            with self.assertRaises(ValueError):
                plan6(c, self.tok, 2048)


if __name__ == "__main__":
    unittest.main()
