"""Tokenizer-only checks of the registered seventh-round workload changes."""
import json
import unittest

from rollout_bench.loads6 import catalog6, plan6
from rollout_bench.loads7 import catalog7, plan7
from rollout_bench.round3_data import _records
from rollout_bench.round4_data import heldout
from rollout_bench.study3 import responder


class Tokenizer:
    eos_token_id = ord("~")

    def encode(self, text, *, add_special_tokens):
        assert not add_special_tokens
        return list(map(ord, text))

    def apply_chat_template(self, messages, *, tokenize, add_generation_prompt):
        assert not tokenize and add_generation_prompt
        return "".join(f"<{m['role']}>{m['content']}~" for m in messages) + "<assistant>"

    def decode(self, ids, *, skip_special_tokens=True):
        return "".join(map(chr, ids))


class NewPlans(unittest.TestCase):
    def setUp(self):
        self.c = json.loads(json.dumps(catalog7()))
        self.t = Tokenizer()

    def plan(self, name, limit=2048):
        return plan7(self.c[name], self.t, limit, seed=3107)

    def test_legacy_identity(self):
        for name, case in catalog6().items():
            self.assertEqual(self.c[name], case)
        for name in ("long_tool", "multi_eos", "mixed_odd", "feedback_eval6", "dense6"):
            self.assertEqual(self.plan(name), plan6(self.c[name], self.t, 2048, 3107))

    def test_paired_budget_and_wait_controls(self):
        old = self.plan("long_tool")
        for name, caps in (("first48", ((48, 192), (80, 192))),
                           ("first80", ((80, 192), (48, 192))),
                           ("long160", ((64, 160), (64, 224))),
                           ("long224", ((64, 224), (64, 160)))):
            p = self.plan(name)
            self.assertEqual(p, [dict(r, budgets=caps[r["sample_id"]]) for r in old])
            self.assertEqual(sum(sum(r["budgets"]) for r in p), 2048)
        waits = [250, 250, 0, 0, 250, 250, 1000, 0]
        self.assertEqual(self.plan("split7"),
                         [dict(r, wait_ms=w) for r,w in zip(old,waits,strict=True)])
        self.assertEqual(sum(waits), sum(r["wait_ms"] for r in old))

    def test_shared_geometry_and_intact_questions(self):
        for name, lengths in (("edge7", [511,513,511,513]), ("partial7", [512]*4)):
            p = self.plan(name)
            self.assertEqual([len(r["prompt_ids"]) for r in p], lengths*2)
            for i, n in enumerate(lengths):
                x, y = (p[j]["prompt_ids"] for j in (i, i+4))
                for ids in (x, y):
                    self.assertIn(_records("test")[i]["question"], self.t.decode(ids))
                divergence = next((j for j in range(n) if x[j] != y[j]), n)
                self.assertEqual(divergence, 480 if name == "partial7" else n)
                self.assertEqual(p[i]["observations"], p[i+4]["observations"])
                self.assertEqual(p[i]["demonstration_lines"], p[i+4]["demonstration_lines"])

    def test_distinct_frozen_questions(self):
        seen = {r["question"] for split in ("train", "test") for r in _records(split)}
        seen.update(r["question"] for r in heldout())
        seen.update(r["question"] for c in catalog6().values() for r in c.get("questions6", []))
        templates = set()
        for name, answers in (("unseen7", [68,56,80,399]), ("feedback7", [12,640,129,495])):
            for i, task in enumerate(self.c[name]["questions7"]):
                self.assertNotIn(task["question"], seen)
                self.assertNotIn(task["template"], templates)
                seen.add(task["question"])
                templates.add(task["template"])
                p = self.plan(name)[i]
                self.assertEqual(p["reference"], str(answers[i]))
                self.assertIn(task["question"], self.t.decode(p["prompt_ids"]))
                if name == "unseen7":
                    self.assertIn(task["calculator"], self.t.decode(p["observations"][0]))
        self.assertEqual(self.plan("unseen7"), self.plan("unseen_eos7"))
        self.assertFalse(self.c["unseen_eos7"]["fixed"])

    def test_feedback_preserves_options_and_demo_rows(self):
        before = self.plan("feedback7")
        after = self.plan("plain7")
        react = responder(after, self.t)
        for a,b in zip(before, after, strict=True):
            self.assertNotEqual(a["prompt_ids"], b["prompt_ids"])
            self.assertEqual(dict(a, prompt_ids=b["prompt_ids"],
                                  alignment_tokens=b["alignment_tokens"]), b)
            self.assertEqual(b["budgets"], (192,192))
            self.assertEqual(b["observations"], [max(b["feedback_options"].values(), key=len)])
            for answer, state in (("?", "format"), ("#### 0", "incorrect"),
                                  ("#### "+b["reference"], "correct")):
                row = dict(trajectory=b["id"])
                ids = react(row, list(map(ord, answer)))
                self.assertEqual(row["feedback"], state)
                self.assertEqual(ids, b["feedback_options"][state])

    def test_mixed_controls(self):
        by_id = lambda rows: sorted([dict(r,arrival_ms=0) for r in rows],key=lambda r:r["id"])
        stream = self.plan("stream_tail")
        unknown = self.plan("unknown7")
        self.assertEqual(by_id(stream), by_id(unknown))
        self.assertNotEqual([r["id"] for r in stream], [r["id"] for r in unknown])
        self.assertEqual([r["arrival_ms"] for r in stream], [r["arrival_ms"] for r in unknown])
        old = self.plan("mixed_c8")
        odd = self.plan("odd7")
        varied = self.plan("lengths7")
        self.assertEqual(sum(r["budgets"] == (64,) for r in odd), 3)
        for a,b,c in zip(old,odd,varied,strict=True):
            self.assertEqual(dict(a,budgets=b["budgets"]), b)
            self.assertEqual(dict(a,prompt_ids=c["prompt_ids"]), c)
        for p in (old,unknown,odd,varied):
            self.assertEqual(sum(sum(r["budgets"]) for r in p),1024)
            self.assertEqual(sum(len(r["prompt_ids"]) for r in p),2176)

    def test_no_silent_truncation_or_parameter_edits(self):
        for name, case in self.c.items():
            if "parent7" not in case:
                continue
            with self.subTest(name=name):
                p = self.plan(name)
                limit = max(len(r["prompt_ids"])+sum(r["budgets"])+sum(map(len,r["observations"]))
                            for r in p)
                self.assertEqual(self.plan(name, limit), p)
                with self.assertRaises(ValueError):
                    self.plan(name, limit-1)
                with self.assertRaises(ValueError):
                    plan7(dict(case, output_tokens=[1]), self.t, 2048)


if __name__ == "__main__":
    unittest.main()
