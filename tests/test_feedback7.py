"""Evidence tests for offline P4 labels, identities and score dispersion."""
from copy import deepcopy
import unittest

from rollout_bench.feedback import judge
from rollout_bench.feedback7 import identities, review, rows
from rollout_bench.loads7 import catalog7
from rollout_bench.study3 import digest


def fixture(arm="a", switch=False):
    raw = dict(job="j", case="feedback7", repeat=1, strategy=arm, window="j-"+arm,
               requests=[], tokens=[])
    plan = []
    questions = catalog7()["feedback7"]["questions7"]
    for i, question in enumerate(questions):
        group, ref = f"g{i:04d}", question["reference"]
        for sample in range(2):
            seed = 42+len(plan)
            tr = f"{group}-s{sample:03d}"
            options = {"incorrect":[90,91], "format":[90,92], "correct":[90,93]}
            prompt = [i+1]*512
            plan.append(dict(id=tr, group_id=group, sample_id=sample, reference=ref,
                             source="round7/feedback", source_line=i+1, seed=seed,
                             prompt_ids=prompt, feedback_options=options, budgets=[192,192],
                             wait_ms=80))
            first = ("#### 1", "The answer is "+ref, "I have no idea.", "#### "+ref)[i]
            final = "#### "+ref if (sample == 0) != (switch and i == 0) else "#### 1"
            for turn,text in enumerate((first,final), 1):
                ids = list(map(ord,text))+[90]
                if turn == 2 and i == 3:
                    ids = [1]*(192-len(ids))+ids
                status = judge(text,ref)
                answer = dict(trajectory=tr, turn=turn, text=text, output_ids=ids)
                call = dict(trajectory=tr, turn=turn, sample=sample, group=group,
                            seed=seed+(turn-1)*1000003, budget=192, issued_budget=192,
                            input_tokens=len(prompt), output_tokens=len(ids),
                            finish_reason="stop", full=len(ids)==192, error=None,
                            verdict=status, reward=int(status == "correct"))
                if turn == 1:
                    call.update(feedback=status,first_text=text,first_hash=digest(ids))
                    answer.update(observation=options[status])
                    prompt = prompt+ids+options[status][1:]
                raw["requests"].append(call)
                raw["tokens"].append(answer)
    return raw, plan


class FeedbackChecks(unittest.TestCase):
    def test_arithmetic_evidence_does_not_change_rewards(self):
        reading = review("432 / 36 = 12 minutes.", "12", "stop", "net_fill")
        self.assertEqual(reading["semantic"], "correct")
        self.assertEqual(reading["strict"], "format")
        self.assertEqual(reading["equations"][0]["exact"], "12")
        for bad in ("432 / 0 = 12.\n#### 12", "2 * 7 = 12.\n#### 12",
                    "Answer: 15. Final answer: 12", "Answer: 12 seats", "11 + 1 = 12",
                    "12 before selling, now #### 11", "Our answer is 12.\nAny questions?"):
            self.assertEqual(review(bad, "12", "stop", "net_fill")["semantic"], "ambiguous")
        capped = review("#### 12", "12", "length")
        self.assertEqual((capped["semantic"],capped["reward"]), ("ambiguous",1))
        self.assertEqual(review("Answer: 11", "12", "stop")["semantic"], "wrong")

    def test_transitions_and_stop_at_cap(self):
        raw, plan = fixture()
        untouched = deepcopy(raw)
        calls,groups = rows(raw,plan)
        self.assertEqual(len(calls), 8)
        self.assertEqual([calls[i]["change"] for i in (0,2,4,7)],
                         ["number","format","ambiguous","loss"])
        self.assertEqual([g["first_informative"] for g in groups], [0]*4)
        self.assertEqual([g["last_informative"] for g in groups], [1]*4)
        self.assertEqual(calls[7]["last_stop_at_cap"], 1)
        self.assertEqual(raw, untouched)

    def test_consensus_and_deduplication(self):
        a, _ = rows(*fixture("a"))
        b, _ = rows(*fixture("b"))
        c, _ = rows(*fixture("c",True))
        paired, groups = identities(a+b+c)
        self.assertEqual(len(paired), 8)
        self.assertEqual(sum(r["disagreement"] for r in paired), 2)
        self.assertEqual([r["unique_pairs"] for r in paired], [2,2]+[1]*6)
        self.assertIsNone(groups[0]["last_informative"])
        self.assertEqual(paired[0]["same_last_input"], 1)
        self.assertEqual(paired[0]["same_last_output"], 0)
        with self.assertRaises(ValueError):
            identities(a+b[1:])
        with self.assertRaises(ValueError):
            identities(a+a)

    def test_bad_feedback_and_truncation_are_rejected(self):
        raw,plan = fixture()
        raw["tokens"][0]["observation"] = [90,42]
        with self.assertRaises(ValueError):
            rows(raw,plan)
        raw,plan = fixture()
        raw["requests"][0]["finish_reason"] = "length"
        with self.assertRaises(ValueError):
            rows(raw,plan)


if __name__ == "__main__":
    unittest.main()
