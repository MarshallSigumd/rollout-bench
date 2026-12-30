"""Pure CPU tests with synthetic captures only, including pre-release fault injection."""
import csv
import json
import tempfile
import unittest
from copy import deepcopy
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import patch

from rollout_bench import feedback9 as f
from rollout_bench import feedback8
from rollout_bench.feedback import judge
from rollout_bench.plans5 import spec5
from rollout_bench.study3 import digest, responder


class Tokenizer:
    eos_token_id = ord("~")

    def encode(self, text, *, add_special_tokens):
        assert not add_special_tokens
        return list(map(ord, text))

    def apply_chat_template(self, messages, *, tokenize, add_generation_prompt):
        assert add_generation_prompt
        native = "".join(f"<{m['role']}>{m['content']}~" for m in messages)+"<assistant>"
        return list(map(ord, native)) if tokenize else native

    def decode(self, ids, *, skip_special_tokens=True):
        text = "".join(map(chr, ids))
        return text.replace("~", "") if skip_special_tokens else text


def capture(case, rows, tok):
    name, cell, rep = case["name"], case["cell9"], case["repeat9"]
    raw = dict(case=name, strategy="A0", role="test", repeat=rep,
               window=f"{rep}-{name}-A0", job=f"p4-{rep-f.START:02d}",
               plan_hash=digest(rows), requests=[], tokens=[])
    callback = responder(rows, tok)
    for item in rows:
        tr, sample, ref = item["id"], item["sample_id"], item["reference"]
        n, history = len(item["prompt_ids"]), 0
        correct = "#### "+ref
        first = ["#### 0", correct, ref, "Work\n"+correct][cell]
        if not cell and not sample:
            first = first.ljust(191)
        last = correct if sample else "Checked\n"+correct
        for turn, text in enumerate((first, last), 1):
            verdict = judge(text, ref)
            ids = list(map(ord, text+"~"))
            seed = (item["seed"]+(rep-1)*10007+(turn-1)*1000003) % 2**31
            call = dict(trajectory=tr, turn=turn, group=item["group_id"], sample=sample,
                        seed=seed, input_tokens=n, history_tokens=history,
                        budget=192, issued_budget=192, output_tokens=len(ids),
                        verdict=verdict, reward=int(verdict == "correct"), finish_reason="stop",
                        full=len(ids) == 192, error=None, rejected=False, retries=0)
            reply = dict(trajectory=tr, turn=turn, output_ids=ids, text=text)
            if turn == 1:
                reply["observation"] = callback(call, ids)
                history = n+len(ids)
                n = history+len(reply["observation"])-1
            raw["requests"].append(call)
            raw["tokens"].append(reply)
    return raw


def read(folder, name):
    return json.loads((folder/name).read_bytes())


def review(folder, stage, disagree=False):
    public = read(folder, stage+"-public.json")
    for reader in ("A", "B"):
        with (folder/f"{stage}-{reader}.csv").open("w", encoding="utf-8", newline="") as out:
            writer = csv.writer(out)
            writer.writerow(["index", "label", "note"])
            for r in public:
                label = "correct" if r["text"].endswith(r["reference"]) else "wrong"
                if disagree and reader == "B" and r["index"] == 1:
                    label = "ambiguous"
                writer.writerow([r["index"], label, "synthetic"])
    return [dict(source="synthetic "+k, at=datetime.now(timezone.utc).isoformat()) for k in "AB"]


class TestP4(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tok = Tokenizer()
        cls.old = {k: feedback8.plan(c, cls.tok) for k, c in feedback8.cases().items()
                   if k.startswith("p8_n") and k.endswith("_0")}
        with patch.object(f, "_old", return_value=cls.old):
            cls.specs, cls.plans, cls.geo = f.inputs(cls.tok)
        cls.raws = [capture(c, cls.plans[k], cls.tok) for k, c in cls.specs.items()]
        cls.receipt = dict(stage="p4", safe=True, calls=256, tests=16, protocol="synthetic")

    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.folder = Path(temp.name)

    def test_chats_and_geometry(self):
        self.assertEqual(["".join(name[-1] for name in order) for order in f.orders()],
                         ["0132", "1203", "2310", "3021"])
        self.assertEqual(len(self.plans), 16)
        self.assertEqual(len(f.grammar()), 7)
        for name, c in self.specs.items():
            self.assertEqual((spec5(c).turns, c["tool_wait_ms"]), (2, 80))
            for p in self.plans[name]:
                text = self.tok.decode(p["prompt_ids"])
                self.assertEqual(f.HEADER in text, c["background9"])
                self.assertEqual(f.LINE in text, c["single9"])
                self.assertEqual(f.FORMAT in text, not c["single9"])
                self.assertEqual(self.geo[name]["lengths"][p["id"]], len(p["prompt_ids"]))
                self.assertIn(c["questions7"][int(p["group_id"][1:])]["question"], text)
                self.assertEqual((len(p["prompt_ids"]) == 512), c["background9"])
                self.assertNotIn(f.LINE, "".join(p["feedback_text8"].values()))
        c = self.specs["p9_n1_0"]
        with patch.object(f, "_old", return_value=self.old):
            self.assertEqual(f.plan(c, self.tok), self.plans[c["name"]])
            with self.assertRaises(ValueError):
                f.plan(c, self.tok, 600)
        with self.assertRaises(ValueError):
            f._render(self.tok, "Question", list(range(30)), 1)

    def test_blind_order_and_reconstruction(self):
        folder = self.folder
        raws = deepcopy(self.raws)
        for r in raws:
            for k in ("tokens", "requests"):
                r[k] = [row for row in r[k] if row["turn"] == 1]
        first = f.first(raws, self.plans, folder, self.receipt)
        public = read(folder, "first-public.json")
        self.assertEqual((first["identities"], len(public)), (128, 80))
        self.assertTrue(all(set(p) == {"index", "question", "reference", "text"} for p in public))
        with self.assertRaises(FileNotFoundError):
            f.last(self.raws, self.plans, folder, self.receipt)
        self.assertFalse((folder/"last-public.json").exists())
        sources = review(folder, "first", disagree=True)
        with self.assertRaises(ValueError):
            f.seal(folder, [sources[0]]*2)
        old = [dict(s, at="2000-01-01T00:00:00+00:00") for s in sources]
        with self.assertRaises(ValueError):
            f.seal(folder, old)
        permit = f.seal(folder, sources)
        self.assertFalse(permit["replay"] or permit["eligible"])
        self.assertTrue(all(r["disagreement"] and r["label"] == "ambiguous"
                            for r in permit["rows"] if r["index"] == 1))
        with self.assertRaises(ValueError):
            f.last(self.raws, self.plans, folder, dict(self.receipt, protocol="changed"))
        last = f.last(self.raws, self.plans, folder, self.receipt)
        self.assertEqual(last["requires"]["eligibility"], permit["seal"])
        self.assertEqual(last["public"], 16)
        result = f.report(folder, review(folder, "last"))
        self.assertEqual(f.verify(self.raws, self.plans, folder, self.receipt), result)
        self.assertEqual([len(result[k]) for k in ("trajectories", "groups", "distinct")],
                         [128, 64, 96])
        self.assertEqual(result["totals"][0]["reused_last_identities"], 64)
        cells = result["conditions"]
        self.assertEqual([c["first_stop_at_cap"] for c in cells], [16, 0, 0, 0])
        self.assertEqual([c["first_single_line"] for c in cells], [32, 32, 0, 0])
        self.assertEqual([c["first_usable"] for c in cells], [16, 32, 0, 32])
        self.assertEqual([c["first_at_least_one"] for c in cells], [16, 16, 0, 16])
        self.assertEqual([c["first_both"] for c in cells], [0, 16, 0, 16])
        self.assertEqual([c["feedback_format"] for c in cells], [0, 0, 32, 0])
        # The same bare answer can be a different passage on another question.
        self.assertEqual(cells[0]["first_unique_texts"], 2)
        self.assertEqual(cells[0]["first_unique_passages"], 32)
        self.assertTrue(all(r["appended"] == len(self.plans[r["window"].split("-")[1]][0]
                        ["feedback_options"][r["feedback"]])-1 for r in result["trajectories"]))

    def test_capture_faults(self):
        with self.assertRaises(ValueError):
            f.first(self.raws, self.plans, self.folder, dict(self.receipt, safe=False))
        with self.assertRaises(ValueError):
            f.first(self.raws[::-1], self.plans, self.folder, self.receipt)
        for field, value in (("seed", 9), ("input_tokens", 512), ("budget", 191)):
            raws = deepcopy(self.raws)
            raws[2]["requests"][0][field] = value
            with self.assertRaises(ValueError):
                f.first(raws, self.plans, self.folder, self.receipt)
        raws = deepcopy(self.raws)
        raws[0]["tokens"][0]["observation"] = [1]
        with self.assertRaises(ValueError):
            f.first(raws, self.plans, self.folder, self.receipt)
        f.first(self.raws, self.plans, self.folder, self.receipt)
        f.seal(self.folder, review(self.folder, "first"))
        raws = deepcopy(self.raws)
        raws[0]["requests"][1]["history_tokens"] -= 1
        with self.assertRaises(ValueError):
            f.last(raws, self.plans, self.folder, self.receipt)
        self.assertFalse((self.folder/"last-public.json").exists())

    def test_frozen_dependencies(self):
        folder = self.folder
        f.first(self.raws, self.plans, folder, self.receipt)
        f.seal(folder, review(folder, "first"))
        for name in ("first-public.json", "first-key.json", "first-A.csv", "first-B.csv",
                     "first-seal.json", "eligibility.json"):
            path = folder/name
            saved = path.read_bytes()
            path.write_bytes(saved+b"\n")
            with self.assertRaises(ValueError):
                f.last(self.raws, self.plans, folder, self.receipt)
            path.write_bytes(saved)
        self.assertFalse((folder/"last-public.json").exists())


if __name__ == "__main__":
    unittest.main()
