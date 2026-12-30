"""Synthetic P4 evidence only. These tests do not read any experimental output."""
from copy import deepcopy
import json
import unittest

from rollout_bench import feedback8 as f
from rollout_bench.feedback import judge
from rollout_bench.study3 import digest, responder, states_for
from rollout_bench.plans5 import spec5


class Tokenizer:
    eos_token_id = ord("~")

    def encode(self, text, *, add_special_tokens):
        assert not add_special_tokens
        return list(map(ord,text))

    def apply_chat_template(self, messages, *, tokenize, add_generation_prompt):
        assert not tokenize and add_generation_prompt
        return "".join(f"<{m['role']}>{m['content']}~" for m in messages)+"<assistant>"

    def decode(self, ids, *, skip_special_tokens=True):
        return "".join(map(chr,ids))


SOURCES = ["model A (test)", "model B (test)"]


def labels(public):
    return [dict(index=str(r["index"]),label="correct" if r["text"].endswith(r["reference"])
                 else "wrong",note="synthetic") for r in public]


def capture(c, items, n=8):
    name = c["name"]
    rep = c.get("repeat8",1)
    raw = dict(case=name, strategy="affinity", role="test", job=str(rep),
               repeat=rep, window=name, plan_hash=digest(items), requests=[],tokens=[])
    for p in items:
        tr = p["id"]
        first_wrong = p["question_id"].startswith("O") or int(p["question_id"][1:]) <= n
        first = "#### 0" if first_wrong else "#### "+p["reference"]
        final = "#### "+p["reference"]
        answers = [first,final] if c["kind"]=="feedback" else [final]
        length = len(p["prompt_ids"])
        history = 0
        for turn,text in enumerate(answers,1):
            output = list(map(ord,text))+[90]
            if len(answers)==2 and turn==1 and c["cell8"]==0 and p["sample_id"]==0:
                output = [111]*(192-len(output))+output
            seed = (p["seed"]+(rep-1)*10007+(turn-1)*1000003) % 2**31
            strict = judge(text,p["reference"])
            call = dict(trajectory=tr,turn=turn,seed=seed,input_tokens=length,group=p["group_id"],
                        sample=p["sample_id"],budget=192,issued_budget=192,output_tokens=len(output),
                        verdict=strict,reward=int(strict=="correct"), finish_reason="stop",
                        history_tokens=history, full=len(output)==192,error=None,rejected=False,retries=0)
            token = dict(trajectory=tr,turn=turn,output_ids=output,text=text)
            if len(answers)==2 and turn==1:
                status = p["feedback_options"][strict]
                call.update(first_hash=digest(output),first_text=text,feedback=strict)
                token["observation"] = status.copy()
                history = length+len(output)
                length = history+len(status)-int(output[-1]==status[0])
            raw["requests"].append(call)
            raw["tokens"].append(token)
    return raw


class P4(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tok = Tokenizer()
        cls.c = json.loads(json.dumps(f.cases()))
        cls.p = {k:f.plan(c,cls.tok,2048,42) for k,c in cls.c.items()}

    def gate(self, n=8):
        captures = [capture(c,self.p[k],n) for k,c in self.c.items()]
        public,keys = f.first_set(captures,self.p)
        lab = labels(public)
        gate = f.eligibility(public,keys,lab,lab,SOURCES)
        return captures, json.loads(json.dumps(gate))

    def test_balance_workload_and_cues(self):
        orders = f.orders()
        self.assertEqual([name for order in orders for name in order], list(self.c))
        self.assertEqual(len(self.c), 20)
        self.assertTrue(all({self.c[name]["cell8"] for name in column}=={0,1,2,3}
                            for column in zip(*orders)))
        seeds = {}
        for j, order in enumerate(orders):
            self.assertEqual(sum(self.c[name]["old8"] for name in order),1)
            for name in order:
                case, plan = self.c[name],self.p[name]
                self.assertEqual((len(plan),spec5(case).turns,case["repeat8"]), (8,2,850+j))
                reply = responder(plan,self.tok)
                for p,s in zip(plan,states_for(plan,850+j),strict=True):
                    ident = p["question_id"],p["sample_id"]
                    self.assertEqual(s.trajectory.seed,seeds.setdefault(ident,s.trajectory.seed))
                    self.assertEqual((len(p["prompt_ids"]),p["budgets"]),(512,[192,192]))
                    text = self.tok.decode(p["prompt_ids"])
                    self.assertEqual("####" in text,case["format8"])
                    self.assertEqual("step by step" in text,case["step8"])
                    self.assertIn(case["questions7"][int(p["group_id"][1:])]["question"],text)
                    self.assertEqual(len(p["neutral7"]),len(p["feedback_options"]["incorrect"]))
                    self.assertNotEqual(p["neutral7"],p["feedback_options"]["incorrect"])
                    self.assertFalse(any(ch.isdigit() for ch in p["neutral_text8"]+
                                         "".join(p["feedback_text8"].values())))
                    for answer,key in (("?","format"),("#### 0","incorrect"),
                                       ("#### "+p["reference"],"correct")):
                        row = dict(trajectory=p["id"])
                        self.assertEqual(reply(row,list(map(ord,answer))),p["feedback_options"][key])
        self.assertEqual(len(seeds),40)
        self.assertEqual(len(set(seeds.values())),40)
        with self.assertRaises(ValueError):
            f.plan(self.c["p8_n1_0"],self.tok,600)

    def test_blind_only_and_delivery(self):
        captures = [capture(c,self.p[k]) for k,c in self.c.items()]
        for raw in captures:
            for field in ("requests","tokens"):
                raw[field] = [r for r in raw[field] if r["turn"]==1]
        public,keys = f.first_set(captures,self.p)
        self.assertEqual((len(public),len(keys)),(20,160))
        self.assertTrue(all(set(r)=={"index","question","reference","text"} for r in public))
        self.assertTrue(all(r["observation"] and "feedback" in r for r in keys))
        lab = labels(public)
        with self.assertRaises(ValueError):
            f.eligibility(public,keys,lab,lab[:-1],SOURCES)
        with self.assertRaises(ValueError):
            f.eligibility(public,keys,lab,lab,[SOURCES[0]]*2)
        captures[0]["tokens"][0]["observation"] = [123]
        with self.assertRaises(ValueError):
            f.first_set(captures,self.p)

    def test_resolution_and_freeze(self):
        captures,gate = self.gate()
        self.assertTrue(gate["ok"])
        self.assertEqual(gate["selected"],[f"N{i:02d}-0-1" for i in range(1,9)])
        self.assertEqual(sum(r["stop_at_cap"] for r in gate["rows"]),20)
        public,keys = f.first_set(captures,self.p)
        a,b = labels(public),labels(public)
        pos = next(r["index"] for r in keys if r["question_id"]=="N01")-1
        b[pos]["label"]="correct"
        fail = f.eligibility(public,keys,a,b,SOURCES)
        self.assertEqual((fail["n"],fail["ok"],f.replay(fail,self.p)),(7,False,[]))
        self.assertTrue(all(r["label"]=="ambiguous" for r in fail["rows"] if r["question_id"]=="N01"))
        second,loc = f.last_set(captures,self.p,fail)
        summary = f.summarize(fail,second,loc,labels(second),labels(second),SOURCES)
        self.assertEqual([len(summary[s]) for s in ("trajectories","groups","conditions","totals")],
                         [160,80,8,2])
        self.assertEqual(summary["totals"][0]["trajectories"],128)
        self.assertEqual(summary["totals"][1]["trajectories"],32)
        bad = deepcopy(fail)
        bad["n"] = 8
        with self.assertRaises(ValueError):
            f.last_set(captures,self.p,bad)

    def test_followups_keep_seed_length_and_short_batch(self):
        for n,sizes in ((7,[]),(8,[8,8]),(9,[8,8,1,1]),(16,[8]*4)):
            _,gate = self.gate(n)
            windows = f.replay(gate,self.p)
            self.assertEqual([len(w["plan"]) for w in windows],sizes)
            if not sizes:
                continue
            for a,b in zip(windows[::2],windows[1::2],strict=True):
                self.assertEqual(spec5(a["case"]).turns,1)
                for p,q in zip(a["plan"],b["plan"],strict=True):
                    self.assertEqual(p["seed"],q["seed"])
                    self.assertEqual(len(p["prompt_ids"]),len(q["prompt_ids"]))
                    self.assertNotEqual(p["prompt_ids"],q["prompt_ids"])
            data = [capture(w["case"],w["plan"]) for w in windows]
            public,keys = f.replay_set(data,gate,self.p)
            summary = f.replay_summary(gate,public,keys,labels(public),labels(public),SOURCES)
            self.assertEqual(len(summary["pairs"]),n)


if __name__ == "__main__":
    unittest.main()
