"""Round eight. Four first-prompt treatments, blinded reading and gated follow-ups.

No dataset access at import other than the calls explicitly made by the caller.
The first stage selects only on the first answer and the delivered verifier message.
"""
from __future__ import annotations

from collections import defaultdict
from copy import deepcopy
import json
import math
import re

from .feedback import _STATUS, judge
from .loads7 import catalog7
from .round3_audit import require
from .round3_data import _chat, _encode
from .study3 import ROOT, digest

QUESTIONS = ROOT / "configs" / "round8_questions.json"
START = 850
ROUNDS = ((0,1,2,3,0), (1,0,3,1,2), (3,2,0,2,1), (2,3,1,0,3))
OLD_POSITION = (0, 3, 1, 4)
LABELS = {"correct", "wrong", "ambiguous"}
STEP = "Explain the solution step by step."
FORMAT = "Use exactly #### <number> on the final line. Replace <number> with your numeric answer."
SUFFIX = " End with #### <number> on a separate line."
NEUTRAL = (
    "The final number is recorded. Recheck your reasoning and review it.",
    "The final number is displayed. Recheck your reasoning and inspect it.",
    "The final number is provided. Recheck your reasoning and examine it.",
    "The final number is available. Recheck your reasoning and inspect it.",
)
# No solved examples, answer markers, arithmetic hints or digits in the context.
BACKGROUND = (
    "The library garden has a narrow gravel path bordered by thyme and lavender.",
    "Morning light reaches the tall shelves through windows facing the courtyard.",
    "A wooden screen keeps the wind away from the reading tables.",
    "The librarian hangs a linen curtain beside the entrance in summer.",
    "Visitors enjoy the shade of a maple tree near the courtyard wall.",
    "An artist is sketching the reflections of the branches in the glass.",
    "A quiet lane follows the river through a patch of grass and willows.",
    "The stone bridge has a smooth railing worn by rain and passing hands.",
    "Birds nest among the reeds in a sheltered bend of the river.",
    "A footpath climbs from the bank towards the village green.",
    "Across the water a ferry is tied to a small wooden landing.",
    "The breeze carries a faint scent of pine from the hill.",
    "In the pottery studio the clay rests under a damp cloth.",
    "Freshly glazed plates are drying near an open window.",
    "The potter draws a leaf pattern with a fine brush.",
    "An apprentice carries a bowl to a shelf lined with clean paper.",
    "The shelves in the workshop are made of pale timber.",
    "A soft bell sounds when someone opens the front door.",
    "A trail through the forest passes a grove of silver birches.",
    "Rain has left the ground soft and dark under the ferns.",
    "The moss on a fallen branch is a vivid shade of green.",
    "Clouds move across the clearing as the wind grows stronger.",
    "A walker stops beside a stream to listen to the birds.",
    "The trail turns downhill near a meadow covered in wildflowers.",
    "Beside the harbor a carpenter is repairing a painted bench.",
    "Sunlight falls across the porch of an old boathouse.",
    "A blue sail is spread on the deck to dry in the breeze.",
    "The shops along the promenade have broad canvas awnings.",
    "A gull glides past the lighthouse towards the open water.",
    "At dusk the harbor lights cast long reflections on the waves.",
    "The bakery shutters open onto a street paved with brick.",
    "A breeze stirs the curtains in the upstairs rooms.",
    "Outside the market a gardener waters the herbs on display.",
    "Baskets of flowers hang beneath a shallow tiled roof.",
    "A cat sleeps by the door.",
    "The clouds thin.",
)


def _questions():
    data = json.loads(QUESTIONS.read_bytes())
    new, old = data["new"], data["old"]
    require(len(new) == 16 and len(old) == 4, "question count")
    rows = new+old
    expected = [f"{prefix}{i+1:02d}" for prefix,n in (("N",16),("O",4)) for i in range(n)]
    require([q["id"] for q in rows] == expected and all(q["clear"] for q in new), "question ids")
    require(all(len({q[k] for q in rows}) == 20 for k in ("template","question","reference")),
            "duplicate item")
    numbers = [int(v) for q in rows for v in re.findall(r"\d+",q["question"]+" "+q["reference"])]
    require(len(set(numbers)) == len(numbers), "repeated explicit operand or answer")
    require(all(len(q["checks"]) == len(set(q["checks"])) == 2 for q in rows), "two derivations")
    previous = catalog7()["feedback7"]["questions7"]
    require([{k:q[k] for k in ("template","question","reference")} for q in old] == previous,
            "old questions changed")
    # Independent integer checks of the two written derivations.
    pairs = [
        ((334-53*5)//3, 53-(53*8-334)//3),
        (math.lcm(16,24), next(i for i in range(24,97,24) if not i%16)),
        (48*30, 39**2-9**2),
        (279%13, 13-(22*13-279)),
        (280*75*110//10000, 308-77),
        (567//7+6, (567+sum(range(0,13,2)))//7),
        (88//(15-4)*15, next(b for b in range(89,250) if (b-88)*15 == b*4)),
        (195-41*((283-195)//(63-41)), (63*195-41*283)//22),
        (math.comb(32,2), sum(range(32))),
        (43*2**3, sum(8 for _ in range(43))),
        (sum(len(str(i)) for i in range(1,144)), 143*3-9*2-90),
        ((252+348)//30, next(s for s in range(1,100) if s*30-348 == 252)),
        (489//17-102//17, len(range(119,477,17))),
        (95+84-(162-33), 84-((162-95)-33)),
        (72*75//(72+128), 100-100*(18+128)//200),
        (12*(35-2), 6*4*33//2),
        (432//(57-21), next(t for t in range(50) if 57*t-21*t == 432)),
        (14*29+9*26, 23*26+14*3),
        (46*2+37, (37+46)+46),
        (11*(73-28), 11*73-11*28),
    ]
    require(all(str(x) == str(y) == q["reference"] for q,(x,y) in zip(rows,pairs,strict=True)),
            "reference mismatch")
    return data


def orders():
    result = []
    for j, cells in enumerate(ROUNDS):
        result.append([f"p8_o_{cell}" if pos == OLD_POSITION[j] else f"p8_n{j+1}_{cell}"
                       for pos,cell in enumerate(cells)])
    return result


def cases():
    data = _questions()
    base = catalog7()["verify"]
    result = {}
    for j, order in enumerate(orders()):
        for position, name in enumerate(order):
            cell = int(name[-1])
            old = position == OLD_POSITION[j]
            items = data["old"] if old else data["new"][4*j:4*j+4]
            result[name] = dict(deepcopy(base), name=name, description=name,
                                questions7=deepcopy(items), old8=old, cell8=cell,
                                step8=bool(cell%2), format8=cell<2, repeat8=START+j,
                                position8=position)
    return result


def _render(tok, question, group):
    marker = "question-body-placeholder"
    before, after = _chat(tok, [("user",marker)]).split(marker)
    prefix = _encode(tok, before+"Background passage for reading only.\n")
    scratch = "\n\nSolve the following math problem.\n"+question
    suffixes = [_encode(tok, scratch+("\n"+STEP if k%2 else "")+("\n"+FORMAT if k<2 else "")+after)
                for k in range(4)]
    space = 512-len(prefix)-max(map(len,suffixes))
    offset = group*6
    included = []
    for j in range(len(BACKGROUND)):
        i = (offset+j)%len(BACKGROUND)
        ids = _encode(tok, BACKGROUND[i]+"\n")
        if len(ids) <= space:
            prefix.extend(ids)
            included.append(i)
            space -= len(ids)
    newline = _encode(tok, "\n")
    require(space>=0 and len(newline)==1 and included, "cannot fit complete question and context")
    outputs = []
    for suffix in suffixes:
        pad = 512-len(prefix)-len(suffix)
        outputs.append(dict(prompt_ids=prefix+newline*pad+suffix, background8=included.copy(),
                            demonstration_lines=[], alignment_tokens=pad))
    require(len({tuple(r["prompt_ids"]) for r in outputs}) == 4, "collapsed prompt conditions")
    return outputs


def _messages(tok):
    def ids(text):
        marker = "assistant-output-placeholder"
        chat = _chat(tok, [("user","Problem"), ("assistant",marker), ("user",text)])
        _, tail = chat.split(marker)
        return _encode(tok,tail)
    texts = {k:v+SUFFIX for k,v in _STATUS.items()}
    options = {k:ids(v) for k,v in texts.items()}
    real = options["incorrect"]
    require(len({tuple(v) for v in options.values()}) == 3 and real and
            all(v and v[0] == real[0] for v in options.values()) and
            getattr(tok,"eos_token_id",real[0]) in (None,real[0]), "feedback envelope")
    for neutral in NEUTRAL:
        message = neutral+SUFFIX
        check = ids(message)
        if len(check)==len(real) and check[0]==real[0] and check not in options.values():
            return dict(feedback_options=options, feedback_text8=texts,
                        observations=[max(options.values(),key=len).copy()],
                        neutral7=check, neutral_text8=message)
    raise ValueError("No registered length-matched neutral verifier")


def plan(case, tokenizer, context=2048, seed=42):
    """Return the same row schema as loads7.plan7, including the longest observation."""
    require(cases().get(case["name"]) == case and seed == 42, "changed P4 design or seed")
    reply = _messages(tokenizer)
    rows = []
    for i,q in enumerate(case["questions7"]):
        prompt = _render(tokenizer,q["question"],i)[case["cell8"]]
        # The old questions rotate across launches. Cancel that seed shift.
        base = seed+(500000-10007*case["cell8"] if case["old8"] else 0)
        for sample in range(2):
            group = f"g{i:04d}"
            row = dict(id=f"{group}-s{sample:03d}", group_id=group, sample_id=sample,
                       question_id=q["id"], source="round8/"+("old" if case["old8"] else "new"),
                       source_line=int(q["id"][1:]), reference=q["reference"], calculator=None,
                       seed=base+2*i+sample, budgets=[192,192], arrival_ms=0, wait_ms=80,
                       **deepcopy(prompt), **deepcopy(reply))
            require(len(row["prompt_ids"])==512 and
                    512+384+len(row["observations"][0]) <= context, "P4 context overflow")
            rows.append(row)
    rows.sort(key=lambda x:(x["sample_id"],x["group_id"]))
    require(len({tuple(p["prompt_ids"]) for p in rows})==4, "distinct prompts")
    return rows


def _window_index(raws, expected):
    windows = {}
    for raw in raws:
        name = raw["case"]
        require(name in expected and name not in windows and raw["strategy"]=="affinity"
                and raw["role"]=="test", "not a unique P4 Affinity test")
        windows[name] = raw
    require(windows.keys()==set(expected), "missing P4 window")
    return windows


def _calls(raw, turn, expected):
    # In particular, the first pass never examines text, scores, lengths, order
    # or counts of second responses. Pre-filtered first-only captures work too.
    def only(records):
        result = {}
        for item in records:
            if item["turn"] != turn:
                continue
            key = item["trajectory"]
            require(key not in result, "duplicate P4 identity")
            result[key] = item
        require(result.keys()==expected, "missing P4 identity")
        return result
    return only(raw["requests"]),only(raw["tokens"])


def _observed(r, a, ref, seed, prompt):
    ids = a["output_ids"]
    strict = judge(a["text"],ref)
    reason = r["finish_reason"]
    require(not r["error"] and not r["rejected"] and not r["retries"] and
            r["seed"]==seed and r["input_tokens"]==len(prompt)
            and r["budget"]==r["issued_budget"]==192 and
            0 < r["output_tokens"]==len(ids)<=192 and r["full"]==(len(ids)==192)
            and (reason=="stop" or (reason=="length" and r["full"])) and
            r["verdict"]==strict and r["reward"]==int(strict=="correct"),
            "wrong P4 call, score or stop")
    return dict(seed=seed, reason=reason, at_cap=int(r["full"]), tokens=len(ids),
                stop_at_cap=int(reason=="stop" and r["full"]), reward=r["reward"],
                strict=strict, input_hash=digest(prompt), output_hash=digest(ids),
                text_hash=digest(a["text"]), input_tokens=len(prompt))


def _suffix(p, ids, neutral=False, status="incorrect"):
    message = p["neutral7"] if neutral else p["feedback_options"][status]
    return p["prompt_ids"]+ids+message[int(ids[-1] == message[0]):]


def _blind(entries):
    # Random-looking, deterministic ordering by content. The index is local
    # to this reading pass. One row per question and exact decoded response.
    texts = {}
    for row in entries:
        text = row.pop("_text")
        key = digest([row["question_id"],text])
        row["passage"] = key
        record = dict(question=row["question"],reference=row["reference"],text=text)
        require(record==texts.setdefault(key,record), "conflicting question or text")
    order = {k:i for i,k in enumerate(sorted(texts),1)}
    for row in entries:
        row["index"] = order[row["passage"]]
    return [dict(index=i,**texts[k]) for k,i in order.items()], entries


def _closed(raws, plans, first=None):
    specs = cases()
    windows = _window_index(raws,specs)
    entries = []
    turn = 1 if first is None else 2
    for name, c in specs.items():
        raw, items = windows[name],plans[name]
        repeat = c["repeat8"]
        require(raw["repeat"]==repeat and raw["plan_hash"]==digest(items) and len(items)==8,
                "P4 launch or plan changed")
        calls,answers = _calls(raw,turn,{p["id"] for p in items})
        for p in items:
            tr, sample = p["id"],p["sample_id"]
            r,a = calls[tr],answers[tr]
            q = c["questions7"][int(p["group_id"][1:])]
            initial = (p["seed"]+(repeat-1)*10007) % 2**31
            second = (initial+1000003) % 2**31
            ident = f"{q['id']}-{c['cell8']}-{sample}"
            require(r["group"]==p["group_id"] and r["sample"]==sample and p["budgets"]==[192,192]
                    and p["reference"]==q["reference"] and p["question_id"]==q["id"]
                    and len(p["prompt_ids"])==512, "P4 frozen identity")
            if turn==1:
                prompt,seed = p["prompt_ids"],initial
                status = r["feedback"]
                require(status==r["verdict"] and r["first_text"]==a["text"] and
                        r["first_hash"]==digest(a["output_ids"]) and
                        a["observation"]==p["feedback_options"][status] and
                        p["feedback_text8"][status]==_STATUS[status]+SUFFIX,
                        "wrong or missing delivered feedback")
            else:
                prev = first[ident]
                require(prev["plan_hash"]==raw["plan_hash"] and
                        prev["window"]==raw["window"] and prev["job"]==raw["job"] and
                        prev["second_seed"]==second, "mismatched continuation")
                seed = second
                prompt = _suffix(p,prev["output_ids"],status=prev["feedback"])
                require(r["history_tokens"]==512+prev["tokens"],"truncated history")
            row = dict(identity=ident, question_id=q["id"], question=q["question"],
                       clear=q["clear"], template=q["template"], reference=q["reference"],
                       old=c["old8"], cell=c["cell8"], position=c["position8"],
                       step=c["step8"], format=c["format8"], sample=sample, trajectory=tr,
                       job=raw["job"], window=raw["window"], repeat=repeat, case=name,
                       plan_hash=raw["plan_hash"], _text=a["text"],
                       **_observed(r,a,q["reference"],seed,prompt))
            if turn==1:
                row.update(output_ids=a["output_ids"], second_seed=second,
                           feedback=status, message=p["feedback_text8"][status],
                           observation=a["observation"])
            entries.append(row)
    require(len({r["identity"] for r in entries})==len(entries)==160, "P4 identity count")
    for k in {(r["question_id"],r["sample"]) for r in entries}:
        quartet = [r for r in entries if (r["question_id"],r["sample"])==k]
        require(len({r["seed"] for r in quartet})==1 and
                {r["cell"] for r in quartet}=={0,1,2,3}, "prompt seed mismatch")
    return _blind(entries)


def first_set(raws, plans):
    """Blind CSV, then private JSON key with only first responses and actual feedback."""
    return _closed(raws,plans)


def _readings(public, keys, labels_a, labels_b, sources):
    require(len(sources)==2 and all(isinstance(s,str) and s.strip() for s in sources) and
            sources[0].strip()!=sources[1].strip(), "separate reader provenance required")
    passages = {int(r["index"]):r for r in public}
    require(len(passages)==len(public) and set(passages)==set(range(1,len(public)+1)) and
            set(passages)=={k["index"] for k in keys}, "passage coverage")
    def read(rows):
        labels = {int(r["index"]):r for r in rows}
        require(len(labels)==len(rows) and labels.keys()==passages.keys() and
                all(r["label"] in LABELS and r["note"].strip() for r in rows),
                "unpaired or invalid blind reading")
        return labels
    one,two = read(labels_a),read(labels_b)
    result = []
    for k in keys:
        i = k["index"]
        item, a,b = passages[i],one[i],two[i]
        require(digest([k["question_id"],item["text"]])==k["passage"] and
                digest(item["text"])==k["text_hash"] and item["question"]==k["question"] and
                str(item["reference"])==k["reference"] and
                judge(item["text"],k["reference"])==k["strict"], "misaligned reading")
        same = a["label"]==b["label"]
        result.append(dict(k, label_a=a["label"],label_b=b["label"], note_a=a["note"],
                           note_b=b["note"], disagreement=int(not same),
                           label=a["label"] if same else "ambiguous"))
    return result


def _seal(data):
    return dict(data,seal=digest(data))


def _gate(gate):
    require(gate["seal"]==digest({k:v for k,v in gate.items() if k!="seal"}) and
            len(gate["rows"])==160 and gate["n"]==len(gate["selected"]) and
            gate["ok"]==(8<=gate["n"]<=16), "inconsistent P4 gate")


def eligibility(first, keys, labels_a, labels_b, sources):
    """Freeze all identities before making any second-response analysis."""
    rows = _readings(first,keys,labels_a,labels_b,sources)
    rows.sort(key=lambda r:(r["question_id"],r["cell"],r["sample"]))
    expected = [f"{q['id']}-{c}-{s}" for q in _questions()["new"]+_questions()["old"]
                for c in range(4) for s in range(2)]
    require([r["identity"] for r in rows]==expected, "changed P4 selection domain")
    selected = {}
    for r in rows:
        checks = dict(new=not r["old"], clear=r["clear"], below_cap=not r["at_cap"],
                      strict_error=r["strict"]=="incorrect", semantic_error=r["label"]=="wrong",
                      numeric_cue=r["feedback"]=="incorrect" and
                      r["message"]==_STATUS["incorrect"]+SUFFIX)
        failed = [name for name,ok in checks.items() if not ok]
        r.update(excluded=failed, eligible=not failed, selected=False)
        if not failed and r["question_id"] not in selected:
            selected[r["question_id"]] = r["identity"]
            r["selected"] = True
    return _seal(dict(rows=rows, selected=list(selected.values()), n=len(selected),
                      ok=8<=len(selected)<=16, sources=list(sources),
                      first_digest=digest(first), keys_digest=digest(keys)))


def last_set(raws, plans, gate):
    """Run only after the caller has archived the sealed eligibility object."""
    _gate(gate)
    captures = list(raws)
    _, keys = first_set(captures, plans)
    require(digest(keys)==gate["keys_digest"], "first answer or verifier changed after selection")
    return _closed(captures,plans,{r["identity"]:r for r in gate["rows"]})


def _score_pair(first, last):
    a,b = first["label"],last["label"]
    gain = last["reward"]-first["reward"]
    known = "ambiguous" not in (a,b)
    fields = ("index","seed","tokens","input_tokens","reason","at_cap","stop_at_cap","strict",
              "reward","label","label_a","label_b","disagreement","input_hash","output_hash",
              "text_hash")
    row = {k:first[k] for k in ("identity","question_id","old","cell","step","format","sample",
                                  "case","repeat","window","feedback","eligible","selected")}
    for prefix,item in (("first_",first),("last_",last)):
        row.update({prefix+k:item[k] for k in fields})
    semantic = None if not known else int(b=="correct")-int(a=="correct")
    change = ("loss" if gain<0 else "unchanged" if gain==0 else "ambiguous" if b!="correct"
              else "format" if a=="correct" and first["strict"]=="format"
              else "number" if a=="wrong" else "ambiguous")
    row.update(gain=gain, change=change, semantic_pair=a+"->"+b, semantic_gain=semantic,
               ambiguous=int(not known), corrected_after_cue=int(first["eligible"] and
                   b=="correct" and last["reward"]==1),
               text_pair=digest([first["question_id"], first["text_hash"],last["text_hash"]]),
               id_pair=digest([first["output_hash"],last["output_hash"]]))
    return row


def _counts(items):
    result = dict(trajectories=len(items), questions=len({r["question_id"] for r in items}),
                  unique_pairs=len({r["text_pair"] for r in items}),
                  unique_id_pairs=len({r["id_pair"] for r in items}),
                  numeric_cues=sum(r["feedback"]=="incorrect" for r in items),
                  below_cap_cues=sum(r["feedback"]=="incorrect" and not r["first_at_cap"]
                                     for r in items),
                  semantic_errors=sum(r["first_label"]=="wrong" for r in items),
                  semantic_errors_cued=sum(r["feedback"]=="incorrect" and
                                            r["first_label"]=="wrong" for r in items),
                  eligible_questions=len({r["question_id"] for r in items if r["eligible"]}),
                  eligible=sum(r["eligible"] for r in items), selected=sum(r["selected"] for r in items),
                  gain=sum(r["gain"]>0 for r in items), loss=sum(r["gain"]<0 for r in items),
                  format_gain=sum(r["change"]=="format" for r in items),
                  number_gain=sum(r["change"]=="number" for r in items),
                  ambiguous_gain=sum(r["change"]=="ambiguous" for r in items),
                  ambiguous=sum(r["ambiguous"] for r in items),
                  semantic_gain=sum(r["semantic_gain"]==1 for r in items),
                  semantic_loss=sum(r["semantic_gain"]==-1 for r in items),
                  corrected_after_cue=sum(r["corrected_after_cue"] for r in items))
    for prefix in ("first_","last_"):
        for k in ("reward","tokens","at_cap","stop_at_cap","disagreement"):
            result[prefix+k] = sum(r[prefix+k] for r in items)
        result[prefix+"ambiguous"] = sum(r[prefix+"label"]=="ambiguous" for r in items)
        result[prefix+"length"] = sum(r[prefix+"reason"]=="length" for r in items)
        result[prefix+"stop"] = sum(r[prefix+"reason"]=="stop" for r in items)
        result[prefix+"unique_texts"] = len({(r["question_id"],r[prefix+"text_hash"]) for r in items})
    return result


def summarize(gate, last, last_keys, labels_a, labels_b, sources):
    """All observed continuations stay in the closed-loop tables, even with a failed gate."""
    _gate(gate)
    values = _readings(last,last_keys,labels_a,labels_b,sources)
    by_id = {r["identity"]:r for r in values}
    require(len(by_id)==len(values)==160, "missing or duplicate second answer")
    pairs, by_group, by_cell = [],defaultdict(list),defaultdict(list)
    for first in gate["rows"]:
        second = by_id[first["identity"]]
        require(first["second_seed"]==second["seed"] and first["window"]==second["window"],
                "P4 continuation pairing")
        pair = _score_pair(first,second)
        pairs.append(pair)
        by_group[pair["old"],pair["cell"],pair["question_id"]].append(pair)
        by_cell[pair["old"],pair["cell"]].append(pair)
    groups, cells = [], []
    for (old,cell,qid),items in sorted(by_group.items()):
        require(len(items)==2 and {r["sample"] for r in items}=={0,1},"P4 group")
        g = dict(old=old,cell=cell,question_id=qid,**_counts(items))
        for s in ("first","last"):
            g[s+"_informative"] = int(items[0][s+"_reward"] != items[1][s+"_reward"])
        groups.append(g)
    for (old,cell),items in sorted(by_cell.items()):
        c = dict(old=old,cell=cell,format=cell<2,step=bool(cell%2),**_counts(items))
        for s in ("first","last"):
            c[s+"_informative"] = sum(g[s+"_informative"] for g in groups
                                      if (g["old"],g["cell"])==(old,cell))
        cells.append(c)
    totals = [dict(old=old,**_counts([r for r in pairs if r["old"]==old])) for old in (False,True)]
    questions, distinct = [], []
    for qid in sorted({r["question_id"] for r in pairs}):
        group = [r for r in pairs if r["question_id"]==qid]
        pick = next((r["identity"] for r in group if r["selected"]),None)
        questions.append(dict(question_id=qid,old=group[0]["old"],pick=pick,**_counts(group)))
        for key in sorted({r["text_pair"] for r in group}):
            matching = [r for r in group if r["text_pair"]==key]
            item = {k:matching[0][k] for k in ("old","question_id","text_pair","semantic_pair",
                    "first_index","last_index","first_strict","last_strict","feedback","gain","change")}
            item.update(occurrences=len(matching), members=[r["identity"] for r in matching],
                        selected=any(r["selected"] for r in matching),
                        eligible=any(r["eligible"] for r in matching))
            distinct.append(item)
    return dict(trajectories=pairs,groups=groups,conditions=cells,totals=totals,
                questions=questions, distinct=distinct, second_readings=values,
                sources=list(sources), gate_seal=gate["seal"])


def replay(gate, plans):
    """Make capped, *single-call* prompts in question order, retaining the original seeds.

    No repeat of the first turn. Use repeat=1 in the engine so its seed offset is zero.
    The count of one-call trajectories determines effective concurrency in a short last window.
    """
    _gate(gate)
    if not gate["ok"]:
        return []
    picks = [r for r in gate["rows"] if r["selected"]]
    require([r["identity"] for r in picks]==gate["selected"] and
            len({r["question_id"] for r in picks})==gate["n"], "selection drift")
    windows = []
    for start in range(0,len(picks),8):
        batch = picks[start:start+8]
        order = ("incorrect","neutral") if start==0 else ("neutral","incorrect")
        for arm in order:
            name = f"p8_follow_{start//8}_{arm}"
            c = dict(name=name, description=name, kind="math", fixed=False, groups=len(batch),
                     samples_per_prompt=1, concurrency=len(batch), prompt_tokens=0,
                     output_tokens=[192], turns=1, ordering="grouped", tool_wait_ms=0)
            entries = []
            for j,r in enumerate(batch):
                source = plans[r["case"]]
                p, = [p for p in source if p["id"]==r["trajectory"]]
                require(digest(source)==r["plan_hash"] and r["eligible"] and
                        r["feedback"]=="incorrect" and p["feedback_options"]["incorrect"]==r["observation"]
                        and digest(r["output_ids"])==r["output_hash"], "replay source changed")
                full = _suffix(p,r["output_ids"])
                neutral = _suffix(p,r["output_ids"],neutral=True)
                require(len(full)==len(neutral) and full!=neutral and len(full)+192<=2048,
                        "unmatched replay prompts")
                group = f"g{j:04d}"
                entries.append(dict(id=group+"-s000",group_id=group,sample_id=0,
                                    budgets=[192], seed=r["second_seed"], arrival_ms=0, wait_ms=0,
                                    source="round8/replay", source_line=p["source_line"],
                                    prompt_ids=full if arm=="incorrect" else neutral,
                                    observations=[], reference=r["reference"],calculator=None,
                                    question_id=r["question_id"], origin=r["identity"],
                                    first_output_hash=r["output_hash"], cue=arm))
            require(len({p["seed"] for p in entries})==len(entries),"duplicate follow-up seed")
            windows.append(dict(name=name,case=c,plan=entries,repeat=1,arm=arm,strategy="affinity"))
    return windows


def replay_set(raws, gate, plans):
    """Optional separate blinded set of paired follow-up outputs."""
    design = replay(gate,plans)
    require(design, "no admitted follow-up cohort")
    windows = _window_index(raws,[w["name"] for w in design])
    picks = {r["identity"]:r for r in gate["rows"] if r["selected"]}
    entries = []
    for win in design:
        raw, items = windows[win["name"]],win["plan"]
        require(raw["repeat"]==1 and raw["plan_hash"]==digest(items),"follow-up plan changed")
        calls,answers = _calls(raw,1,{p["id"] for p in items})
        for p in items:
            r,a = calls[p["id"]],answers[p["id"]]
            origin = picks[p["origin"]]
            entries.append(dict(arm=win["arm"], identity=p["origin"], window=raw["window"],
                                question_id=p["question_id"], question=origin["question"],
                                reference=p["reference"], _text=a["text"],
                                **_observed(r,a,p["reference"],p["seed"],p["prompt_ids"])))
    return _blind(entries)


def replay_summary(gate, public, keys, labels_a, labels_b, sources):
    _gate(gate)
    require(gate["ok"], "follow-up not admitted")
    answers = _readings(public,keys,labels_a,labels_b,sources)
    idx = {(a["identity"],a["arm"]):a for a in answers}
    require(len(idx)==len(answers)==gate["n"]*2, "follow-up cardinality")
    pairs = []
    for ident in gate["selected"]:
        a,b = idx[ident,"incorrect"],idx[ident,"neutral"]
        require(a["seed"]==b["seed"] and a["input_tokens"]==b["input_tokens"] and
                a["input_hash"]!=b["input_hash"],"follow-up not matched")
        row = dict(identity=ident,question_id=a["question_id"],seed=a["seed"],
                   input_tokens=a["input_tokens"],same_output=int(a["output_hash"]==b["output_hash"]),
                   same_text=int(a["text_hash"]==b["text_hash"]),gain=a["reward"]-b["reward"])
        for item in (a,b):
            row.update({item["arm"]+"_"+k:item[k] for k in
                        ("index","reward","label","tokens","reason","at_cap","disagreement")})
        pairs.append(row)
    return dict(pairs=pairs,readings=answers,sources=list(sources),gate_seal=gate["seal"])
