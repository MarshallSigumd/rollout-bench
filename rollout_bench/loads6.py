"""Round-six transfer, arrivals and feedback. All original plans stay unchanged."""
from __future__ import annotations

from copy import deepcopy

from .plans5 import catalog, plan5
from .round3_data import _align


def _problems():
    """Return fresh, JSON-safe question metadata, frozen alongside each case.

    The split is by operation *and* operands. Only the question and the common
    instruction enter the model input. A seed changes sampling, never the task.
    """
    unseen = [
        ("elapsed", "An audio guide runs for 2 hours and 34 minutes. A visitor has listened "
         "to 71 minutes. How many minutes of the guide are left?", 2*60+34-71),
        ("capacity", "A field trip has 157 students and 12 teachers. Each van has room for "
         "14 passengers in addition to its driver. What is the fewest vans they need?",
         (157+12+13)//14),
        ("perimeter", "A rectangular orchard is 43 meters long and 31 meters wide. Its fence "
         "has a 5 meter gap for a gate. How many meters of fencing are used?", 2*(43+31)-5),
        ("ratio", "An aquarium has three times as many goldfish as guppies. It has 84 fish "
         "in all and no other fish. How many goldfish does it have?", 84//4*3),
    ]
    dev, evaluation = [], []
    for a, b, c in ((51, 32, 14), (63, 18, 29)):
        dev.append(("add_subtract", f"A library had {a} maps. It received {b} more and "
                    f"lent out {c}. How many maps are left in the library?", a+b-c))
    for a, b, c in ((13, 7, 22), (16, 9, 36)):
        dev.append(("multiply_add", f"A museum has {a} rooms with {b} paintings in each. "
                    f"There are another {c} paintings in storage. How many paintings "
                    "does the museum have in total?", a*b+c))
    for a, b, c in ((206, 26, 12), (277, 37, 10)):
        if (a-b) % c:
            raise ValueError("Distribution must be exact")
        evaluation.append(("subtract_divide", f"A bakery made {a} rolls and donated {b}. "
                           f"It split the remaining rolls equally among {c} cafes. "
                           "How many rolls did each cafe receive?", (a-b)//c))
    for a, b, c in ((23, 19, 8), (28, 33, 11)):
        evaluation.append(("add_multiply", f"Each day a ferry carried {a} passengers "
                           f"in the morning and {b} in the evening. How many passenger "
                           f"trips did it provide over {c} days?", (a+b)*c))
    return {
        name: [dict(template=t, question=q, reference=str(v)) for t, q, v in rows]
        for name, rows in (("unseen6", unseen), ("feedback_dev6", dev),
                           ("feedback_eval6", evaluation))
    }


def catalog6():
    cases = catalog()

    def variant(name, base, **changes):
        cases[name] = dict(deepcopy(cases[base]), name=name, description=name, **changes)

    # Same initial burst, same order and length mix. Scale only the later gaps.
    variant("dense6", "stream_tail", arrivals=[0, 0, 0, 0, 10, 20, 30, 50])
    variant("sparse6", "stream_tail", arrivals=[0, 0, 0, 0, 500, 1000, 1500, 2500])
    for prefix, base in (("long", "long_tool"), ("multi", "multi_eos")):
        # The parent is already the fixed 250 ms condition.
        for suffix, short in (("_now", "tool_now"), ("80", "wait80"), ("1000", "wait1000")):
            variant(prefix+suffix, base, tool_wait_ms=cases[short]["tool_wait_ms"])
        variant(prefix+"_jitter", base, waits=cases["jitter"]["waits"].copy())
    for name, questions in _problems().items():
        variant(name, "four" if name == "unseen6" else "verify", questions6=questions)
    return cases


def plan6(c, tok, context, seed=42):
    """Reuse all trajectory identities, budgets, observations and feedback options."""
    name = c["name"]
    if name not in ("unseen6", "feedback_dev6", "feedback_eval6"):
        return plan5(c, tok, context, seed)
    if c != catalog6()[name]:
        raise ValueError(f"Changed frozen question set or geometry in {name}")

    # The original generator checks total context using the longest possible
    # feedback. Aligning the replacement input to the same length preserves it.
    plan = plan5(c, tok, context, seed)
    instruction = ("Think step by step. End with #### <number>." if name == "unseen6" else
                   "Solve the problem. On the final line write four hash signs "
                   "followed by a space and the numeric answer only. Use this format: #### <number>.")
    tasks = []
    for i, item in enumerate(c["questions6"]):
        query = "Q: " + item["question"] + "\n" + instruction
        ids, demos, pad = _align(tok, query, c["prompt_tokens"], i)
        tasks.append(dict(prompt_ids=ids, demonstration_lines=demos, alignment_tokens=pad,
                          source="round6/"+name, source_line=i+1, reference=item["reference"]))
    if len({tuple(t["prompt_ids"]) for t in tasks}) != c["groups"]:
        raise ValueError("Tokenizer collapsed distinct problems")
    for row in plan:
        task = tasks[int(row["group_id"][1:])]
        if len(task["prompt_ids"]) != len(row["prompt_ids"]):
            raise ValueError("Question replacement changed the input length")
        row.update(deepcopy(task))
    return plan
