"""Reproduce dispatch decisions from frozen plans, then perturb the evidence."""

import unittest
from copy import deepcopy

from rollout_bench.decision_check import check_decisions
from rollout_bench.runner import dispatch
from rollout_bench.study3 import POLICIES, plan_for, scenario, states_for
from test_affinity import FakeClient
from test_round3_data import CharacterTokenizer


def run(case, strategy, pool, apc):
    repeat = 2
    plan = plan_for(case, CharacterTokenizer(), 2**31 - 3)
    cls = POLICIES[strategy]
    policy = cls(pool, 16, apc == "on") if cls else None
    trace = {}
    rows, tokens, duration = dispatch(scenario(case), FakeClient(), states_for(plan, repeat),
                                      "salt", case["fixed"], policy, trace=trace,
                                      chat_observations=case["kind"] == "tool")
    raw = dict(trace=trace, requests=rows, tokens=tokens, duration=duration, strategy=strategy,
               policy=policy.stats() if policy else {}, repeat=repeat)
    return (plan, case, repeat, strategy, pool, apc), raw


def crossing_window():
    # A timer becomes due between dispatch's queue check and the decision's
    # first timestamp. It can legally wake on the following scheduling pass.
    case = dict(name="timer", kind="tool", groups=2, samples_per_prompt=1,
                concurrency=1, prompt_tokens=1, output_tokens=[1, 1],
                fixed=True, ordering="grouped", tool_wait_ms=10)
    plan = [dict(id=k, group_id=k, sample_id=0, prompt_ids=[i], budgets=[1, 1],
                 observations=[[4]], seed=i) for i, k in enumerate("ab")]
    decisions, rows, tokens = [], [], []
    for k, turn, when, start, end, queue in (
        ("a", 1, 10, 20, 30, 20), ("b", 1, 40.01, 41, 42, 41),
        ("a", 2, 44, 45, 46, 5), ("b", 2, 53, 54, 55, 2),
    ):
        decisions.append(dict(active=[], chosen=k, cost_ns=1000, index=0,
                              ns=round(when * 1e6) + 10**9, turn=turn,
                              waiting=2 if k == "a" and turn == 1 else 1))
        rows.append(dict(trajectory=k, turn=turn, input_tokens=1 if turn == 1 else 3,
                         history_tokens=0 if turn == 1 else 2, budget=1, output_tokens=1,
                         seed=int(k == "b") + (turn - 1) * 1_000_003, error=None,
                         start_s=start / 1000, end_s=end / 1000, client_queue_ms=queue))
        tokens.append(dict(trajectory=k, turn=turn, output_ids=[9]))
    raw = dict(trace=dict(zero=1., decisions=decisions), duration=.055, repeat=1,
               requests=rows, tokens=tokens, strategy="baseline", policy={})
    return (plan, case, 1, "baseline", 148, "on"), raw


class DecisionTests(unittest.TestCase):
    def test_replay_overlapping_tools_all_strategies(self):
        for strategy in POLICIES:
            for apc in ("on", "off"):
                case = dict(name="check", kind="tool", groups=4, samples_per_prompt=2,
                            concurrency=6, prompt_tokens=0, output_tokens=[16, 32],
                            fixed=apc == "on", ordering="random", tool_wait_ms=1)
                args, raw = run(case, strategy, 64, apc)
                before = deepcopy((args, raw))
                self.assertIsNone(check_decisions(*args, raw))
                self.assertEqual((args, raw), before)

    def test_timing_boundary_and_impossible_transitions(self):
        args, raw = crossing_window()
        self.assertIsNone(check_decisions(*args, raw))
        for table, index, patch in (
            ("decisions", 1, {"waiting": 2, "ns": 1_038_000_000}),
            ("decisions", 1, {"active": ["a"]}),
            ("decisions", 2, {"waiting": 2}),
            ("decisions", 2, {"cost_ns": 12_000_000}),
            ("decisions", 2, {"cost_ns": -1}),
            ("decisions", 2, {"chosen": "b"}),
            ("decisions", 3, {"ns": 1_055_000_000}),
            ("requests", 0, {"end_s": .041}),
            ("requests", 1, {"client_queue_ms": 0}),
            ("requests", 2, {"history_tokens": 1}),
            ("requests", 3, {"budget": 2}),
            ("requests", 3, {"seed": 1}),
            ("tokens", 0, {"output_ids": []}),
            ("tokens", 1, {"output_ids": [4]}),  # changes observation boundary
            ("tokens", 1, {"trajectory": "a"}),
        ):
            modified = deepcopy(raw)
            (modified["trace"] if table == "decisions" else modified)[table][index].update(patch)
            with self.subTest(table=table, patch=patch), self.assertRaises(ValueError):
                check_decisions(*args, modified)

    def test_deferrals_require_capacity_and_real_progress(self):
        case = dict(name="tight", kind="synthetic", groups=3, samples_per_prompt=1,
                    concurrency=3, prompt_tokens=128, output_tokens=[32],
                    fixed=True, ordering="grouped", tool_wait_ms=0)
        args, raw = run(case, "affinity", 10, "off")
        self.assertIsNone(check_decisions(*args, raw))
        self.assertEqual(raw["policy"]["admission_deferrals"], 2)
        decision = raw["trace"]["decisions"][1]
        self.assertIsNone(decision["index"])
        for patch in ({"index": 0}, {"chosen": "g0001-s000"}, {"active": []},
                      {"active": ["g0000-s000"] * 2}, {"active": ["g0002-s000"]}):
            changed = deepcopy(raw)
            changed["trace"]["decisions"][1].update(patch)
            with self.subTest(patch=patch), self.assertRaises(ValueError):
                check_decisions(*args, changed)
        raw["policy"]["admission_deferrals"] += 1
        with self.assertRaisesRegex(ValueError, "counters"):
            check_decisions(*args, raw)
