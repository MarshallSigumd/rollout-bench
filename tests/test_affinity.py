"""CPU checks of the fourth policy and the paired four-policy study design."""

import itertools
import random
import unittest

from rollout_bench.admission import SpanAdmission
from rollout_bench.affinity import AffinityAdmission
from rollout_bench.client import Completion
from rollout_bench.runner import State, dispatch
from rollout_bench.study3 import POLICIES, digest, plan_for, scenario, states_for, windows
from rollout_bench.workloads import Trajectory
from test_round3_data import CharacterTokenizer


def state(prompt, *budgets, name="x", group="g", turn=1):
    return State(Trajectory(name, group, 0, list(prompt), budgets, 0), [], turn=turn)


class AffinityTests(unittest.TestCase):
    def test_prefix_beats_length_only_with_live_matching_token_paths(self):
        live = state(range(48), 4, group="a")
        long = state(range(48), 128, group="a")
        long.prompt[0] = 99  # same group label and final blocks, different first block
        short = state(range(48), 32, group="b")
        ready = [long, short]
        policy = AffinityAdmission(148, 16, True)
        self.assertEqual(policy.choose(ready, []), 0)
        self.assertEqual(policy.choose(ready, [live]), 1)
        self.assertEqual(policy.stats()["extra_live_matches"], 2)
        self.assertEqual(policy.affinity_moves, 1)
        self.assertEqual(policy.priority_moves, 1)
        self.assertEqual(policy.backfills, 0)
        self.assertEqual(policy.choose(ready, []), 0)
        off = AffinityAdmission(148, 16, False)
        self.assertEqual(off.choose(ready, [live]), 0)
        self.assertEqual(off.affinity_moves, 0)
        self.assertEqual(ready, [long, short])

    def test_resume_priority_stable_ties_and_capacity_backfill(self):
        live = state(range(33), 16)
        fresh = state(range(33), 32)
        first = state([9] * 33, 200, 16, turn=2)
        second = state(range(33), 1, 32, turn=2)
        ready = [fresh, first, second]
        self.assertEqual(AffinityAdmission(6, 16, True).choose(ready, [live]), 1)
        tight = AffinityAdmission(5, 16, True)
        self.assertEqual(tight.choose(ready, [live]), 2)
        self.assertEqual(tight.backfills, 1)
        self.assertEqual(tight.affinity_moves, 0)
        self.assertIsNone(tight.choose([first, fresh], [live, second]))
        self.assertEqual(tight.deferrals, 1)
        self.assertEqual(tight.choose([first], []), 0)
        self.assertEqual(tight.reserved_peak, 5)
        equal = state(range(33), 32)
        self.assertEqual(tight.choose([fresh, equal], [live]), 0)
        with self.assertRaises(ValueError):
            tight.choose([state(range(80), 2)], [])

    def test_fanout_exact_full_budget_reservations(self):
        for policy, count, peak in ((SpanAdmission, 2, 144), (AffinityAdmission, 8, 135)):
            ready = [state([g] * 1024, 128) for _ in range(8) for g in (1, 2)]
            live = []
            admission = policy(148, 16, True)
            while len(live) < 8:
                index = admission.choose(ready, live)
                if index is None:
                    break
                live.append(ready.pop(index))
            self.assertEqual(len(live), count)
            self.assertEqual(admission.reserved_peak, peak)
            self.assertEqual(sum(r.trajectory.budgets[0] for r in ready + live), 2048)

    def test_finite_drain_against_independent_block_sets(self):
        rng = random.Random(1294)
        for share, _ in itertools.product((False, True), range(30)):
            ready = []
            for i in range(12):
                prompt = [rng.randrange(2)] * 32 + [rng.randrange(3)] * rng.randint(1, 48)
                ready.append(state(prompt, rng.randint(1, 48), rng.randint(1, 48),
                                   name=str(i), turn=rng.choice([1, 1, 2])))
            rng.shuffle(ready)
            live, issued = [], []
            policy = AffinityAdmission(12, 16, share)

            def paths(s):
                return {tuple(s.prompt[:n]) for n in range(16, len(s.prompt), 16)} if share else set()

            def reserved(batch):
                edges = set().union(*(paths(s) for s in batch))
                return len(edges) + sum((len(s.prompt) + s.trajectory.budgets[s.turn-1] + 14)
                                        // 16 - len(paths(s)) for s in batch)

            while ready:
                occupied = set().union(*(paths(s) for s in live))
                feasible = [i for i, s in enumerate(ready) if reserved(live + [s]) <= 12]

                def rank(i):
                    s = ready[i]
                    if s.turn == 2:
                        return (0, i)
                    return (1, -len(paths(s) & occupied), -s.trajectory.budgets[0], i)

                want = min(feasible, key=rank, default=None)
                self.assertEqual(policy.choose(ready, live), want)
                if want is None:
                    self.assertTrue(live)
                    live.pop(rng.randrange(len(live)))
                else:
                    live.append(ready.pop(want))
                    issued.append(live[-1].trajectory.id)
                    self.assertLessEqual(reserved(live), 12)
            self.assertCountEqual(issued, map(str, range(12)))
            self.assertEqual(policy.admitted, 12)
            self.assertLessEqual(policy.reserved_peak, 12)


class FakeClient:
    """Return the assistant delimiter only when simulating natural termination."""
    def complete(self, prompt, budget, seed, salt, fixed):
        ids = [7] * budget if fixed else [7] * (1 + seed % 3) + [ord("<")]
        return Completion(ids, 0.1, 0.1, 0, "length" if fixed else "stop")


class PairingTests(unittest.TestCase):
    case = dict(name="paired", kind="math", groups=4, samples_per_prompt=4,
                concurrency=4, prompt_tokens=0, output_tokens=[16, 64, 32],
                fixed=True, ordering="grouped", tool_wait_ms=0)
    tokenizer = CharacterTokenizer()

    def test_each_slot_and_each_ordered_adjacent_pair_once_per_case(self):
        cases = [dict(self.case, name=str(n)) for n in range(5)]
        data = list(windows(dict(repeats=4, cases=cases)))
        self.assertEqual(set(POLICIES), {"baseline", "kv", "span", "affinity"})
        self.assertEqual(len({name for _, _, _, name in data}), 4 * 4 * len(cases))
        for case in cases:
            arms = [[p for c, r, p, _ in data if c == case and r == repeat]
                    for repeat in range(1, 5)]
            for group in arms + list(zip(*arms)):
                self.assertCountEqual(group, POLICIES.keys())
            pairs = [pair for arm in arms for pair in zip(arm, arm[1:])]
            self.assertCountEqual(pairs, itertools.permutations(POLICIES, 2))

    def test_order_does_not_reassign_seeds_prompts_or_variable_budgets(self):
        seed = 2**31 - 3
        for samples in (1, 2, 4, 8):
            case = dict(self.case, samples_per_prompt=samples)
            grouped = plan_for(case, self.tokenizer, seed)
            self.assertEqual(len(grouped), 4 * samples)
            self.assertEqual(len({tuple(x["prompt_ids"]) for x in grouped}), 4)
            self.assertEqual([x["sample_id"] for x in grouped], list(range(samples)) * 4)
            expected = [(seed + i) % 2**31 for i in range(len(grouped))]
            self.assertEqual([x["seed"] for x in grouped], expected)
            for order in ("interleaved", "random"):
                params = dict(case, ordering=order)
                items = plan_for(params, self.tokenizer, seed)
                self.assertEqual(sorted(items, key=lambda x: x["id"]), grouped)
                self.assertEqual(items, plan_for(params, self.tokenizer, seed))
                if order == "interleaved":
                    self.assertEqual([x["sample_id"] for x in items],
                                     [n for n in range(samples) for _ in range(4)])
                else:
                    self.assertNotEqual(items, grouped)
            repeat = states_for(grouped, 2)
            self.assertEqual([s.trajectory.seed for s in repeat],
                             [(s + 10007) % 2**31 for s in expected])

    def test_two_turn_histories_and_work_preserved_in_all_arms(self):
        for fixed in (False, True):
            case = dict(self.case, kind="tool", fixed=fixed, output_tokens=[16, 32],
                        samples_per_prompt=2, ordering="random", tool_wait_ms=1)
            plan = plan_for(case, self.tokenizer, 5)
            frozen = digest(plan)
            identities = set()
            for name, policy in POLICIES.items():
                states = states_for(plan, 2)
                admission = policy(148, 16, True) if policy else None
                trace = {}
                rows, outputs, _ = dispatch(scenario(case), FakeClient(), states, name,
                                            fixed, admission, trace=trace, chat_observations=True)
                self.assertEqual(len(rows), len(plan) * 2)
                self.assertEqual(len({r["seed"] for r in rows}), len(rows))
                self.assertFalse(any(r["error"] for r in rows))
                self.assertEqual(sum(r["budget"] for r in rows), 8 * 48)
                self.assertEqual(sum(d["index"] is not None for d in trace["decisions"]), 16)
                identities.add(tuple(sorted((r["trajectory"], r["turn"], r["seed"],
                                             r["input_tokens"], r["budget"], r["output_tokens"],
                                             r["finish_reason"]) for r in rows)))
                first = {r["trajectory"]: r["output_ids"] for r in outputs if r["turn"] == 1}
                for s in states:
                    prefix = s.trajectory.prompt_ids + first[s.trajectory.id]
                    self.assertEqual(s.prompt, prefix + s.observations[0][0 if fixed else 1:])
                self.assertEqual(digest(plan), frozen)
            self.assertEqual(len(identities), 1)

    def test_context_overflow_is_rejected_without_truncation(self):
        for kind in ("math", "synthetic", "tool"):
            budgets = [512, 512] if kind == "tool" else [1025]
            case = dict(self.case, kind=kind, prompt_tokens=1024, output_tokens=budgets)
            with self.subTest(kind=kind), self.assertRaisesRegex(ValueError, "context"):
                plan_for(case, self.tokenizer, 0)
