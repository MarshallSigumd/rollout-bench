"""Independent capacity checks and bounded streams. No model or GPU required."""

from collections import Counter
import random
import unittest

from rollout_bench.adaptive import Adaptive, PrefixIndex
from rollout_bench.admission import Admission
from rollout_bench.client import Completion
from rollout_bench.round4_stream import arrivals, simulate
from rollout_bench.runner import State, dispatch
from rollout_bench.workloads import Scenario, Trajectory


def request(name, token=1, n=1024, budget=128, *, group="decoy", later=None):
    caps = (budget,) if later is None else (budget, later)
    return State(Trajectory(name, group, 0, [token]*n, caps, 0),
                 [] if later is None else [[19, 20]])


def edges(s, size, apc):
    """Reference uses complete tuples from position zero, no interned nodes."""
    if not apc:
        return set()
    return {tuple(s.prompt[:i]) for i in range(size, len(s.prompt), size)}


def full_cost(states, size, apc):
    priv, shared = 0, set()
    for s in states:
        path = edges(s, size, apc)
        length = len(s.prompt) + s.trajectory.budgets[s.turn-1] - 1
        priv += (length+size-1)//size - len(path)
        shared.update(path)
    return priv + len(shared)


class PrefixTests(unittest.TestCase):
    def test_incremental_matches_rebuild_including_turn_change_and_last_release(self):
        rng = random.Random(42017)
        for apc in (False, True):
            for block in (4, 16):
                idx = PrefixIndex(Admission(256, block, apc))
                states = []
                for i in range(28):
                    s = request(str(i), i % 3, rng.choice([1, 15, 16, 17, 32, 33, 48, 76]),
                                rng.randrange(1, 64), later=rng.randrange(1, 64))
                    s.prompt += [i % 2] * rng.randrange(1, 32)
                    states.append(s)
                for step in range(100):
                    if step == 50:
                        for s in states[::2]:
                            s.turn += 1
                            s.prompt += [3]*33
                    active = rng.sample(states, k=rng.randrange(9))
                    idx.sync(active)
                    expected = Counter(edge for s in active for edge in edges(s, block, apc))
                    self.assertEqual(sorted(idx.refs.values()), sorted(expected.values()))
                    self.assertEqual(idx.reserved, full_cost(active, block, apc))
                    for s in states:
                        self.assertEqual(idx.hits(idx.path(s)),
                                         len(expected.keys() & edges(s, block, apc)))
                    idx.sync(active[::-1])
                    self.assertEqual(idx.reserved, full_cost(active, block, apc))
                idx.sync([])
                self.assertEqual((idx.refs, idx.reserved, idx.live), ({}, 0, {}))

    def test_pending_path_is_not_live_exact_block_end_private_and_divergence_persists(self):
        idx = PrefixIndex(Admission(148, 16, True))
        ready, same, different = [request(k, n=64) for k in ("a", "b", "c")]
        different.prompt[17] += 1
        path = idx.path(same)
        self.assertEqual(len(path), 3)
        self.assertEqual(idx.hits(path), 0)
        idx.sync([ready, same])
        self.assertEqual(idx.hits(idx.path(different)), 1)
        idx.sync([same])
        self.assertEqual(idx.hits(path), 3)
        idx.sync([])
        self.assertEqual(idx.hits(path), 0)


class SelectionTests(unittest.TestCase):
    def test_fanout_uses_actual_prompt_and_preserves_generation(self):
        ready = [request(str(i), i % 2, group=str(i)) for i in range(16)]
        p = Adaptive(148, 16, True, 8)
        active = []
        for _ in range(8):
            i = p.choose_at(ready, active, 0)
            active.append(ready.pop(i))
            if len(active) == 2:
                self.assertEqual(p.last["reason"], "parallel")
                self.assertEqual((p.last["span_cost"], p.last["live_cost"]), (72, 9))
                self.assertEqual((p.last["span_fit"], p.last["live_fit"]), (1, 7))
        self.assertEqual({s.prompt[0] for s in active}, {0})
        self.assertEqual(p.reserved_peak, full_cost(active, 16, True))
        self.assertEqual(p.reserved_peak, 135)
        self.assertEqual(sum(s.trajectory.budgets[0] for s in ready+active), 2048)
        self.assertGreater(p.stats()["extra_live_matches"], 0)

    def test_fast_routes_and_no_apc(self):
        for groups, length, route in (
                ([0, 1, 2, 3], 1024, "unique"),
                ([0, 0, 1, 1], 1024, "clustered"),
                ([0, 1, 2, 3]*4, 256, "room")):
            ready = [request(str(i), g, length) for i, g in enumerate(groups)]
            p = Adaptive(148, 16, True, 8)
            self.assertEqual(p.choose_at(ready, [], 0), 0)
            self.assertEqual(p.route, route)
        p = Adaptive(148, 16, False, 8)
        ready = [request(str(i)) for i in range(4)]
        live = []
        for _ in range(2):
            live.append(ready.pop(p.choose_at(ready, live, 0)))
        self.assertIsNone(p.choose_at(ready, live, 0))
        self.assertEqual((p.route, p.shared_peak, p.reserved_peak), ("reserve", 0, 144))
        self.assertEqual(p.choose_at(ready, live[1:], .01), 0)

    def test_return_from_native_overcommit_only_after_sufficient_drain(self):
        policy = Adaptive(148, 16, True, 4)
        ready = [request(str(i), i) for i in range(3)]
        active = []
        while ready:
            active.append(ready.pop(policy.choose_at(ready, active, 0)))
        self.assertEqual(policy.route, "unique")
        self.assertGreater(policy.native_peak, 148)
        late = request("late", 4)
        self.assertIsNone(policy.choose_at([late], active, .2))
        self.assertEqual((policy.route, policy.last["reserved"]), ("reserve", 216))
        self.assertIsNone(policy.choose_at([late], active[1:], .4))
        self.assertEqual(policy.choose_at([late], active[2:], .6), 0)
        self.assertEqual(policy.reserved_peak, 144)
        self.assertEqual(policy.admitted, 4)

    def test_static_reference_is_stable_and_does_not_change_prompts(self):
        policy = Adaptive(148, 16, True, 8, "static")
        ready = [request(str(i), i % 2, group=g) for i,g in enumerate("baba")]
        original = [s.prompt.copy() for s in ready]
        self.assertEqual(policy.choose_at(ready, [], 0), 1)
        self.assertEqual([s.prompt for s in ready], original)

    def test_short_lane_fills_slack_after_critical_jobs(self):
        pattern = [192, 64, 192, 64, 128, 256, 64, 64]
        def issue(mode):
            p = Adaptive(148, 16, True, 8, mode)
            ready = [request(str(i), i, 272, cap) for i,cap in enumerate(pattern)]
            live = []
            while ready:
                i = p.choose_at(ready, live, 0)
                if i is None:
                    break
                live.append(ready.pop(i))
            self.assertLessEqual(full_cost(live, 16, True), 148)
            self.assertCountEqual([s.trajectory.budgets[0] for s in live+ready], pattern)
            return [s.trajectory.budgets[0] for s in live]
        self.assertEqual(issue("gate"), [256, 192, 192, 128, 64])
        self.assertEqual(issue("fair"), [256, 192, 192, 64, 64])
        self.assertEqual(issue("adaptive"), issue("fair"))

    def test_invalid_policy_or_request_does_not_issue(self):
        for limit, mode in [(0, "adaptive"), (2, "unknown")]:
            with self.assertRaises(ValueError):
                Adaptive(148, 16, True, limit, mode)
        p = Adaptive(148, 16, True, 8)
        self.assertIsNone(p.choose_at([], [], 0))
        with self.assertRaises(ValueError):
            p.choose_at([request("long", n=4096)], [], 0)
        self.assertEqual(p.admitted, 0)

    def test_random_pending_and_active_sets_cannot_overcommit_strict_routes(self):
        rng = random.Random(20261226)
        for mode in ("gate", "fair", "adaptive", "static"):
            for apc in (False, True):
                for _ in range(16):
                    ready = [request(str(i), rng.randrange(4), rng.choice([48, 64, 96]),
                                     (16, 32, 64, 128)[i % 4]) for i in range(24)]
                    policy = Adaptive(25, 16, apc, 8, mode)
                    active, issued, tick = [], [], 0
                    while ready:
                        if len(active) == 8:
                            active.pop(rng.randrange(len(active)))
                        pick = policy.choose_at(ready, active, tick * .12)
                        if pick is None:
                            self.assertTrue(active)
                            active.pop(rng.randrange(len(active)))
                        else:
                            item = ready.pop(pick)
                            active.append(item)
                            issued.append(item.trajectory.id)
                            required = full_cost(active, 16, apc)
                            self.assertEqual(required, policy.last["reserved"]+policy.last["cost"])
                            self.assertLessEqual(required, 25)
                        tick += 1
                    self.assertCountEqual(issued, map(str, range(24)))


class ArrivalTests(unittest.TestCase):
    def test_no_peeking_beyond_current_visible_queue(self):
        # Both runs are identical until the short stream stops emitting.
        for mode in ("gate", "adaptive"):
            short = simulate(arrivals(16), mode)
            long = simulate(arrivals(64), mode)
            cutoff = (17-2)*16
            self.assertEqual([row for row in short["log"] if row[0] < cutoff],
                             [row for row in long["log"] if row[0] < cutoff])

    def test_late_work_does_not_starve_the_unrelated_prompt_in_fixture(self):
        for length in (64, 128):
            limits = []
            for n in (16, 32, 64):
                gate = simulate(arrivals(n, length), "gate")
                protected = simulate(arrivals(n, length), "adaptive")
                self.assertEqual(protected["requests"], n+1)
                self.assertEqual(gate["work"], n*128+length)
                self.assertEqual(protected["work"], gate["work"])
                self.assertLess(protected["cold_wait"], gate["cold_wait"])
                self.assertLessEqual(protected["cold_passed"], 8)
                self.assertIn("drain", {r[2] for r in protected["log"]})
                self.assertLessEqual(protected["peak"], 148)
                limits.append(protected["cold_wait"])
            self.assertEqual(len(set(limits)), 1)

    def test_clock_protection_triggers_even_before_skip_limit(self):
        s = simulate(arrivals(32), "adaptive", tick_ms=50)
        self.assertLess(s["cold_passed"], 8)
        self.assertIn("age", {reason for _, _, reason in s["log"]})

    def test_now_and_future_feedback_content_cannot_change_first_selection(self):
        def decide(secret):
            policy = Adaptive(148, 16, True, 8)
            items = [request(str(i), i % 2, n=512, budget=32, later=secret) for i in range(8)]
            for s in items:
                s.observations = [[secret]*3]
            return policy.choose_at(items, [], 0), policy.last
        self.assertEqual(decide(1), decide(4096))


class HistoryTests(unittest.TestCase):
    def test_overlap_only_after_last_sleeping_history_has_returned(self):
        live = [request(str(i), n=544, budget=32, later=64) for i in range(4)]
        for s in live:
            s.turn = 2
        incoming = request("fresh", token=3, n=512, budget=32, later=64)
        # A resumed history is already counted in the live tree. Once all
        # sleepers return, a new job fits without exceeding actual reservations.
        for overlap, sleepers, expected in ((False, 0, None), (True, 1, None), (True, 0, 0)):
            p = Adaptive(148, 16, True, 8, overlap=overlap)
            self.assertEqual(p.choose_at([incoming], live, 0, sleepers), expected)
            self.assertEqual(p.last["reserved"], full_cost(live, 16, True))
            if expected is None:
                self.assertEqual(p.last["reason"], "history")
            else:
                self.assertEqual(p.reserved_peak, full_cost(live+[incoming], 16, True))
        too_big = request("oversize", token=3, n=1760, budget=32, later=64)
        p = Adaptive(148, 16, True, 8)
        self.assertIsNone(p.choose_at([too_big], live, 0, 0))
        self.assertEqual(p.last["reason"], "full")

    def test_sleepers_count_for_history_but_never_as_live_or_ready(self):
        for mode, expected in [("fair", 0), ("adaptive", None)]:
            policy = Adaptive(148, 16, True, 8, mode)
            job = request("new", n=512, budget=32, later=64)
            self.assertEqual(policy.choose_at([job], [], 0, sleepers=4), expected)
            self.assertEqual(policy.last["reserved"], 0)
            self.assertEqual(policy.last["live_cost"], 34)
            back = request("back", n=546, budget=32, later=64)
            back.turn = 2
            self.assertEqual(policy.choose_at([back, job], [], .25, sleepers=3), 0)
            self.assertEqual(policy.last["reason"], "resume")

    def test_real_dispatch_wakes_when_only_sleeping_histories_remain(self):
        class Echo:
            def complete(self, prompt, budget, seed, salt, fixed):
                return Completion([3]*budget, .01, .01, 0, "length")

        spec = Scenario("wait", 2, 1, 2, 64, (16, 16), turns=2, tool_wait_ms=4)
        states = [request(str(i), i+1, 64, 16, later=16) for i in range(2)]
        policy = Adaptive(7, 16, True, 2)
        trace = {}
        rows, outputs, _ = dispatch(spec, Echo(), states, "isolated", True, policy,
                                    trace=trace, chat_observations=True)
        self.assertEqual(len(rows), 4)
        self.assertEqual(sum(len(r["output_ids"]) for r in outputs), 64)
        self.assertEqual({(r["trajectory"],r["turn"]) for r in rows},
                         {("0",1),("0",2),("1",1),("1",2)})
        self.assertEqual([r["input_tokens"] for r in rows if r["turn"] == 2], [82, 82])
        self.assertEqual(policy.admitted, 4)
        self.assertEqual(policy.stats()["reasons"]["resume"], 2)
        self.assertTrue(all(s.prompt == s.trajectory.prompt_ids+[3]*16+[19,20] for s in states))
        self.assertTrue(all(d["detail"]["reserved"] <= 7 for d in trace["decisions"]))
