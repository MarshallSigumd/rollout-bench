import random
import unittest

from rollout_bench.admission import Admission
from rollout_bench.runner import State
from rollout_bench.workloads import Trajectory


def request(prompt, *budgets, name="test"):
    return State(Trajectory(name, "g", 0, list(prompt), budgets or (1,), 42), [])


class AdmissionTests(unittest.TestCase):
    def test_last_sample_and_block_boundary(self):
        policy = Admission(1, 4, False)
        self.assertEqual(policy.choose([request(range(4), 1)], []), 0)
        self.assertEqual(policy.choose([request([9], 4)], []), 0)
        with self.assertRaisesRegex(ValueError, "turn 1 needs 2 KV blocks"):
            policy.choose([request(range(4), 2)], [])
        self.assertEqual(policy.stats()["admission_reserved_peak"], 1)

    def test_order_first_fit_and_drain(self):
        policy = Admission(4, 4, False)
        active = [request([1], 8)]
        ready = [request([2], 16), request([3], 8), request([4], 4)]
        self.assertEqual(policy.choose(ready, active), 1)
        active.append(ready.pop(1))
        self.assertIsNone(policy.choose(ready, active))
        active.pop(0)
        self.assertEqual(policy.choose(ready, active), 1)
        ready.pop(1)
        self.assertEqual(policy.choose(ready, []), 0)
        self.assertIsNone(policy.choose([], []))
        stats = policy.stats()
        self.assertEqual(stats["admission_admitted"], 3)
        self.assertEqual(stats["admission_deferrals"], 1)
        self.assertEqual(stats["admission_backfills"], 2)
        self.assertEqual(stats["admission_reserved_peak"], 4)

    def test_uses_current_turn_tokens_and_budget(self):
        policy = Admission(3, 4, False)
        agent = request(range(4), 1, 4)
        other = request([7], 4)
        self.assertEqual(policy.choose([agent], [other]), 0)
        # A tool wait releases the slot. On return include output plus observation.
        agent.prompt.extend([90, 91])
        agent.turn = 2
        self.assertIsNone(policy.choose([agent], [other]))
        self.assertEqual(policy.choose([agent], []), 0)
        self.assertEqual(policy.stats()["admission_reserved_peak"], 3)

    def test_prefix_counted_once_and_apc_can_be_disabled(self):
        a, b, c = (request(range(9)) for _ in range(3))
        policy = Admission(5, 4, True)
        self.assertEqual(policy.choose([c], [a, b]), 0)
        self.assertEqual(policy.stats()["admission_reserved_peak"], 5)
        self.assertEqual(policy.stats()["admission_shared_peak"], 4)
        self.assertIsNone(Admission(5, 4, False).choose([b], [a]))
        # For an aligned prompt, the last full block remains private.
        self.assertIsNone(Admission(2, 4, True).choose(
            [request(range(8))], [request(range(8))]))

    def test_matching_middle_block_is_not_a_prefix(self):
        a, b = request(range(13)), request(range(13))
        b.prompt[5] = 99
        self.assertIsNone(Admission(6, 4, True).choose([b], [a]))
        policy = Admission(7, 4, True)
        self.assertEqual(policy.choose([b], [a]), 0)
        self.assertEqual(policy.stats()["admission_shared_peak"], 1)

    def test_queued_and_finished_requests_cannot_own_blocks(self):
        policy = Admission(3, 4, True)
        a, b = request(range(9)), request(range(9))
        self.assertEqual(policy.choose([a], []), 0)
        self.assertIsNone(policy.choose([a, b], [request([0])]))
        self.assertEqual(policy.stats()["admission_shared_peak"], 0)

    def test_reject_invalid_parameters(self):
        for args in ((0, 4, True), (2, -1, False), (True, 4, True), (2, 4, 1)):
            with self.assertRaises(ValueError):
                Admission(*args)

    def test_randomized_first_fit_against_explicit_prefix_sets(self):
        rng = random.Random(981)
        for _ in range(100):
            batch = []
            for i in range(8):
                n = rng.randint(5, 21)
                first = rng.randint(1, 3) * 4
                batch.append(request(([0] * first + [i + 1] * n)[:n], rng.randint(1, 10)))

            def reserve(items):
                prefixes = set()
                private = 0
                for item in items:
                    p = item.prompt
                    full = (len(p) - 1) // 4
                    prefixes.update(tuple(p[:4 * j]) for j in range(1, full + 1))
                    private += (len(p) + item.trajectory.budgets[0] + 2) // 4 - full
                return len(prefixes) + private

            active, ready = batch[:3], batch[3:]
            capacity = max(8, reserve(active) + rng.randrange(6))
            expected = next((i for i, s in enumerate(ready)
                             if reserve(active + [s]) <= capacity), None)
            policy = Admission(capacity, 4, True)
            self.assertEqual(policy.choose(ready, active), expected)
            if expected is not None:
                self.assertEqual(policy.stats()["admission_reserved_peak"],
                                 reserve(active + [ready[expected]]))


if __name__ == "__main__":
    unittest.main()
