"""Only local assertions, including the locked progress and aging semantics."""
from collections import Counter
import csv
import json
import unittest
from unittest.mock import patch

from rollout_bench.dispatch5 import advance, decide, seed
from rollout_bench.engine6 import ORIGINAL
from rollout_bench.loads6 import catalog6
from rollout_bench.plans5 import spec5
from rollout_bench.pricecheck6 import PUBLIC, freshness, select, main, partial_roots
from rollout_bench.roots6 import factory
from rollout_bench.study3 import states_for, load


class TestPriceCheck(unittest.TestCase):
    def test_original_supplement_lock_is_unchanged(self):
        from rollout_bench import study6, supplement6
        from rollout_bench.study5 import sha

        path = PUBLIC/"roots-locked.json"
        self.assertEqual(sha(path), "dfb4407cf83a4701a0b391a03310ffd3aecd7954505c5c422072a7cef6332c5e")
        self.assertEqual(json.loads(path.read_bytes()), dict(
            config=sha(supplement6.CONFIG), guard_sources=supplement6.inputs(),
            base_sources=study6.inputs("supplement")))

    def test_covered_by_first_turn_still_leaves_one_input_block(self):
        ids = {(f"{k}{j}", t): {"group": k}
               for k in "abcd" for j in (0, 1) for t in (1, 2)}
        pending = [(k+"1", 2) for k in "abc"]
        live = [(k+"0", 1) for k in "abcd"]
        self.assertEqual(partial_roots(pending, live+[("d1", 1)], ids), list("abc"))
        self.assertEqual(partial_roots(pending, live+[("a1", 2)], ids), list("bc"))
        self.assertEqual(partial_roots(pending, [("a0", 2)], ids), [])

    def setUp(self):
        case = "multi_eos"
        self.p = factory("root6", 148, "on", spec5(catalog6()[case]))
        self.p.route = "return"
        states = states_for(load(ORIGINAL/"qwen.json.gz")[case], 131)
        for j,s in enumerate(states):
            if s.trajectory.group_id != "g0003":
                advance(s, [11+j]*64, s.observations[0], True)
                self.p.completed.add(s.trajectory.id)
        a,b,c,d = [[s for s in states if s.trajectory.group_id==f"g000{i}"] for i in range(4)]
        self.live, self.ready, self.asleep = a, [b[0],*d], [*c,b[1]]
        self.keys = [(s.trajectory.id, 2) for s in a]
        self.calls = {t:dict(seed=seed(s),budget=192) for t,s in zip(self.keys,a)}
        self.sample = dict(preemptions=0, age_ms=150, used=39,
                           progress={str(seed(a[0])):0})

    def verify(self, sample, allowed, latched=False):
        valid, _, _ = freshness(sample, self.keys, self.calls, latched)
        self.assertEqual(valid, allowed)
        chosen = decide(self.p, self.ready, self.live, 1., self.asleep, sample)
        self.assertEqual(self.p.last["fresh"], allowed)
        self.assertEqual([p[1] for p in self.p.last["candidates"]],
                         [133 if allowed else 149, 165, 165])
        self.assertEqual(chosen, 0 if allowed else None)

    def test_missing_entry_is_distinct_from_a_missing_snapshot(self):
        self.verify(None, False)
        self.verify(self.sample, True)
        other = str(seed(self.live[1]))
        for n in (193, -1, False, None):
            self.verify(dict(self.sample, progress={other:n}), False)
        self.verify(dict(self.sample, progress={other:192}), True)

    def test_stale_out_of_bounds_and_sticky_preemption(self):
        for change in (dict(used=-1), dict(used=149), dict(age_ms=150.001), dict(age_ms=-1)):
            self.verify(dict(self.sample, **change), False)
        self.verify(dict(self.sample, preemptions=1), False)
        self.verify(self.sample, False, latched=True)

    def test_idle_age_and_aging_drain(self):
        idle = dict(self.sample, used=0, age_ms=1000, progress={})
        self.assertTrue(freshness(idle, [], {}, False)[0])
        decide(self.p, self.ready, [], 1., self.asleep+self.live, idle)
        self.assertTrue(self.p.last["fresh"])
        tags = [("a",2), ("b",1)]
        since, skips = {tags[0]:0., tags[1]:1.}, Counter({tags[0]:1})
        args = (tags, [("",2)], since, skips, 1.8, [120,100], [0,0], [149,100])
        self.assertEqual(select(*args), ([1],None,0))
        self.assertEqual(select(tags, [], *args[2:]), ([1],0,1))

    def test_two_archived_examples(self):
        with (PUBLIC/"precheck/examples.csv").open(encoding="utf-8-sig", newline="") as f:
            pairs = {(int(r["repeat"]),int(r["decision"])):r for r in csv.DictReader(f)}
        a,b = pairs[131,13], pairs[100,15]
        self.assertEqual((a["exact_choice"],a["strict_choice"]), ("g0001-s000:2","wait"))
        self.assertEqual((json.loads(a["exact_prices"])[0],json.loads(a["strict_prices"])[0]),
                         (133,149))
        self.assertEqual(json.loads(b["exact_fit"]), [0,1,2,3])
        self.assertEqual(json.loads(b["strict_fit"]), [2,3])
        self.assertEqual((b["strict_choice"],b["strict_wait_diff"]), ("g0002-s001:2","0"))

    def test_fresh_captures_skip_historical_examples(self):
        argv=["pricecheck6","--observed-only","--supplement","new","--out","derived","--check"]
        with patch("sys.argv", argv), patch("rollout_bench.pricecheck6.verify") as fn:
            main()
        fn.assert_called_once()
        args, kwargs = fn.call_args
        self.assertEqual(args[0].as_posix(),"new")
        self.assertEqual(args[1].as_posix(),"derived/observed")
        self.assertEqual(kwargs, dict(observed=True,check=True))

    def test_last_pair_in_early_ablation(self):
        with (PUBLIC/"early/issues.csv").open(encoding="utf-8-sig", newline="") as f:
            rows=list(csv.DictReader(f))
        self.assertEqual(len(rows),12)
        self.assertEqual(len({r["sha256"] for r in rows}),6)
        self.assertTrue(all(int(r["with_growth_only"]) <= 148 < int(r["with_history_only"])
                            for r in rows))
        self.assertEqual(Counter((r["issue_number"],int(r["with_inputs_only"])<=148)
                                 for r in rows),{("7",True):6, ("8",True):2, ("8",False):4})
        self.assertTrue(all((int(r["with_inputs_only"])<=148)==(int(r["with_flat_only"])<=148)
                            for r in rows))
