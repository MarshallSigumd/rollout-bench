"""Offline cross-checks for the archived Qwen four-arm experiment."""

import gzip
import json
import unittest
from collections import Counter, defaultdict
from copy import deepcopy
from pathlib import Path
from statistics import median

from rollout_bench.round3_audit import analyze, prefix_costs, quality, rebuild
from rollout_bench.study3 import digest


CORE = Path(__file__).resolve().parents[1] / "experiments" / "round3" / "qwen-core"
ARMS = ("baseline", "kv", "span", "affinity")


def archive_json(name):
    data = (CORE / name).read_bytes()
    return json.loads(gzip.decompress(data) if name.endswith(".gz") else data)


class CoreAuditTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.meta = archive_json("manifest.json")
        cls.rows = archive_json("summary.json")
        cls.plans = archive_json("plans.json.gz")

    def test_frozen_work_and_matched_order(self):
        self.assertEqual(rebuild(CORE), (64, 1024, 131072))
        self.assertEqual(len({r["cache_salt"] for r in self.rows}), 64)
        # The arrival-order controls must contain exactly the same tasks,
        # including the same prompt token IDs, references, budgets and seeds.
        def by_id(name):
            return {p["id"]: p for p in self.plans[name]}

        for name in ("grouped", "random"):
            self.assertEqual(by_id(name), by_id("four"))
            self.assertNotEqual(self.plans[name], self.plans["four"])
        groups = defaultdict(list)
        for r in self.rows:
            groups[r["scenario"], r["repeat"]].append(r)
            self.assertEqual((r["requests"], r["successful_requests"], r["input_tokens"],
                              r["budget_tokens"], r["output_tokens"], r["capped"]),
                             (16, 16, 16384, 2048, 2048, 16))
            self.assertEqual(r["preemptions"], r["scheduler_preemptions"])
            self.assertTrue(r["audit_pass"])
        self.assertEqual(len(groups), 16)
        for name in self.plans:
            trials = [groups[name, i] for i in range(1, 5)]
            for trial in trials:
                self.assertCountEqual([r["strategy"] for r in trial], ARMS)
                self.assertEqual(len({r["plan_hash"] for r in trial}), 1)
            for position in zip(*trials):
                self.assertCountEqual([r["strategy"] for r in position], ARMS)
            edges = [(a["strategy"], b["strategy"]) for trial in trials
                     for a, b in zip(trial, trial[1:])]
            self.assertCountEqual(edges, [(a, b) for a in ARMS for b in ARMS if a != b])

    def test_position_accounting_and_paired_makespans(self):
        # Work directly with request intervals, independent of the observer's
        # aggregate counters. A resumed interval may overlap earlier work.
        times = defaultdict(dict)
        prior_step = self.meta["warmups"] * 24
        steps = 0
        for r in self.rows:
            raw = archive_json("raw/" + r["window"] + ".json.gz")
            stop = max(c["end_s"] for c in raw["requests"])
            times[r["scenario"], r["repeat"]][r["strategy"]] = stop
            self.assertAlmostEqual(r["output_tokens_s"], 2048 / stop)
            frontier, replay, scheduled, prompt = Counter(), 0, 0, 0
            for line in raw["steps"].splitlines():
                event = json.loads(line)
                if event["event"] != "step":
                    continue
                self.assertEqual(event["step"], prior_step + 1)
                prior_step, steps = event["step"], steps + 1
                for seed, start, count in event["tasks"]:
                    end = start + count
                    replay += max(0, min(end, frontier[seed]) - start)
                    frontier[seed] = max(frontier[seed], end)
                    prompt += max(0, min(end, 1024) - start)
                    scheduled += count
            self.assertCountEqual(frontier.keys(), [c["seed"] for c in raw["requests"]])
            self.assertEqual(set(frontier.values()), {1024 + 128 - 1})
            self.assertEqual((scheduled, prompt, replay),
                             (r["scheduled_tokens"], r["prefill_tokens"], r["rescheduled_tokens"]))
        self.assertEqual(steps, 43142)
        # These are checksums for this specific archive, including its
        # regression on ordered samples. They are not targets for future runs.
        for name, expected in (("fanout", 75.05), ("four", 105.04),
                               ("grouped", -14.38), ("random", 31.85)):
            changes = [100 * (t["baseline"] / t["affinity"] - 1)
                       for (case, _), t in times.items() if case == name]
            self.assertEqual(round(median(changes), 2), expected)

    def test_reject_changed_observations_before_reporting(self):
        name = "01-fanout-baseline"
        case = next(c for c in self.meta["cases"] if c["name"] == "fanout")
        raw = archive_json("raw/" + name + ".json.gz")
        answers = archive_json("answers.json.gz")[name]
        for change in ("budget", "missing", "shorter", "different_ids", "reason", "cache",
                       "clock", "busy", "service", "wrong_pool", "step", "release"):
            damaged = deepcopy(raw)
            call, ids = damaged["requests"][0], damaged["tokens"][0]["output_ids"]
            if change == "budget":
                call["budget"] -= 1
            elif change == "missing":
                damaged["requests"].pop()
            elif change == "shorter":
                ids.pop()
            elif change == "different_ids":
                ids[0] += 1
            elif change == "reason":
                call["finish_reason"] = "stop"
            elif change == "cache":
                call["cached_tokens"] += 16
            elif change == "clock":
                damaged["duration"] += 1
            elif change == "busy":
                damaged["samples"][-1]["running"] = 1
            elif change == "service":
                damaged["samples"][-1]["generation_tokens_total"] += 1
            elif change == "wrong_pool":
                damaged["server"]["kv_blocks_per_engine"] += 1
            elif change == "step":
                lines = damaged["steps"].splitlines()
                damaged["steps"] = "\n".join(lines[:1] + lines[2:])
            elif change == "release":
                damaged["scheduler"] = "\n".join(damaged["scheduler"].splitlines()[1:])
            with self.subTest(change=change), self.assertRaises(ValueError):
                analyze(self.meta, case, self.plans["fanout"], damaged, answers)


class PrefixAndRewardTests(unittest.TestCase):
    def test_exact_prefix_and_sibling_accounting(self):
        # 48 tokens leave 32 eligible positions per prompt, of which 16
        # are a common system block. A first-turn miss need not be a replay.
        prompts = {i: [1]*16 + [2 if i < 3 else 3]*32 for i in (1, 2, 3, 4)}
        rows = [dict(seed=i, group="a" if i < 3 else "b", turn=1, cached_tokens=hits,
                     history_tokens=0, history_refill_tokens=0, input_tokens=48)
                for i, hits in enumerate((0, 32, 16, 16), start=1)]
        rows.append(dict(seed=5, group="a", turn=2, history_tokens=64, history_refill_tokens=16))
        result = prefix_costs(rows, prompts)
        self.assertEqual(result["first_shareable_tokens"], 80)
        self.assertEqual(result["duplicate_prefill_tokens"], 16)
        self.assertEqual((result["sibling_hit_tokens"], result["sibling_possible_tokens"]),
                         (16, 32))
        self.assertEqual(result["sibling_yield"], .5)
        self.assertEqual(result["history_reuse_rate"], .75)
        rows[0]["cached_tokens"] = 32
        with self.assertRaises(ValueError):
            prefix_costs(rows, prompts)

    def test_relative_rewards_use_the_final_turn_within_each_group(self):
        plan = [dict(id=i, group_id=i//2, budgets=[2, 3], reference="9") for i in range(4)]
        outputs = {(i, 2): [min(i, 2)] for i in range(4)}
        answers = {i: dict(hash=digest(outputs[i, 2]), text="#### 9" if i == 0 else "#### 8")
                   for i in range(4)}
        scores, stats = quality(plan, outputs, answers)
        self.assertEqual(scores, {0: (1, 1.), 1: (0, -1.), 2: (0, 0.), 3: (0, 0.)})
        self.assertEqual(stats["distinct_rate"], .75)
        self.assertEqual(stats["reward_mean"], .25)
        self.assertEqual(stats["informative_groups"], 1)
