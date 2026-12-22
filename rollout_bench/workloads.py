"""Deterministic, token-exact inventory problems for grouped rollout sampling."""

from __future__ import annotations

import json
import random
import re
import string
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from itertools import chain, cycle
from pathlib import Path

Encoder = Callable[[str], list[int]]


@dataclass(frozen=True)
class Scenario:
    name: str
    groups: int
    samples_per_prompt: int
    concurrency: int
    prompt_tokens: int
    output_tokens: tuple[int, ...]
    turns: int = 1
    tool_wait_ms: int = 0
    shared_prefix_tokens: int = 0

    def __post_init__(self):
        if not isinstance(self.name, str) or not re.fullmatch(r"[\w-]+", self.name):
            raise ValueError("场景名只能使用字母、数字、下划线和连字符")
        for key in ("groups", "samples_per_prompt", "concurrency", "prompt_tokens",
                    "turns", "tool_wait_ms", "shared_prefix_tokens"):
            value = getattr(self, key)
            minimum = 0 if key in ("tool_wait_ms", "shared_prefix_tokens") else 1
            if type(value) is not int or value < minimum:
                raise ValueError(f"{self.name} 的 {key} 须为 >= {minimum} 的整数")
        if (not isinstance(self.output_tokens, (list, tuple)) or not self.output_tokens
                or any(type(n) is not int or n <= 0 for n in self.output_tokens)):
            raise ValueError(f"{self.name} 的 output_tokens 须为非空正整数数组")
        object.__setattr__(self, "output_tokens", tuple(self.output_tokens))
        if self.shared_prefix_tokens >= self.prompt_tokens:
            raise ValueError("shared_prefix_tokens 须小于 prompt_tokens，给题目留出空间")
        if self.concurrency > self.groups * self.samples_per_prompt:
            raise ValueError("concurrency 超出轨迹总数")
        if self.turns == 1 and self.tool_wait_ms:
            raise ValueError("单轮负载没有工具等待，tool_wait_ms 应为 0")


@dataclass(frozen=True)
class Trajectory:
    id: str
    group_id: str
    sample_id: int
    prompt_ids: list[int]
    budgets: tuple[int, ...]
    seed: int


def load_scenarios(path: Path) -> list[Scenario]:
    data = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    if not isinstance(data, dict) or set(data) != {"scenarios"}:
        raise ValueError(f"{path} 顶层应只有 scenarios")
    if not isinstance(data["scenarios"], list) or not data["scenarios"]:
        raise ValueError(f"{path} 的 scenarios 须为非空数组")
    scenarios = []
    names = set()
    for i, entry in enumerate(data["scenarios"]):
        try:
            spec = Scenario(**entry)
        except (ValueError, TypeError) as exc:
            raise ValueError(f"{path} 的 scenarios[{i}] 配置错误，{exc}") from exc
        if spec.name in names:
            raise ValueError(f"{path} 场景名重复，{spec.name}")
        names.add(spec.name)
        scenarios.append(spec)
    return scenarios


def _markers(encode: Encoder, seed: int) -> Iterator[list[int]]:
    """Make groups diverge at the first token after the shared prefix."""
    labels = list(string.ascii_letters + string.digits)
    random.Random(seed).shuffle(labels)
    seen = set()
    # Two-letter codes also work for tokenizers that merge Latin letter pairs.
    pairs = (a + b for a in labels for b in labels)
    for label in chain(labels, pairs):
        ids = encode(f"{label}:\n")
        if ids and ids[0] not in seen:
            seen.add(ids[0])
            yield ids
        if label == labels[-1] and len(seen) < 2:
            break
    raise ValueError("分词后无法区分所有组的首 token，请禁用自动 BOS 或减少 groups")


def _examples(size: int, examples: list[list[int]], newline: list[int]) -> list[int]:
    """Fit complete worked examples, then align the boundary with newlines."""
    result = []
    for line in cycle(examples):
        if len(result) + len(line) > size:
            break
        result.extend(line)
    remaining = size - len(result)
    return result + (newline * remaining)[:remaining]


def build_workload(scenario: Scenario, seed: int, encode: Encoder) -> list[Trajectory]:
    """Use an encoder without automatic special tokens. Sample IDs start at 0.

    A length pattern cycles through trajectories. Each subsequent turn shifts
    the pattern by one, so a slow trajectory need not stay slow in every turn.
    """
    rng = random.Random(seed)
    markers = _markers(encode, seed)
    newline = encode("\n")
    examples = []
    for _ in range(8):
        x, y, z = rng.randint(2, 9), rng.randint(2, 9), rng.randint(1, 4)
        examples.append(encode(f"{x}*{y}-{z}={x*y-z}\n"))
    if not newline or not all(examples):
        raise ValueError("分词器未能编码换行或算术示例")
    shared = _examples(scenario.shared_prefix_tokens, examples, newline)
    trajectories = []
    pattern = scenario.output_tokens
    for group in range(scenario.groups):
        group_id = f"g{group:04d}"
        marker = next(markers)
        boxes, items, sold = rng.randint(12, 89), rng.randint(10, 39), rng.randint(1, 99)
        task = encode(f"\n{boxes} boxes of {items} items, {sold} items sold. How many remain?\nAnswer:")
        remaining = scenario.prompt_tokens - len(shared) - len(marker) - len(task)
        if remaining < 0:
            raise ValueError(
                f"{scenario.name} 的 prompt_tokens 至少需 {scenario.prompt_tokens-remaining}，"
                "请增加输入长度或缩短共享前缀"
            )
        prompt = shared + marker + _examples(remaining, examples, newline) + task
        for sample in range(scenario.samples_per_prompt):
            index = len(trajectories)
            budgets = tuple(pattern[(index + t) % len(pattern)] for t in range(scenario.turns))
            trajectories.append(Trajectory(
                id=f"{group_id}-s{sample:03d}", group_id=group_id, sample_id=sample,
                prompt_ids=prompt.copy(), budgets=budgets, seed=(seed + index) % (2**31),
            ))
    return trajectories


def observation_ids(trajectory: Trajectory, turn: int, encode: Encoder) -> list[int]:
    """Append a deterministic inventory event after a 1-based, nonfinal turn."""
    if type(turn) is not int or not 1 <= turn < len(trajectory.budgets):
        raise ValueError("只能在相邻两轮之间插入工具观测，轮次从 1 开始")
    change = random.Random(f"{trajectory.seed}:{turn}").randint(1, 20)
    event = "received" if turn % 2 else "sold"
    return encode(f"\nTool log {turn}: {event} {change} more items. New stock?\nAnswer:")
