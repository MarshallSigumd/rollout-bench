"""Deterministic CPU admission stress test. Ticks are not measured GPU time."""
from __future__ import annotations

from collections import Counter, deque
from dataclasses import dataclass

from .adaptive import Adaptive
from .runner import State, percentile
from .workloads import Trajectory

POOL = 148
BLOCK = 16
LIMIT = 8


@dataclass(frozen=True)
class Arrival:
    tick: int
    name: str
    token: int
    length: int
    budget: int

    def state(self):
        return State(Trajectory(self.name, str(self.token), 0,
                                [self.token] * self.length, (self.budget,), 0), [])


def arrivals(hot_count, cold_budget=128):
    """Two siblings and an unrelated prompt arrive first, then a steady stream."""
    if hot_count < 2 or cold_budget not in (64, 128):
        raise ValueError("Need at least two hot requests and a 64/128 token cold budget")
    yield Arrival(0, "h1", 1, 1024, 128)
    yield Arrival(0, "cold", 2, 1184, cold_budget)
    yield Arrival(0, "h2", 1, 1024, 128)
    for n in range(3, hot_count + 1):
        yield Arrival((n-2) * 16, "h"+str(n), 1, 1024, 128)


def simulate(items, mode, tick_ms=10):
    """A virtual engine completes each issued request after its cap.

    Only the event loop sees the next arrival time. The policy is notified when a
    slot opens or a new ready item arrives, never with future prompts or results.
    """
    events = deque(items)
    if not events or tick_ms <= 0:
        raise ValueError("Missing stream or invalid clock")
    policy = Adaptive(POOL, BLOCK, True, LIMIT, mode)
    ready, live, arrival, issued = [], {}, {}, {}
    completed, passed, log = set(), Counter(), []
    now = events[0].tick
    work = peak = 0
    while events or ready or live:
        for name, (_, finish) in list(live.items()):
            if finish == now:
                completed.add(name)
                del live[name]
        while events and events[0].tick == now:
            job = events.popleft()
            if job.name in arrival:
                raise ValueError("Repeated trajectory")
            arrival[job.name] = now
            ready.append(job.state())
        while ready and len(live) < LIMIT:
            active = [s for s, _ in live.values()]
            choice = policy.choose_at(ready, active, now*tick_ms/1000)
            name = ready[choice].trajectory.id if choice is not None else None
            log.append((now, name, policy.last["reason"]))
            if choice is None:
                if not live:
                    raise RuntimeError("No possible drain")
                break
            passed.update(s.trajectory.id for s in ready[:choice])
            selected = ready.pop(choice)
            budget = selected.trajectory.budgets[0]
            work += budget
            issued[name] = now
            live[name] = (selected, now+budget)
            # Recompute the budget from the homogeneous-token fixture, without
            # consulting the policy's intern table, hit counter or fit estimate.
            shared, private = {}, 0
            for s, _ in live.values():
                group, length = s.prompt[0], len(s.prompt)
                prefix = (length-1)//BLOCK
                shared[group] = max(shared.get(group, 0), prefix)
                private += (length+s.trajectory.budgets[0]+BLOCK-2)//BLOCK-prefix
            reserved = private + sum(shared.values())
            if reserved > POOL or policy.last["reserved"] + policy.last["cost"] != reserved:
                raise ValueError("Simulation requires strict admission")
            peak = max(peak, reserved)
        clocks = [finish for _, finish in live.values()]
        if events:
            clocks.append(events[0].tick)
        if clocks:
            if min(clocks) <= now:
                raise ValueError("Non-monotone arrival stream")
            now = min(clocks)
    if completed != arrival.keys() or completed != issued.keys():
        raise ValueError("Lost work")
    waits = {name: tick-arrival[name] for name, tick in issued.items()}
    hot = [wait for name, wait in waits.items() if name != "cold"]
    return dict(mode=mode, requests=len(issued), work=work, peak=peak,
                cold_wait=waits["cold"], cold_passed=passed["cold"],
                hot_p95=percentile(hot, .95), maximum=max(waits.values()),
                makespan=now, log=log, waits=waits)


def main():
    fields = ("mode", "requests", "work", "peak", "cold_wait", "cold_passed",
              "hot_p95", "maximum", "makespan")
    print("cold_budget", *fields, sep="\t")
    for budget in (128, 64):
        for n in (16, 32, 64):
            for mode in ("gate", "adaptive"):
                r = simulate(arrivals(n, budget), mode)
                print(budget, *(r[k] for k in fields), sep="\t")


if __name__ == "__main__":
    main()
