"""Post-study variant. One limited speculative submission or gated history protection."""

from .adaptive import Adaptive


class Balanced(Adaptive):
    """Keep the original policy frozen. Only two observed failure modes change.

    The clustered route still uses vLLM's hard physical limit, so a speculative
    call may preempt. No future arrivals, actual sequence lengths, model results
    or second-turn budgets are used for a first-turn choice.
    """

    def _start(self, ready, paths, costs):
        route = super()._start(ready, paths, costs)
        self.first_footprint = len(set().union(*paths)) + sum(
            cost-len(path) for path, cost in zip(paths, costs))
        if self.history and len(ready) <= self.limit and self.first_footprint <= self.usable_blocks:
            self.history = False
        return route

    def choose_at(self, ready, active, now, sleepers=0):
        if not ready:
            return None
        # When the native queue has just exceeded projected demand, do not
        # speculate a second time. sync() is idempotent for unchanged inputs.
        self.index.sync(active)
        pause = self.route == "clustered" and self.index.reserved > self.usable_blocks
        if pause:
            self.route = "reserve"
        answer = super().choose_at(ready,active,now,sleepers)
        if pause and not self.stream:
            if answer is not None or self.last["reason"] != "full":
                raise RuntimeError("admitted a second excess call")
            self.route = "clustered"
            self.reasons["full"] -= 1
            if not self.reasons["full"]:
                del self.reasons["full"]
            self.reasons["spill_wait"] += 1
            self.last["reason"] = "spill_wait"
        self.last.update(first_footprint=self.first_footprint, history_enabled=self.history)
        return answer

    def stats(self):
        return dict(super().stats(), first_footprint=self.first_footprint,
                    history_enabled=self.history)
