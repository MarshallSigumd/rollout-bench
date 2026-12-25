"""A fourth, client-only policy for finite synchronous Rollout batches."""

from __future__ import annotations

from .admission import SpanAdmission


class AffinityAdmission(SpanAdmission):
    """Reserve the full declared generation. Rank by reusable live KV blocks.

    Length-first ordering still breaks ties, as in Span. A ready continuation
    takes precedence over new work. Only token paths, not labels, can match.
    This is a bounded burst, not an unbounded online queue.
    """

    def __init__(self, usable_blocks, block_size, share_prefix):
        super().__init__(usable_blocks, block_size, share_prefix)
        self.affinity_moves = self.gained_blocks = 0

    def choose(self, ready, active):
        if not self.share_prefix or not active or len(ready) <= 1:
            return super().choose(ready, active)
        root = {}
        reserved = shared = 0
        for state in active:
            hits = self._shared(root, state.prompt, insert=True)
            shared += hits
            reserved += self._blocks(state) - hits

        best = span = None
        ranks = []
        for i, state in enumerate(ready):
            hits = self._shared(root, state.prompt, insert=False)
            total = reserved + self._blocks(state) - hits
            # Retain stable tool order. Do not assume that recently released
            # KV or another prompt in a semantic group is still available.
            resumed = state.turn > 1
            length = 0 if resumed else state.trajectory.budgets[0]
            common = 0 if resumed else hits
            by_span = (not resumed, -length, i)
            by_live = (not resumed, -common, -length, i)
            ranks.append(by_live)
            if total > self.usable_blocks:
                continue
            if span is None or by_span < span[0]:
                span = (by_span, i, hits)
            if best is None or by_live < best[0]:
                best = (by_live, i, hits, total)
        if best is None:
            self.deferrals += 1
            return None
        _, i, hits, total = best
        self.admitted += 1
        self.reserved_peak = max(self.reserved_peak, total)
        self.shared_peak = max(self.shared_peak, shared + hits)
        rank = sum(key < best[0] for key in ranks)
        self.backfills += int(rank > 0)
        self.priority_moves += int(i != rank)
        self.affinity_moves += int(span[1] != i)
        self.gained_blocks += hits - span[2]
        return i

    def stats(self):
        return {**super().stats(), "affinity_moves": self.affinity_moves,
                "extra_live_matches": self.gained_blocks}
