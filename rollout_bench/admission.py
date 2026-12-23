"""Client-side KV admission for a finite batch sharing one model and cache salt."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .runner import State


class Admission:
    """Reserve through the last forward pass of each in-flight generation.

    With APC enabled, reservations assume eligible full prefix blocks can be
    shared. The scheduler probe independently measures actual allocation.
    """

    def __init__(self, usable_blocks: int, block_size: int, share_prefix: bool):
        if type(usable_blocks) is not int or usable_blocks <= 0:
            raise ValueError("usable_blocks must be a positive integer")
        if type(block_size) is not int or block_size <= 0:
            raise ValueError("block_size must be a positive integer")
        if type(share_prefix) is not bool:
            raise ValueError("share_prefix must be a boolean")
        self.usable_blocks = usable_blocks
        self.block_size = block_size
        self.share_prefix = share_prefix
        self.admitted = self.deferrals = self.backfills = 0
        self.reserved_peak = self.shared_peak = 0

    def _blocks(self, state: State) -> int:
        # The final sampled token is returned without another forward pass.
        budget = state.trajectory.budgets[state.turn - 1]
        positions = len(state.prompt) + budget - 1
        blocks = (positions + self.block_size - 1) // self.block_size
        if blocks > self.usable_blocks:
            raise ValueError(
                f"{state.trajectory.id} turn {state.turn} needs {blocks} KV blocks "
                f"but only {self.usable_blocks} are usable"
            )
        return blocks

    def _shared(self, root: dict, prompt: list[int], insert: bool) -> int:
        if not self.share_prefix:
            return 0
        # Each edge is one full block under its exact preceding token path.
        # Keep the last prompt position private so vLLM can compute its logits.
        node = root
        hits = 0
        for end in range(self.block_size, len(prompt), self.block_size):
            block = tuple(prompt[end - self.block_size:end])
            if block in node:
                hits += 1
            elif insert:
                node[block] = {}
            else:
                break
            node = node[block]
        return hits

    def choose(self, ready: list[State], active: list[State]) -> int | None:
        """Return a ready index to issue immediately, or wait for capacity.

        Leave unselected requests in order. Each bypass consumes a turn of
        the finite batch. When active drains the first valid request always
        fits, so a large request cannot be stranded.
        """
        if not ready:
            return None
        # Rebuild from live states so completion and tool waits release all
        # reservations, including the last reference to a shared prefix.
        root = {}
        reserved = shared = 0
        for state in active:
            hits = self._shared(root, state.prompt, insert=True)
            reserved += self._blocks(state) - hits
            shared += hits

        for index, state in enumerate(ready):
            blocks = self._blocks(state)
            hits = self._shared(root, state.prompt, insert=False)
            total = reserved + blocks - hits
            if total <= self.usable_blocks:
                self.admitted += 1
                self.backfills += int(index > 0)
                self.reserved_peak = max(self.reserved_peak, total)
                self.shared_peak = max(self.shared_peak, shared + hits)
                return index
        self.deferrals += 1
        return None

    def stats(self) -> dict:
        return {
            "admission_usable_blocks": self.usable_blocks,
            "admission_block_size": self.block_size,
            "admission_share_prefix": self.share_prefix,
            "admission_admitted": self.admitted,
            "admission_deferrals": self.deferrals,
            "admission_backfills": self.backfills,
            "admission_reserved_peak": self.reserved_peak,
            "admission_shared_peak": self.shared_peak,
        }


class SpanAdmission(Admission):
    """Run longer budgets early while retaining the existing capacity check."""

    def __init__(self, usable_blocks: int, block_size: int, share_prefix: bool):
        super().__init__(usable_blocks, block_size, share_prefix)
        self.priority_moves = 0

    def choose(self, ready: list[State], active: list[State]) -> int | None:
        # Stable ties keep arrival order. Resume tools in their original order.
        # Only the current request's declared budget is visible to the policy.
        def priority(i):
            state = ready[i]
            return (0, 0) if state.turn > 1 else (1, -state.trajectory.budgets[0])

        order = sorted(range(len(ready)), key=priority)
        chosen = super().choose([ready[i] for i in order], active)
        if chosen is None:
            return None
        self.priority_moves += int(order[chosen] != chosen)
        return order[chosen]

    def stats(self) -> dict:
        return {**super().stats(), "admission_priority_moves": self.priority_moves}
