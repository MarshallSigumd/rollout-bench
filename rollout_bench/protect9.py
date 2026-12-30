"""R9 switch and free-list treatment for synchronous vLLM 0.12.0.

The client publishes exactly one versioned configuration per drained salt.
All modes use the same pending-history test. Only zero-reference list moves
depend on the mode. Nothing in the version or waiter diagnostics ranks slots.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

from .probe5 import LiveReader
from .protect6 import Pending as Pending6


ARMS = {"A0": ("A", "off"), "A1": ("A", "original"),
        "H0": ("H", "off"), "H1": ("H", "original"),
        "AS": ("A", "stable"), "AD": ("A", "depth")}
MEASUREMENT = "probe9-v1"


def check(ok, reason):
    if not ok:
        raise ValueError("R9 cache observer: " + reason)


def config9(salt, arm):
    check(isinstance(salt, str) and salt and isinstance(arm, str) and arm in ARMS,
          "missing salt or unknown arm")
    client, mode = ARMS[arm]
    return dict(version=1, salt=salt, arm=arm, client=client,
                mode=mode, measurement=MEASUREMENT)


def read_config9(path, salt):
    """The file descriptor and configuration refer to a single publication."""
    with Path(path).open("rb") as stream:
        st = os.fstat(stream.fileno())
        cfg = json.load(stream)
    check(isinstance(cfg, dict) and type(cfg.get("version")) is int and
          cfg == config9(salt, cfg.get("arm")), "inconsistent configuration")
    return cfg, (st.st_dev, st.st_ino, st.st_mtime_ns)


def publish9(probe, salt, arm):
    """Call once before dispatch, including each warm-up and reference."""
    cfg = config9(salt, arm)
    path = Path(probe).with_name("config9.json")
    reader = LiveReader(path.with_name("live.bin"))
    try:
        sample = reader.read_by_seed()
        check(sample and sample["phase"] in ("idle", "released") and
              not sample["used"] and not sample["progress"] and
              not sample["preemptions"], "unavailable or undrained live state")
    finally:
        reader.close()
    if path.exists():
        check(json.loads(path.read_bytes())["salt"] != salt, "same-salt republication")
    with NamedTemporaryFile(dir=path.parent, prefix="config9-", delete=False) as stream:
        tmp = Path(stream.name)
        stream.write(json.dumps(cfg, sort_keys=True, separators=(",", ":")).encode("ascii"))
    try:
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)
    check(read_config9(path, salt)[0] == cfg, "configuration readback")
    return cfg


class Pending(Pending6):
    """Use the original first matching history, including its expiry semantics."""

    def __init__(self):
        super().__init__()
        self._owners = {}

    @property
    def owners(self):
        return [self._owners[id(h)] for h in self.histories]

    def start(self, request):
        previous = self.owners
        super().start(request)
        return next((s for s in previous if s not in self.owners), None)

    def finish(self, request, blocks, step):
        turn = super().finish(request, blocks, step)
        if turn == 1:
            self._owners[id(self.histories[-1])] = request.sampling_params.seed
        return turn

    def reorder(self, queue, step, mode):
        check(mode in ("off", "original", "stable", "depth"), "invalid mode")
        self.histories[:] = [h for h in self.histories if step - h[0] <= 2048]
        priority = {}
        for first, _, versions in self.histories:
            # Exactly the R6 (slot, key) test. A same-slot, same-key rewrite
            # still passes this test, even though it is a new diagnostic version.
            for depth, (slot, key) in enumerate(versions):
                if key is None or self.blocks[slot].block_hash != key:
                    break
                pair = slot, key
                count = priority.get(pair, (0,))[0]
                priority[pair] = count + 1, -depth, -first
        free = queue.get_all_free_blocks()
        old = [b.block_id for b in free]
        check(len(old) == queue.num_free_blocks == len(set(old)) and
              all(b.ref_cnt == 0 and self.blocks[b.block_id] is b for b in free),
              "live, duplicate or foreign free slot")
        candidates = [b for b in free if (b.block_id, b.block_hash) in priority]
        eligible = [b.block_id for b in candidates]
        if mode == "original":
            candidates.sort(key=lambda b: priority[b.block_id, b.block_hash])
        elif mode == "depth":
            candidates.sort(key=lambda b: priority[b.block_id, b.block_hash][1])
        moved = [] if mode == "off" else candidates
        for block in moved:
            queue.remove(block)
            queue.append(block)
        new = [b.block_id for b in queue.get_all_free_blocks()]
        check(queue.num_free_blocks == len(old) and sorted(old) == sorted(new),
              "changed free capacity")
        self.order9 = dict(before=old, queue=new, eligible=eligible,
                           moved=[b.block_id for b in moved], pending=self.owners)
        return dict(mode=mode, enabled=mode != "off", free=len(old),
                    pending=len(self.histories), changed_positions=sum(
                        a != b for a, b in zip(old, new)),
                    head_changed=int(old[:1] != new[:1]),
                    eligible=len(eligible), moved=len(moved))


def assert_config9(raw, arm):
    """Validate the deployed treatment, event order and physical observations."""
    from .probe9 import audit9
    return audit9(raw, config9(raw["cache_salt"], arm))


def __getattr__(name):
    if name != "GuardedScheduler":
        raise AttributeError(name)
    from .probe5 import LiveScheduler
    from .probe9 import Probe9

    class GuardedScheduler(Probe9, LiveScheduler):
        """Single-group, synchronous scheduler with a versioned release switch."""

    GuardedScheduler.__qualname__ = name
    globals()[name] = GuardedScheduler
    return GuardedScheduler
