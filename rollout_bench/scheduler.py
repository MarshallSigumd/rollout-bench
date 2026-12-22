"""Optional observation hooks for vLLM 0.12.0 V1, synchronous single GPU."""

import json
import os

from vllm.v1.core.sched.scheduler import Scheduler

from .scheduler_stats import ReplayCounter


class MeasuredScheduler(Scheduler):
    """Leave scheduling decisions to vLLM and emit one JSON line per release."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        if (
            self.scheduler_config.async_scheduling
            or self.vllm_config.speculative_config is not None
            or self.connector is not None
            or self.parallel_config.world_size != 1
            or self.parallel_config.data_parallel_size != 1
        ):
            raise ValueError("MeasuredScheduler requires synchronous, local single-GPU inference")
        self._pool = self.kv_cache_manager.block_pool
        self._blocks = self._pool.num_gpu_blocks
        pool_bytes = sum(t.size for t in self.kv_cache_config.kv_cache_tensors)
        if self._blocks < 2 or not pool_bytes or pool_bytes % self._blocks:
            raise ValueError("Expected a nonempty KV pool of equal-sized blocks")
        self._block_bytes = pool_bytes // self._blocks
        self._peak = 0
        self._scheduled = 0
        self._replay = ReplayCounter()
        self._log = open(os.environ["ROLLOUT_SCHED_LOG"], "a", encoding="utf-8", buffering=1)

    def _sample_blocks(self):
        active = self._blocks - 1 - self._pool.get_num_free_blocks()
        self._peak = max(self._peak, active)

    def _preempt_request(self, request, timestamp):
        self._sample_blocks()
        self._replay.preempt(request.request_id, request.num_computed_tokens)
        return super()._preempt_request(request, timestamp)

    def _update_after_schedule(self, scheduler_output):
        self._sample_blocks()
        self._scheduled += scheduler_output.total_num_scheduled_tokens
        # The parent method advances num_computed_tokens. Read it before that.
        if self._replay.pending:
            for key, count in scheduler_output.num_scheduled_tokens.items():
                if key in self._replay.pending:
                    self._replay.schedule(key, self.requests[key].num_computed_tokens, count)
        return super()._update_after_schedule(scheduler_output)

    def _free_request(self, request):
        row = {
            "id": request.request_id,
            "status": request.status.name,
            "preemptions": request.num_preemptions,
            "replayed": self._replay.finish(request.request_id),
            "blocks_total": self._blocks,
            "block_bytes": self._block_bytes,
            "active_peak": self._peak,
            "scheduled_delta": self._scheduled,
        }
        result = super()._free_request(request)
        self._log.write(json.dumps(row) + "\n")
        # More than one request can finish in the same iteration.
        self._scheduled = 0
        self._peak = 0
        self._sample_blocks()
        return result

    def shutdown(self):
        self._log.close()
        return super().shutdown()
