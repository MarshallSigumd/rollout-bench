"""In-process step observation for vLLM 0.12.0 V1 synchronous text serving.

The engine is the only writer. Keep the step file on Linux temporary storage,
buffer writes and flush at each release, so a drained window is readable before
the corresponding response reaches the client. Keep the old release log intact.
"""

import json
import os
from importlib.metadata import version
from time import perf_counter_ns

from .round3_stats import BlockTrace, Positions
from .scheduler import MeasuredScheduler


class StepScheduler(MeasuredScheduler):
    def __init__(self, *args, **kwargs):
        if version("vllm") != "0.12.0":
            raise ValueError("StepScheduler requires vLLM 0.12.0")
        super().__init__(*args, **kwargs)
        if len(self.kv_cache_config.kv_cache_groups) != 1 or self.block_size != 16:
            raise ValueError("StepScheduler requires one full-attention group of 16-token blocks")
        self._steps = open(os.environ["ROLLOUT_STEP_LOG"], "a", encoding="utf-8")
        self._iteration = 0
        self._positions = {}
        self._preempted = []
        self._block_trace = BlockTrace(self._pool)

    def _emit(self, event, **fields):
        row = dict(event=event, ns=perf_counter_ns(), step=self._iteration, **fields)
        self._steps.write(json.dumps(row, separators=(",", ":")) + "\n")
        if event != "step":
            self._steps.flush()

    def add_request(self, request):
        self._block_trace.observe_salt(request.cache_salt, bool(self._positions))
        self._positions[request.request_id] = Positions(request.sampling_params.seed,
                                                        request.num_prompt_tokens)
        return super().add_request(request)

    def _preempt_request(self, request, timestamp):
        before = self._pool.get_num_free_blocks()
        computed = request.num_computed_tokens
        counters = self._positions[request.request_id]
        counters.preempt(computed)
        result = super()._preempt_request(request, timestamp)
        released = self._pool.get_num_free_blocks() - before
        self._preempted.append((counters.seed, computed, released))
        return result

    def _update_after_schedule(self, scheduler_output):
        # A final empty iteration can clear finished IDs after a window drains.
        # Do not put empty housekeeping steps in either measurement window.
        if scheduler_output.num_scheduled_tokens or self._preempted:
            self._iteration += 1
            prefill = replay = replay_prefill = 0
            tasks = []
            for key, count in scheduler_output.num_scheduled_tokens.items():
                start = self.requests[key].num_computed_tokens
                counters = self._positions[key]
                p, r, rp = counters.schedule(start, count)
                tasks.append((counters.seed, start, count))
                prefill += p
                replay += r
                replay_prefill += rp
            free = self._pool.get_num_free_blocks()
            running, waiting = self.get_request_counts()
            scheduled = scheduler_output.total_num_scheduled_tokens
            self._emit("step", active=self._blocks - 1 - free, free=free,
                       usable=self._blocks - 1, running=running, waiting=waiting,
                       scheduled=scheduled, prefill=prefill, decode=scheduled - prefill,
                       replay=replay, replay_prefill=replay_prefill, tasks=tasks,
                       preemptions=len(self._preempted), preempted=self._preempted,
                       **self._block_trace.take())
            self._preempted.clear()
        return super()._update_after_schedule(scheduler_output)

    def _free_request(self, request):
        counters = self._positions.pop(request.request_id)
        before = self._pool.get_num_free_blocks()
        result = super()._free_request(request)
        self._emit("done", id=request.request_id, status=request.status.name,
                   seed=counters.seed, prompt=counters.prompt, budget=request.max_tokens,
                   output=request.num_output_tokens, cached=request.num_cached_tokens,
                   resume_cached=counters.resume_cached, resume_gain=counters.resume_gain,
                   prefill=counters.prefill, decode=counters.decode, replay=counters.replay,
                   replay_prefill=counters.replay_prefill, preemptions=request.num_preemptions,
                   released=self._pool.get_num_free_blocks() - before)
        return result

    def reset_prefix_cache(self, reset_running_requests=False):
        result = super().reset_prefix_cache(reset_running_requests=reset_running_requests)
        if result:
            self._block_trace.reset()
        self._emit("reset", success=result)
        return result

    def shutdown(self):
        self._block_trace.detach()
        self._steps.close()
        return super().shutdown()
