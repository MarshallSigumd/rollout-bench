# 读懂抢占重算与 KV 峰值

这里的“请求”指一次模型生成。一次三轮轨迹包含三个请求。每一轮重新发送历史文本产生的 prefill 和同一个请求被抢占后丢失 KV 产生的重算，是两种不同的工作量。调度插件只统计后一种。

## 先看一次恢复

假设某个请求已处理位置 0 到 66，共 67 个 token。vLLM 抢占它时清零计算进度。恢复后，前 64 个位置命中了前缀缓存，调度器分配了从位置 64 开始的 4 个 token。其中 64、65、66 用于重建旧 KV，67 是新进度。对应数据为一次抢占、3 个重调 token。若恢复时 67 个位置全部可直接复用，重调量为 0。

插件在 [vLLM 0.12.0 的调度器](https://github.com/vllm-project/vllm/blob/v0.12.0/vllm/v1/core/sched/scheduler.py#L749-L802) 清零前记录请求历史上已具备 KV 的最长前缀长度 H，在每步更新计算进度前读取本次起点 S 和分配数 N。重调量为 `max(0, min(S + N, H) - S)`，支持分块 prefill 和尚未恢复完成时再次抢占。同一位置若被反复计算，每次都计入。历史上最初通过前缀命中获得、抢占后又需要重建的位置也包含在内。

| 汇总键 | 单位与含义 |
| --- | --- |
| `scheduler_requests` | 当前窗口内释放的请求数 |
| `scheduler_preemptions`、`preempted_requests` | 抢占总次数、发生过抢占的请求数 |
| `rescheduled_tokens`、`rescheduled_requests` | 上述重调位置累计数、重调量大于零的请求数 |
| `scheduled_tokens`、`rescheduled_ratio` | 各步调度的 token 总量，以及重调量占总调度量的比例，取值 0 到 1 |
| `kv_blocks_total`、`kv_blocks_usable` | 块池总块数、可分配块数。vLLM 保留一个空块 |
| `kv_block_bytes`、`kv_pool_mib` | 单块跨层合计字节数、整个 KV 张量池大小（含保留块） |
| `kv_active_blocks_peak`、`kv_active_mib_peak`、`kv_active_ratio_peak` | 活跃物理块峰值、按整块折合的 MiB、活跃块峰值除以可分配块数 |

调度量包含 prefill 与 decode，时间成本随位置和批次变化。重调比例不能直接换算成 GPU 时间占比。活跃块采用 [vLLM 块池的占用口径](https://github.com/vllm-project/vllm/blob/v0.12.0/vllm/v1/core/block_pool.py#L435-L455)，在每步分配结束、抢占释放前记录。共享块只计一次，空闲队列中可被回收的缓存块不计入活跃块。每块大小由 [KV 张量配置](https://github.com/vllm-project/vllm/blob/v0.12.0/vllm/v1/core/kv_cache_utils.py#L1075-L1126) 的总字节数除以总块数得出。整卡显存还包含权重、计算临时区和其他进程。

## 复核原始数据

插件面向 vLLM 0.12.0 V1 的专用单 GPU 文本服务，使用同步调度，关闭推测解码和跨设备 KV 传输。服务端需能导入项目根目录下的 `rollout_bench`。在 [自定义调度类入口](https://github.com/vllm-project/vllm/blob/v0.12.0/vllm/config/scheduler.py#L138-L157) 指定 `--scheduler-cls rollout_bench.scheduler.MeasuredScheduler --no-async-scheduling` 并将 `ROLLOUT_SCHED_LOG` 设为一个可写的绝对路径。避免混入其他请求，等待预热及前一场景结束后记录文件字节偏移，再发起本场景。

每释放一个请求写一行 JSON。行内的 `preemptions` 和 `replayed` 属于该请求。另两个字段跨请求统计，`scheduled_delta` 是自上次写入后的全服务调度量，`active_peak` 是期间的全服务活跃块峰值。多条请求同时完成时，后续行的调度增量可以为零。对完整窗口分别求和、取最大值，才能得到场景值。可用 `rollout_bench.scheduler_stats.read_stats(path, start, expected_requests)` 复核。日志缺失、行数不符、请求中止或池配置改变时，检查 `scheduler_warnings`，其余受影响的统计为空。

比较不同实验时保持插件、日志位置和其他推理选项一致。插件在每步读取几个计数器，并给每个完成请求增加一次日志写入。迁移到其他 vLLM 版本时应先核对私有方法签名和调用时机。
