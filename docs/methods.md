# 怎样读一轮 Rollout 实验

## 先理解一条轨迹

同一道库存题采样 4 次，就有一组 4 条轨迹。每条轨迹的初始输入相同，采样种子不同。每轮向 vLLM 发送一个独立请求。三轮交互会将第 1 轮完整的输入和模型实际生成的 token ID，加上模拟库存工具返回的补货或售出记录，作为第 2 轮的输入，之后继续累积。工具按确定性规则提供观测，没有调用外部服务，也没有判定模型答案的正确性。

`concurrency` 限制同时在途的推理请求数。所有初始轨迹在计时开始时进入就绪队列。模型返回后，等待工具的轨迹释放请求名额，其他轨迹可以开始推理。工具返回后，调度器优先发起已就绪的后续轮次。工作负载因此可以复现短答提前完成、长答拖慢整批、多轮前缀暂时闲置后恢复的现象。

### 自定义一个场景

将下列内容另存为 `configs/mine.json`，然后执行 `Run.cmd --config configs/mine.json --repeat 3`。在 Linux 中换成 `bash scripts/run.sh`。

```json
{
  "scenarios": [
    {
      "name": "paired_tools",
      "groups": 4,
      "samples_per_prompt": 2,
      "concurrency": 4,
      "prompt_tokens": 256,
      "shared_prefix_tokens": 128,
      "output_tokens": [16, 80],
      "turns": 2,
      "tool_wait_ms": 200
    }
  ]
}
```

此配置创建 4 道题，每题 2 条采样轨迹，合计 8 条轨迹和 16 个请求。同一题首轮 256 个 token 完全相同，不同题恰好共享开头 128 个 token。负载通过模型的真实分词器构造算式示例与题干，在共享边界使用不同的首 token 标识组别。长度不足时会在计时前报错。选用 16 的整数倍便于在 16 token 块上观察复用。

轨迹从 0 编号，轮次从 1 编号。第 i 条轨迹第 t 轮的预算是 `output_tokens[(i + t - 1) % len(output_tokens)]`。上述每条轨迹合计生成 96 个 token，整批应生成 768 个。开启 `--allow-eos` 后预算为上限，以实际生成数量为准。

## 实验窗口

1. 确认模型和分词接口可用，默认发出两个预热请求。预热使用独立的前缀缓存命名空间。
2. 每场景先完成分词、构造工具观测、检查最坏情况下的序列长度。固定种子产生相同的输入计划。每个场景和每次重复使用新的 `cache_salt`，同一窗口的全部请求共享它，隔离前一场的前缀命中。该做法不会清空显存或恢复显卡温度。
3. 记录调度日志偏移和 Prometheus 起点，启动采样线程。使用单调高精度时钟记录从整批就绪到最后一个响应结束的时间。包括客户端发起请求、网络和工具等待，排除模型启动、预热、初始分词、首尾监测请求和写盘。
4. 完成后抓取末次样本、读取调度日志窗口、输出逐请求和汇总文件。多个服务端指标都是进程累计量，使用相同标签序列末值减初值，再跨引擎求和。窗口内若出现计数器重置、标签集合变化或缺少端点，受影响的数据为空并给出警告。
5. 输入计划、观测内容和种子可以复现。异步抵达顺序、驱动、GPU 温度、同机负载和浮点计算仍会引入差异。每条轨迹的实际输出 ID 单独保存，适合核实不同运行的上下文差异。

## 指标口径

| 汇总字段 | 含义和单位 |
| --- | --- |
| `makespan_s` | 整批墙钟时间，单位秒。同步训练中要等最后的轨迹结束 |
| `output_tokens_s`、`requests_s`、`trajectories_s` | 成功请求的输出 token 数、成功请求数、完整轨迹数分别除以整批墙钟时间 |
| `ttft_ms_*` | 从开始发送生成请求到收到首个非空 token ID 数据块，包含传输、服务端排队和预填充 |
| `tpot_ms_*` | 每个请求的末个与首个 token 数据块到达时间差除以输出 token 数减一。仅一个 token 时无定义，流式合并会降低时间分辨率 |
| `latency_ms_*` | 单次请求从开始到完整收到响应的毫秒数 |
| `trajectory_ms_*` | 从轨迹首轮发起到末轮结束，包含轮间工具等待和再排队，不含首轮发起前的排队 |
| `client_queue_ms_*` | 每轮请求在客户端就绪后等待发出的时间 |
| `ready_latency_ms_*` | 从就绪到收到完整响应，包含上行准入等待。以每个请求的排队与响应时延相加后再计算 P95 |
| `queue_ms_mean`、`prefill_ms_mean`、`decode_ms_mean` | 服务端排队、首调度至首 token、首 token 至末 token 的均值。期间的抢占也会影响相应区间 |
| `prefix_hits_tokens`、`prefix_queries_tokens`、`prefix_hit_rate` | 服务端查询的命中和查询 token 增量，包括成功分配前的重复查询。无查询时命中率为空 |
| `client_cached_tokens`、`request_reuse_rate` | 逐请求缓存明细之和，以及它除以成功请求输入 token 合计的比例 |
| `extra_lookup_tokens` | 开启 APC 且有明细时，服务端查询 token 数减成功请求的输入 token 数。该差额用于检查重复查询 |
| `kv_usage_peak`、`kv_usage_mean` | 按采样点获得的 KV 使用比例峰值和均值，0 到 1。短请求可能在两次采样间完整结束 |
| `kv_pool_mib`、`kv_active_mib_peak` | 已分配的 KV 张量池与调度期间活跃物理块峰值，MiB。实际分配向下取整到块 |
| `gpu_memory_used_mib_peak`、`gpu_util_pct_mean` | nvidia-smi 抓取的整卡已用显存峰值和利用率均值。其他进程也计入 |
| `preemptions`、`rescheduled_tokens`、`rescheduled_ratio` | 服务端抢占次数、通过探针记录的重复调度 token 数、重复部分占全部调度量的比例 |
| `history_refill_tokens` | 非首轮请求中，上一轮完整历史长度减当前轮实际命中 token 数，取非负后求和。包含块边界和最后 token 的开销，不能全部归因于淘汰 |
| `failed_requests`、`skipped_requests` | 已发出但失败的请求和因前轮失败而没有发出的后续请求。比较性能前先确认两者为 0 |

星号字段按有效样本给出 `mean`、`p50`、`p95`、`p99`。分位点使用排序后索引 `(n-1) × p` 线性插值。小样本的高分位容易被极端值左右，快速自检不适合估计总体尾延迟。JSON 中的 `null`、CSV 中的空白与报告中的横线同义。

### 为什么有两种命中率

vLLM 0.12.0 先在 [get_computed_blocks](https://github.com/vllm-project/vllm/blob/v0.12.0/vllm/v1/core/kv_cache_manager.py#L164-L204) 记录查找，之后才[分配槽位](https://github.com/vllm-project/vllm/blob/v0.12.0/vllm/v1/core/sched/scheduler.py#L465-L584)。容量不足时，同一等待请求在首次获准前可能重复查找。请求返回的明细取[首次成功分配时的命中](https://github.com/vllm-project/vllm/blob/v0.12.0/vllm/v1/core/sched/scheduler.py#L627-L633)。已被抢占的请求恢复时的查找另记在 preempted 计数中。

因此，查询命中率衡量查找行为，请求复用率衡量成功请求实际避免的前缀计算。独占服务且请求全部成功时，额外命中数应在 0 和额外查询数之间。复核脚本分别验证每个计数器的原始增量、请求明细合计和这个区间，再独立核算调度工作量。旧实测记录保留了早期两种计数不等的原始告警，复算程序直接用当时的原始数据计算两项比例。

### 重算量怎么交叉验证

一次固定长度、无推测解码、无跨设备 KV 传输的同步推理中，最后生成的 token 不会再次送入同一请求。因此可用下面的等式复核单个窗口的调度量。

```text
总调度 token = 输入 token 合计 - 首次命中 token 合计
             + 输出 token 合计 - 成功请求数
             + 抢占后重复调度 token 合计
```

例如某请求有 256 个输入、128 个输出，首次命中 160 个位置，抢占恢复额外调度 20 个位置。按此式总调度量是 243。无抢占时为 223。两者相差 20 个 token，并不意味着时延同比例增长。详细统计逻辑见[调度器说明](scheduler.md)。

## 在结果文件里找证据

| 文件 | 用途 |
| --- | --- |
| `manifest.json` | 记录版本、设备、生成参数、完整场景配置和本地服务启动参数 |
| `report.html` | 离线阅读汇总和轨迹时序。无需连接外部网站 |
| `summary.csv`、`summary.json` | 每个配置、缓存开关和重复序号占一行。适合后续画图 |
| `apc-*.log`、`apc-*-scheduler.jsonl` | 本地服务日志与逐请求调度记录。后者包含预热，按各场景摘要内的字节偏移切分 |
| `变体/序号-场景/plan.jsonl` | 每条轨迹首轮的完整输入 ID、采样种子、预算和工具观测 ID |
| `tokens.jsonl` | 按轨迹 ID 和轮次关联的实际输出 ID |
| `requests.csv`、`trajectories.csv` | 每轮请求及整条轨迹的时间、计数和状态 |
| `samples.csv` | 按相对秒记录的服务计数器原值、队列、并发、KV 和 GPU 采样 |
| `summary.json`（场景目录） | 单窗口完整指标、计划哈希、缓存命名空间和告警 |

## 实验顺序建议

先跑 smoke 检查数据链路，再做 pressure 确认能观察到抢占和重调。正式对比固定模型版本、KV 预算、生成参数、输入和探针开关，单独改变一个变量。每个设置至少做几次重复保留全部样本，报告吞吐中位数、整批用时和波动范围。用 `--apc off` 与 `--apc on` 分开执行可以交替先后顺序，避免设备温度与策略绑定。

分析时先检查输入计划和输出总量是否相当，再看命中与重调是否变化，最后结合吞吐、轨迹时延和总耗时判断收益。把固定长度实验与允许提前结束的实验分表，避免把生成量下降误读成推理加速。前缀缓存开关是开源框架已有机制，适合作为后续自行设计管理策略的对照。

## 混合负载三策略实验的复核方法

在同一个模型实例中，A 表示原始基线，B 表示当前准入，C 表示改进调度。每一轮、每个场景内连续运行三者。[执行计划](../rollout_bench/bench.py)按 ABC、BCA、CAB、CBA、ACB、BAC 轮换，相邻场景从不同的排列开始。每种策略在六轮里各有两次排第一、第二和第三。原始双组实验继续按原有的正反顺序交替。

[三组统计程序](../rollout_bench/triple.py)先调用离线复核，再读取同一模型、场景、轮次下的三个连续窗口。确认三组都成功、服务参数与缓存容量一致、输入计划哈希一致、总输入与总输出相同。固定长度模式下逐请求核对生成数和预算，禁止重复使用相同的缓存命名空间。原始数据分为两个模型目录，各自保留 `manifest.json`、调度日志、逐请求记录与实际生成的 token。

| 字段 | 如何复算 |
| --- | --- |
| `order` | 在运行汇总中按实际先后读取三种策略，保留在 `triples.csv` |
| `longest_queue_ms` | 取总生成预算最大的轨迹首轮发出前的等待时间，并列时取中位数 |
| `short_ready_ms` | 取预算最短的一组请求各自从就绪到完成的时间，再取该窗口的中位数 |
| `tail_ms` | 最后两条轨迹的完成时刻相减。单轮时等于只剩最后一条请求未完成的时长，包含传输等开销 |
| `inflight_peak` | 逐请求对 `[start_s, end_s)` 做事件扫描，同一时刻先减后加 |
| `span_vs_kv_pct`、`span_vs_baseline_pct` | 同组改进吞吐除以对应的参照吞吐，减一乘 100。分组表中取六次结果的中位数 |
| `*_loo_min`、`*_loo_max` | 去掉同一轮的三个窗口后重算中位数，遍历所有轮次取上下界。它衡量单轮影响，不是置信区间 |
| `*_sum`、`*_wins` | 同一模型场景的累计开销、同轮吞吐严格更高的次数 |

对单轮且最多 16 条轨迹的负载，[三组图表](../experiments/triple/index.html)将同一轨迹在三种策略下的请求时间对齐。每列的右边界对应本组三个窗口中最长的耗时。横条从发起请求延伸到响应结束，左侧留白是等待时间。选择轮次可逐组复查。多轮场景请查看各模型的 `report.html`。

### 本地临时服务

每次运行都由 [guard.py](../rollout_bench/guard.py) 在 Linux 中取得单卡文件锁，再启动 vLLM。锁按本机项目环境与 GPU 编号区分，在进程退出后自动释放。父进程意外退出时，Linux 会向服务发送终止信号。此机制只约束使用同一目录和 GPU 编号的项目启动器，不能排除其他程序带来的显卡竞争。正常退出仍由 [local.py](../rollout_bench/local.py) 负责等待服务退出和归档调度日志。

## 对应的实现资料

- vLLM [流式补全协议](https://docs.vllm.ai/en/v0.12.0/serving/openai_compatible_server/) 与 [缓存明细返回条件](https://github.com/vllm-project/vllm/blob/v0.12.0/vllm/entrypoints/openai/serving_completion.py#L445-L502)。
- vLLM [Prometheus 生产指标](https://docs.vllm.ai/en/v0.12.0/usage/metrics/) 与 [V1 时间区间定义](https://github.com/vllm-project/vllm/blob/v0.12.0/vllm/v1/metrics/stats.py#L307-L318)。
- vLLM [前缀命中统计](https://github.com/vllm-project/vllm/blob/v0.12.0/vllm/v1/metrics/stats.py#L118-L129) 与 [KV 块复用查找](https://github.com/vllm-project/vllm/blob/v0.12.0/vllm/v1/core/kv_cache_manager.py#L163-L183)。
- [Linux GPU 安装说明](https://docs.vllm.ai/en/v0.12.0/getting_started/installation/gpu/) 和 [PagedAttention 原论文](https://arxiv.org/abs/2309.06180)。
