# 第四轮实验方法 · 追踪多轮历史块的释放、覆盖和回访

[观测器与回放器](../rollout_bench/round4_probe.py) · [离线测试](../tests/test_round4_probe.py) · [原始计数口径](round3-methods.md) · [研究任务](round4-plan.md)

## 从一条轨迹看历史补算

设第一轮输入和生成的历史合计 544 个 token。最后一个 token 经采样得到，尚未作为输入参与下一次前向计算。引擎执行了 543 个位置，每块 16 个位置，最多留下 33 个可供下一轮直接复用的完整块，共 528 个 token。余下 16 个历史位置单独记作边界部分。

假设下一轮只命中前 31 块。第 32 块在回访前被另一个请求覆盖，第 33 块仍在原处，但连续前缀已中断。这条轨迹补算了 48 个历史位置。其中 16 个对应被覆盖的原块，16 个对应仍在原处的后续块，16 个属于边界部分。即使保留全部原块也不能据此断言可以省下 48 个位置。

## 观测范围

观测器适用于本研究的 vLLM 0.12.0 V1 单机单 GPU、同步调度、单一全注意力组、16-token 块环境。所有被比较的策略使用同一观测器。使用独立服务检查采集开销时，原生引擎和只记录结束事件的两种配置没有这些明细。

- 使用[引擎的分配入口](https://github.com/vllm-project/vllm/blob/v0.12.0/vllm/v1/core/kv_cache_manager.py)记录每次成功接纳的前缀命中槽和新分配槽，按请求中的逻辑顺序保留。
- 依据[物理块池的淘汰结果](https://github.com/vllm-project/vllm/blob/v0.12.0/vllm/v1/core/block_pool.py)区分成功删除旧缓存索引与重新分配一个未缓存的槽。记录匿名槽号，不导出缓存键、物理地址或提示文本。
- 同一窗口使用独立缓存盐。槽号从 0 开始按首次观察顺序命名，窗口之间不关联。每次重新分配产生一个新版本。同一槽号即使重复出现，也可能已指向完全不同的内容。
- 使用[调度器](https://github.com/vllm-project/vllm/blob/v0.12.0/vllm/v1/core/sched/scheduler.py)的抢占与完成事件回放引用计数。某条轨迹结束后，同题的其他请求可能继续持有同一块。只有所有引用都已释放，该块才能被重新分配。

## 如何读原始事件

每个压缩窗口中，`steps` 保留了第三轮的逐行 JSON 结构。调度步的 `blocks` 是有序事件列表。四项事件依次为请求种子、命中的槽号列表、本次新分配槽号列表、分配中成功淘汰旧缓存的槽号列表。仅包含请求种子的事件表示抢占释放。常规解码步可能没有槽位变动，列表为空。终止释放沿用 `done` 事件。

每个种子对应窗口内唯一一次模型调用。通过 `requests` 可找到该调用所属轨迹、题目和轮次。离线回放检查新分配数量、活跃引用、空闲命中、在用命中、同窗口淘汰数量、逻辑位置占用块数、释放数量和各请求历史补算量。回放器在下一轮首次成功准入时冻结原块状态，排除回访请求自身为补算申请新槽而引发的覆盖。同一步内发生的覆盖与回访仍按原事件顺序区分。

## 回访明细与计数

每条明细对应一次历史回访中的一个完整块或一个边界段。同一共享块可能关联多条轨迹。明细中 `created_step` 和 `created_by_seed` 指向原版本创建，`release_step` 表示上一轮完成，`last_idle_step` 表示截至回访最后一次引用归零。`overwrite_step` 和 `overwrite_seed` 记录该版本首次被覆盖的时间和新请求，`overwrite_purpose` 按新分配块的起始位置属于输入还是输出区分预填充和解码。`revisit_step` 是本轮首次成功分配所在的调度步。步数差没有包含无调度时的工具等待时长，分析等待需结合请求端时钟。

| 明细 outcome | 汇总字段 | 解释 |
| --- | --- | --- |
| hit_same、hit_other | block_history_hit_tokens | 回访命中原版本或其他等效副本。只统计历史实际长度以内的命中 |
| replaced_miss | block_replaced_miss_tokens | APC 开启，原完整块在回访前已经被覆盖，该位置没有命中 |
| resident_miss | block_resident_miss_tokens | APC 开启，原完整块仍在原处，回访未命中。可能由于更早的前缀中断 |
| tail_miss | block_tail_miss_tokens | 上一轮不能单独形成完整缓存的末段，长度为 1 到 16 个 token，回访未命中 |
| apc_off_miss | block_apc_off_miss_tokens | APC 关闭时所有未命中的完整历史块 |

四类未命中的 token 数之和等于 `history_refill_tokens`。加上历史命中量后等于请求携带的历史总长度。已经命中其他副本的历史即使原槽被覆盖，也计入命中。

`block_unique_loss_events` 按原块版本去重，统计发生过 replaced_miss 的版本数。同一次覆盖可能影响多条轨迹。窗口内所有成功淘汰数由 `block_window_evictions` 给出，还包括未回访的普通输出。两项均不能直接换算成可节省的 GPU 时间。覆盖某个历史块与出现补算同时发生，也不能证明单独保护这个块就能补齐连续前缀。

`block_sibling_touches` 统计当前请求命中由同题其他轨迹创建的版本的次数。它与第三轮通过去除跨题公共前缀计算的同题命中 token 数口径不同。`block_idle_touches` 和 `block_live_touches` 根据触碰前引用数是否为零区分空闲复用与在用共享。

## 离线复核

在项目根目录运行以下 Python 代码，可汇总一个正式实验窗口。把文件路径换成需要检查的压缩记录即可。

```python
from pathlib import Path
from rollout_bench.study3 import load
from rollout_bench.round4_probe import analyze_blocks

files = Path("experiments/round4").glob("*/raw/*.json.gz")
for path in files:
    raw = load(path)
    if raw["steps"] and any(r["turn"] > 1 for r in raw["requests"]):
        totals, details = analyze_blocks(raw)
        print(path, totals)
        print(details[0])
        break
```
