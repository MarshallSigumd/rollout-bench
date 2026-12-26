# 第四轮 · 独立追加实验，未并入主矩阵

[分析报告](../../docs/round4.md) · [主试验看板](../round4/index.html) · [配对明细](pairs.csv) · [置信区间与敏感性](aggregate.csv) · [历史与奖励](conditions.csv) · [验收](targets.csv)

每行是一种策略在该条件的全部窗口。吞吐、耗时和步数取中位数，调用、输出、length、抢占、重调、历史补算取合计。length 为引擎结束原因，另见[实际用满预算与 stop 交叉表](termination.csv)。对照列给出同组吞吐比减一的中位数。固定组必须满足等量核验。自然停止、开发与校准组不列提速。“—”表示不适用或未观测。

## wave-qwen · mixed_c8

[窗口明细](wave-qwen/summary.json) · [请求](wave-qwen/requests.csv) · [选择记录](wave-qwen/decisions.csv) · [同题完成跨度](wave-qwen/groups.csv)

| 策略 | 重复 | 调用 | 输出 | length | token/s | 批耗时 s | 步数 | 抢占 | 重调 | 历史补算 | 相对adaptive | 相对span |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| span | 6 | 48 | 6,144 | 48 | 243.57 | 4.20 | 256.0 | 0 | 0 | — | — | — |
| adaptive | 6 | 48 | 6,144 | 48 | 239.61 | 4.28 | 259.0 | 0 | 0 | — | — | -2.04% |
| wave | 6 | 48 | 6,144 | 48 | 237.92 | 4.30 | 256.0 | 0 | 0 | — | +1.26% | -1.77% |

## wave-qwen · mixed_reverse

[窗口明细](wave-qwen/summary.json) · [请求](wave-qwen/requests.csv) · [选择记录](wave-qwen/decisions.csv) · [同题完成跨度](wave-qwen/groups.csv)

| 策略 | 重复 | 调用 | 输出 | length | token/s | 批耗时 s | 步数 | 抢占 | 重调 | 历史补算 | 相对adaptive | 相对span |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| adaptive | 6 | 48 | 6,144 | 48 | 251.18 | 4.08 | 259.0 | 0 | 0 | — | — | -2.12% |
| wave | 6 | 48 | 6,144 | 48 | 257.91 | 3.97 | 256.0 | 0 | 0 | — | +1.00% | -1.77% |
| span | 6 | 48 | 6,144 | 48 | 263.92 | 3.88 | 256.0 | 0 | 0 | — | — | — |

## wave-qwen · tool_wait

[窗口明细](wave-qwen/summary.json) · [请求](wave-qwen/requests.csv) · [选择记录](wave-qwen/decisions.csv) · [同题完成跨度](wave-qwen/groups.csv)

| 策略 | 重复 | 调用 | 输出 | length | token/s | 批耗时 s | 步数 | 抢占 | 重调 | 历史补算 | 相对adaptive | 相对span |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| wave | 6 | 96 | 4,608 | 96 | 254.41 | 3.02 | 163.5 | 0 | 0 | 3,920 | +23.50% | +1.13% |
| span | 6 | 96 | 4,608 | 96 | 244.10 | 3.15 | 164.0 | 0 | 0 | 3,968 | — | — |
| adaptive | 6 | 96 | 4,608 | 96 | 205.27 | 3.74 | 211.0 | 0 | 0 | 768 | — | -16.76% |

## wave-qwen · multi_eos

[窗口明细](wave-qwen/summary.json) · [请求](wave-qwen/requests.csv) · [选择记录](wave-qwen/decisions.csv) · [同题完成跨度](wave-qwen/groups.csv)

| 策略 | 重复 | 调用 | 输出 | length | token/s | 批耗时 s | 步数 | 抢占 | 重调 | 历史补算 | 相对adaptive | 相对span |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| span | 6 | 96 | 9,754 | 67 | 204.34 | 8.11 | 512.0 | 0 | 0 | 8,272 | — | — |
| adaptive | 6 | 96 | 9,805 | 69 | 197.90 | 8.24 | 502.5 | 0 | 0 | 1,056 | — | — |
| wave | 6 | 96 | 9,772 | 68 | 199.54 | 8.47 | 510.5 | 0 | 0 | 944 | — | — |

## wave-smol · mixed_c8

[窗口明细](wave-smol/summary.json) · [请求](wave-smol/requests.csv) · [选择记录](wave-smol/decisions.csv) · [同题完成跨度](wave-smol/groups.csv)

| 策略 | 重复 | 调用 | 输出 | length | token/s | 批耗时 s | 步数 | 抢占 | 重调 | 历史补算 | 相对adaptive | 相对span |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| span | 3 | 24 | 3,072 | 24 | 237.41 | 4.31 | 256.0 | 0 | 0 | — | — | — |
| adaptive | 3 | 24 | 3,072 | 24 | 223.61 | 4.58 | 259.0 | 0 | 0 | — | — | -2.89% |
| wave | 3 | 24 | 3,072 | 24 | 247.13 | 4.14 | 256.0 | 0 | 0 | — | +4.94% | -1.16% |

## wave-smol · mixed_reverse

[窗口明细](wave-smol/summary.json) · [请求](wave-smol/requests.csv) · [选择记录](wave-smol/decisions.csv) · [同题完成跨度](wave-smol/groups.csv)

| 策略 | 重复 | 调用 | 输出 | length | token/s | 批耗时 s | 步数 | 抢占 | 重调 | 历史补算 | 相对adaptive | 相对span |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| adaptive | 3 | 24 | 3,072 | 24 | 227.20 | 4.51 | 258.0 | 0 | 0 | — | — | -6.77% |
| wave | 3 | 24 | 3,072 | 24 | 240.24 | 4.26 | 256.0 | 0 | 0 | — | +5.31% | -1.98% |
| span | 3 | 24 | 3,072 | 24 | 245.10 | 4.18 | 256.0 | 0 | 0 | — | — | — |

## wave-smol · tool_wait

[窗口明细](wave-smol/summary.json) · [请求](wave-smol/requests.csv) · [选择记录](wave-smol/decisions.csv) · [同题完成跨度](wave-smol/groups.csv)

| 策略 | 重复 | 调用 | 输出 | length | token/s | 批耗时 s | 步数 | 抢占 | 重调 | 历史补算 | 相对adaptive | 相对span |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| wave | 3 | 48 | 2,304 | 48 | 270.42 | 2.84 | 164.0 | 0 | 0 | 2,192 | +26.33% | +4.03% |
| span | 3 | 48 | 2,304 | 48 | 245.09 | 3.13 | 163.0 | 0 | 0 | 2,080 | — | — |
| adaptive | 3 | 48 | 2,304 | 48 | 214.06 | 3.59 | 212.0 | 0 | 0 | 384 | — | -19.56% |

## wave-smol · multi_eos

[窗口明细](wave-smol/summary.json) · [请求](wave-smol/requests.csv) · [选择记录](wave-smol/decisions.csv) · [同题完成跨度](wave-smol/groups.csv)

| 策略 | 重复 | 调用 | 输出 | length | token/s | 批耗时 s | 步数 | 抢占 | 重调 | 历史补算 | 相对adaptive | 相对span |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| span | 3 | 48 | 4,902 | 32 | 182.53 | 8.66 | 523.0 | 0 | 0 | 4,432 | — | — |
| adaptive | 3 | 48 | 4,945 | 34 | 191.86 | 8.57 | 518.0 | 0 | 0 | 384 | — | — |
| wave | 3 | 48 | 5,059 | 33 | 197.67 | 8.61 | 517.0 | 0 | 0 | 384 | — | — |
