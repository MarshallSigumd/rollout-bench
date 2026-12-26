# 第四轮 · 独立追加实验，未并入主矩阵

[分析报告](../../docs/round4.md) · [主试验看板](../round4/index.html) · [配对明细](pairs.csv) · [置信区间与敏感性](aggregate.csv) · [历史与奖励](conditions.csv) · [验收](targets.csv)

每行是一种策略在该条件的全部窗口。吞吐、耗时和步数取中位数，调用、输出、length、抢占、重调、历史补算取合计。length 为引擎结束原因，另见[实际用满预算与 stop 交叉表](termination.csv)。对照列给出同组吞吐比减一的中位数。固定组必须满足等量核验。自然停止、开发与校准组不列提速。“—”表示不适用或未观测。

## extra-qwen · tool_wait

[窗口明细](extra-qwen/summary.json) · [请求](extra-qwen/requests.csv) · [选择记录](extra-qwen/decisions.csv) · [同题完成跨度](extra-qwen/groups.csv)

| 策略 | 重复 | 调用 | 输出 | length | token/s | 批耗时 s | 步数 | 抢占 | 重调 | 历史补算 | 相对adaptive | 相对亲和 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| affinity | 6 | 96 | 4,608 | 96 | 264.26 | 2.91 | 164.0 | 0 | 0 | 3,904 | — | — |
| adaptive | 6 | 96 | 4,608 | 96 | 218.31 | 3.52 | 214.0 | 0 | 0 | 768 | — | -20.57% |
| balanced | 6 | 96 | 4,608 | 96 | 269.19 | 2.85 | 164.0 | 0 | 0 | 3,968 | +22.50% | +1.87% |

## extra-qwen · grouped

[窗口明细](extra-qwen/summary.json) · [请求](extra-qwen/requests.csv) · [选择记录](extra-qwen/decisions.csv) · [同题完成跨度](extra-qwen/groups.csv)

| 策略 | 重复 | 调用 | 输出 | length | token/s | 批耗时 s | 步数 | 抢占 | 重调 | 历史补算 | 相对adaptive | 相对亲和 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| adaptive | 6 | 96 | 12,288 | 96 | 287.72 | 7.12 | 447.0 | 105 | 5,461 | — | — | +12.01% |
| balanced | 6 | 96 | 12,288 | 96 | 236.19 | 8.68 | 554.5 | 35 | 3,873 | — | -17.87% | -9.20% |
| affinity | 6 | 96 | 12,288 | 96 | 251.29 | 8.15 | 516.0 | 0 | 0 | — | — | — |

## extra-qwen · tool_now

[窗口明细](extra-qwen/summary.json) · [请求](extra-qwen/requests.csv) · [选择记录](extra-qwen/decisions.csv) · [同题完成跨度](extra-qwen/groups.csv)

| 策略 | 重复 | 调用 | 输出 | length | token/s | 批耗时 s | 步数 | 抢占 | 重调 | 历史补算 | 相对adaptive | 相对亲和 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| balanced | 6 | 96 | 4,608 | 96 | 283.11 | 2.71 | 163.0 | 0 | 0 | 3,936 | +7.57% | -4.02% |
| affinity | 6 | 96 | 4,608 | 96 | 286.20 | 2.68 | 163.0 | 0 | 0 | 4,160 | — | — |
| adaptive | 6 | 96 | 4,608 | 96 | 260.44 | 2.95 | 196.0 | 0 | 0 | 768 | — | -9.23% |

## extra-qwen · tool_long

[窗口明细](extra-qwen/summary.json) · [请求](extra-qwen/requests.csv) · [选择记录](extra-qwen/decisions.csv) · [同题完成跨度](extra-qwen/groups.csv)

| 策略 | 重复 | 调用 | 输出 | length | token/s | 批耗时 s | 步数 | 抢占 | 重调 | 历史补算 | 相对adaptive | 相对亲和 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| affinity | 6 | 96 | 12,288 | 96 | 265.39 | 7.72 | 516.0 | 0 | 0 | 9,584 | — | — |
| adaptive | 6 | 96 | 12,288 | 96 | 243.05 | 8.43 | 516.5 | 0 | 0 | 768 | — | -6.91% |
| balanced | 6 | 96 | 12,288 | 96 | 238.30 | 8.59 | 517.0 | 0 | 0 | 768 | -3.43% | -7.98% |

## extra-qwen · multi_eos

[窗口明细](extra-qwen/summary.json) · [请求](extra-qwen/requests.csv) · [选择记录](extra-qwen/decisions.csv) · [同题完成跨度](extra-qwen/groups.csv)

| 策略 | 重复 | 调用 | 输出 | length | token/s | 批耗时 s | 步数 | 抢占 | 重调 | 历史补算 | 相对adaptive | 相对亲和 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| adaptive | 6 | 96 | 9,346 | 61 | 212.29 | 7.40 | 473.5 | 0 | 0 | 832 | — | — |
| balanced | 6 | 96 | 9,360 | 60 | 205.26 | 7.62 | 470.5 | 0 | 0 | 832 | — | — |
| affinity | 6 | 96 | 9,351 | 61 | 211.42 | 7.22 | 478.0 | 0 | 0 | 8,816 | — | — |

## extra-smol · tool_wait

[窗口明细](extra-smol/summary.json) · [请求](extra-smol/requests.csv) · [选择记录](extra-smol/decisions.csv) · [同题完成跨度](extra-smol/groups.csv)

| 策略 | 重复 | 调用 | 输出 | length | token/s | 批耗时 s | 步数 | 抢占 | 重调 | 历史补算 | 相对adaptive | 相对亲和 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| affinity | 3 | 48 | 2,304 | 48 | 268.88 | 2.86 | 163.0 | 0 | 0 | 2,192 | — | — |
| adaptive | 3 | 48 | 2,304 | 48 | 205.30 | 3.74 | 213.0 | 0 | 0 | 384 | — | -21.72% |
| balanced | 3 | 48 | 2,304 | 48 | 253.44 | 3.03 | 163.0 | 0 | 0 | 2,160 | +23.59% | -3.26% |

## extra-smol · grouped

[窗口明细](extra-smol/summary.json) · [请求](extra-smol/requests.csv) · [选择记录](extra-smol/decisions.csv) · [同题完成跨度](extra-smol/groups.csv)

| 策略 | 重复 | 调用 | 输出 | length | token/s | 批耗时 s | 步数 | 抢占 | 重调 | 历史补算 | 相对adaptive | 相对亲和 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| adaptive | 3 | 48 | 6,144 | 48 | 298.66 | 6.86 | 447.0 | 56 | 2,740 | — | — | +19.93% |
| balanced | 3 | 48 | 6,144 | 48 | 235.57 | 8.69 | 516.0 | 15 | 2,342 | — | -21.12% | -5.41% |
| affinity | 3 | 48 | 6,144 | 48 | 249.03 | 8.22 | 516.0 | 0 | 0 | — | — | — |

## extra-smol · tool_long

[窗口明细](extra-smol/summary.json) · [请求](extra-smol/requests.csv) · [选择记录](extra-smol/decisions.csv) · [同题完成跨度](extra-smol/groups.csv)

| 策略 | 重复 | 调用 | 输出 | length | token/s | 批耗时 s | 步数 | 抢占 | 重调 | 历史补算 | 相对adaptive | 相对亲和 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| balanced | 3 | 48 | 6,144 | 48 | 233.69 | 8.76 | 518.0 | 0 | 0 | 384 | -2.12% | -3.95% |
| affinity | 3 | 48 | 6,144 | 48 | 243.29 | 8.42 | 516.0 | 0 | 0 | 4,432 | — | — |
| adaptive | 3 | 48 | 6,144 | 48 | 237.81 | 8.61 | 518.0 | 0 | 0 | 384 | — | -5.13% |

## extra-smol · multi_eos

[窗口明细](extra-smol/summary.json) · [请求](extra-smol/requests.csv) · [选择记录](extra-smol/decisions.csv) · [同题完成跨度](extra-smol/groups.csv)

| 策略 | 重复 | 调用 | 输出 | length | token/s | 批耗时 s | 步数 | 抢占 | 重调 | 历史补算 | 相对adaptive | 相对亲和 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| affinity | 3 | 48 | 4,511 | 29 | 187.32 | 7.79 | 452.0 | 0 | 0 | 4,607 | — | — |
| adaptive | 3 | 48 | 4,764 | 29 | 180.66 | 8.85 | 483.0 | 0 | 0 | 383 | — | — |
| balanced | 3 | 48 | 4,643 | 29 | 184.84 | 8.45 | 479.0 | 0 | 0 | 384 | — | — |

## extra-room · tool_wait

[窗口明细](extra-room/summary.json) · [请求](extra-room/requests.csv) · [选择记录](extra-room/decisions.csv) · [同题完成跨度](extra-room/groups.csv)

| 策略 | 重复 | 调用 | 输出 | length | token/s | 批耗时 s | 步数 | 抢占 | 重调 | 历史补算 | 相对adaptive | 相对亲和 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| affinity | 3 | 48 | 2,304 | 48 | 363.31 | 2.11 | 99.0 | 0 | 0 | 384 | — | — |
| adaptive | 3 | 48 | 2,304 | 48 | 278.94 | 2.75 | 148.0 | 0 | 0 | 384 | — | -23.22% |
| balanced | 3 | 48 | 2,304 | 48 | 386.71 | 1.99 | 99.0 | 0 | 0 | 384 | +38.63% | +6.44% |

## extra-room · grouped

[窗口明细](extra-room/summary.json) · [请求](extra-room/requests.csv) · [选择记录](extra-room/decisions.csv) · [同题完成跨度](extra-room/groups.csv)

| 策略 | 重复 | 调用 | 输出 | length | token/s | 批耗时 s | 步数 | 抢占 | 重调 | 历史补算 | 相对adaptive | 相对亲和 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| adaptive | 3 | 48 | 6,144 | 48 | 444.90 | 4.60 | 258.0 | 0 | 0 | — | — | -2.00% |
| balanced | 3 | 48 | 6,144 | 48 | 456.08 | 4.49 | 258.0 | 0 | 0 | — | +3.63% | -4.71% |
| affinity | 3 | 48 | 6,144 | 48 | 474.24 | 4.32 | 258.0 | 0 | 0 | — | — | — |

## extra-room · tool_long

[窗口明细](extra-room/summary.json) · [请求](extra-room/requests.csv) · [选择记录](extra-room/decisions.csv) · [同题完成跨度](extra-room/groups.csv)

| 策略 | 重复 | 调用 | 输出 | length | token/s | 批耗时 s | 步数 | 抢占 | 重调 | 历史补算 | 相对adaptive | 相对亲和 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| balanced | 3 | 48 | 6,144 | 48 | 269.23 | 7.61 | 452.0 | 0 | 0 | 1,776 | +21.98% | +4.53% |
| affinity | 3 | 48 | 6,144 | 48 | 257.57 | 7.95 | 452.0 | 0 | 0 | 1,776 | — | — |
| adaptive | 3 | 48 | 6,144 | 48 | 239.05 | 8.57 | 535.0 | 0 | 0 | 384 | — | -9.54% |
