# RolloutBench

在一张 GPU 上复现强化学习采样阶段的推理负载，观察同题多次采样、长短回答混排和工具等待怎样影响 KV Cache、吞吐与整批完成时间。第三轮加入可验证答案、组内相对奖励与真实首答反馈。测试覆盖推理及采样环节，不包含训练和参数更新。

本地使用 **vLLM 0.12.0 V1、Qwen2.5-0.5B-Instruct、SmolLM2-135M-Instruct 和 Qwen2.5-3B-Instruct-AWQ**。单卡同步调度，KV 使用 FP16。所有场景都可固定输入、输出预算和随机种子。服务只监听回环地址，测试结束后自动释放。

## 第十轮 · 谁少补，谁多补

[研究报告](docs/round10.md) · [离线交互页](experiments/round10/index.html) · [四格消融](docs/round10-factor.md) · [采集器验收](docs/round10-observer.md) · [设备边界](docs/round10-capability.md) · [复算指南](docs/round10-reproduction.md) · [阶段收据](experiments/round10/status.md) · [后续建议](docs/round11-plan.md)

在 72 个部分共享的旧窗上，按覆盖条数加权没有进一步减少整窗补算，其中 17 窗各有一条回访少补 80 个词元、另一条多补 80 个。逐版本复核显示，第一条回访重建的五块可被同题下一条直接复用。第十轮仅执行 CPU 回放、故障验收和无模型负载的只读能力检查。设备归属未获证，实际开关效应仍未知，默认策略未改。

在项目根目录执行 `python -B -m rollout_bench.reproduce10 --full` 可离线复算，不调用设备、不重新注入故障、不创建模型服务。下载后用浏览器打开离线交互页，切换 72 个来源窗和 14 组比较。旧任务建议仅记录当时计划，以[本轮协议](docs/round10-protocol.md)和[设计核验](docs/round10-design.md)为准。

## 第九轮 · 空闲块回收的收益与代价

[研究报告](docs/round9.md) · [逐窗交互页](experiments/round9/index.html) · [静态图](experiments/round9/analysis/savings.svg) · [原始收据](experiments/round9/status.md) · [冻结协议](docs/round9-protocol.md) · [离线复核](docs/round9-reproduction.md) · [第八轮勘误](docs/round8-errata.md) · [第十轮建议](docs/round10-plan.md)

已拆开客户端与零引用块回收，记录引擎实际入队、取槽和完整版本。第八轮 80 窗复算中，固定 Affinity 轨迹单换历史保护中位少补 488 个位置，轮换等待少 176。第九轮冷校准仅完成 3 个参照窗，第二次服务未能核实计算进程归属，按协议停止。新正式测试窗为 0，尚无真实 A1/A0 性能结论。运行 `python -B -m rollout_bench.reproduce9 --full` 可离线核对。

## 第八轮 · 第二条回访怎样影响第四条与末条

[第八轮报告](docs/round8.md) · [离线时间线](experiments/round8/index.html) · [八臂实测图](experiments/round8/analysis/dispatch.svg) · [分段图](experiments/round8/analysis/segments.svg) · [冻结判据](docs/round8-protocol.md) · [复核指南](docs/round8-reproduction.md) · [第九轮任务书](docs/round9-plan.md)

在 RTX 3060 Laptop、Qwen2.5-0.5B 和 vLLM 0.12.0 上完成 100 个测试窗及 45 个参照窗。原 250 ms 条件中，同题优先 S16 相对异题干预 D16 的整窗节步中位数为 193，轮换等待时仅 1/4 次满足联合条件。[八臂对照](docs/round8-p1.md)显示，S16 相对 Affinity 吞吐比只有 0.654。保留原默认策略，同实现测量未通过，未启动独立确认、边界或 3B。

[成组及混排](docs/round8-secondary.md)复核提前提交是否真的转为共同执行。[真实反馈闭环](docs/round8-feedback.md)单列触顶、语义结论与格式提示。全部 160 条首答均收到格式反馈，没有达到数字错误提示回放门槛。

下载完整项目后运行 `python -B -m rollout_bench.reproduce8 --full`，可离线复核原始记录、判定和图表。默认不启动 GPU。Windows 也可用 [Round8.cmd](Round8.cmd) 校验归档。

## 第七轮 · 让回访提早并行，追踪整批耗时

引用第七轮的回访放行标签、零等待结果、成组时间比和反馈覆盖率时，请同时查看[第七轮勘误与更正表](docs/round7-errata.md)。原始实验与主判定不变。

[研究报告](docs/round7.md) · [离线时间线](experiments/round7/index.html) · [配对区间图](experiments/round7/analysis/effects.svg) · [阶段与成本](experiments/round7/analysis/overview.csv) · [复算指南](docs/round7-methods.md) · [第八轮任务书](docs/round8-plan.md)

在 vLLM 0.12.0 上保留所有历史策略，独立实现[逐次回访准入](rollout_bench/branches7.py)、[成组限宽与混排](rollout_bench/secondary7.py)和[物理槽位复核](rollout_bench/metrics7.py)。每次只提交一条，硬容量按完整预算检查。结论按同次独立启动内配对，保留全部设备异常和反例。

- [定长回访](docs/round7-return.md)中 EH 相比 keep_root6 少 193 步，吞吐提高 43.45%，但相对 Affinity 下降 2.03%。自然回访 P95 和历史未命中率均未过门槛。开发阶段停止升级，没有进入确认、未见题或 3B 实测。
- [成组与混排](docs/round7-groups.md)中限宽将按题排列的抢占与重调降到零，对 Adaptive 吞吐保留 93.64%。固定短档优先把同步混排 64 档 P95 降低 65.34%，全体 P95 却增加 30.49%。
- [闭环反馈](docs/round7-feedback.md)用四道独立题目检查真实反馈、回答重复和严格末行判分。64 个对齐采样身份中，严格得分上升和下降均为零。当前保留旧默认方案。

双击 [Round7.cmd](Round7.cmd) 或在根目录运行以下命令。离线复算不启动推理服务。

```powershell
python -B -m rollout_bench.reproduce7 base early
python -B -m rollout_bench.reproduce7
```

## 第六轮 · 多轮历史复用与首轮等待

[研究报告](docs/round6.md) · [八策略离线看板](experiments/round6/index.html) · [全表与消融](experiments/round6/tables.md) · [复现方法](docs/round6-methods.md) · [历史回放](docs/round6-replay.md) · [第七轮任务书](docs/round7-plan.md)

保留前五轮策略和全部实验，加入 [Tide](rollout_bench/tide.py)。主实验 2,112 个测试窗口，39,200 次调用全部完成，输出 11,958,536 个 token。34,304 次定长调用逐条满足原预算。0.5B 核心场景各 16 批，3B 关键场景各 4 次独立启动。按整批配对，保留全部设备波动与三次中断记录。[39 项预定要求](experiments/round6/targets.csv)中 33 项点估计达标，35 项能计算区间，其中 22 项区间也达标。

- 按题排列时对 Cohort，Tide 将 96 次抢占、6,060 个重调位置降至零，吞吐保留 94.36%。原混排对 Span 最短档 P95 降低 28.66%，128 档增加 7.35%。
- 3B 混排对 Adaptive 吞吐提高 10.69%，95% 区间为 −1.32% 至 +12.87%。满上下文对 Baseline 吞吐提高 2.64%，仍有 145 次抢占。速度优势不能推广到全部设备状态。
- 自然两轮对 Affinity，Tide 历史未命中率降至其 20.84%，首轮 P95 仍达 2.50 倍。[独立回收对照](experiments/round6/guard.csv)和[六臂补测](experiments/round6-supplement/targets.csv)分别另测 80、72 窗。开启重排的 [Roots](rollout_bench/roots6.py) 将首轮 P95 控制到 Affinity 的 94.67%，二轮升至 122.85%，定长吞吐只保留 74.55%。[四项对照图](experiments/round6-prices/observed/tradeoff.svg)和[513 个决策复核](experiments/round6-prices/observed/summary.csv)展示了这项取舍。当前保留多种策略，不统一切换默认实现。

离线验证使用 Python 3.11 或更新版本。实测需要按[环境说明](docs/round5-methods.md)准备模型及 WSL，单卡完整复测耗时较长，入口为 [Round6.cmd](Round6.cmd)。

```powershell
python -B -m unittest discover -s tests -q
python -B -m rollout_bench.replay6 --check
python -B -m rollout_bench.archive6 --check
python -B -m rollout_bench.supplement6 --check
python -B -m rollout_bench.pricecheck6 --check
```

## 第五轮 · 按实际 KV 占用和释放时机成组准入

[分析报告](docs/round5.md) · [七策略离线看板](experiments/round5/index.html) · [全部对照与消融](experiments/round5/tables.md) · [开发回放](docs/round5-replay.md) · [复现与校准](docs/round5-methods.md) · [第六轮任务书](docs/round6-plan.md)

新增 [Cohort](rollout_bench/cohort.py) 和[引擎实时观察器](rollout_bench/probe5.py)，保留前四轮策略与实验。原配置按题排列时，相对 Adaptive 保住 **96.93%** 吞吐，抢占减少 **68.03%**，重调位置减少 **60.27%**。四题交错对 Baseline 吞吐提高 **99.38%**，对 Affinity 提高 **1.96%**。混排 64 档对 Span 的 P95 缩短 **28.59%**。自然两轮对 Affinity 的历史未命中比例下降 **92.38%**，但首轮 P95 增加 **146.08%**。20 个点估计门槛中有 19 个达标，吞吐和等待的波动范围见[逐项统计](experiments/round5/effects.csv)。

3B 使用 8,192 上下文、最多 32 条并发和 1,536 个可用物理块。64 条长短混排下，Cohort 相对 Adaptive 吞吐提高 **19.49%**，相对 Baseline 提高 **5.99%**，抢占从基线的 20 次降至 0。满上下文对基线慢 **9.29%**。大规模每条件各一组配对，存在跨启动波动。自然结束不作等量速度比较。

1,220 个正式窗口包含 20,208 次调用与 4,258,851 个生成 token。固定组 17,760 次调用全部按原预算生成。[新题验证](experiments/round5/transfer/effects.csv)和[追加校准](experiments/round5/paired_calibration/windows.csv)分开报告。核查归档只需 Python 标准库，实际重测前请按[第五轮方法](docs/round5-methods.md)准备三个模型。看板下载后可离线打开。

```powershell
python -B -m rollout_bench.replay5 --check
python -B -m rollout_bench.archive5 --check
# 仅在准备好 WSL、模型和独占 GPU 后运行完整第五轮主矩阵
.\Round5.cmd
```

## 第四轮 · 自适应共享前缀调度

[分析报告](docs/round4.md) · [五策略离线看板](experiments/round4/index.html) · [全量结果表](experiments/round4/tables.md) · [消融与复现](docs/round4-methods.md) · [分档公平性](docs/round4-sensitivity.md) · [追加验证](docs/round4-followup.md) · [第五轮任务书](docs/round5-plan.md)

新增 [Adaptive](rollout_bench/adaptive.py)，保留 Baseline、KV、Span 和 Affinity。主矩阵 690 个 GPU 窗口，包含五策略实测、六配置消融、开发与观测开销校准。Qwen 148 块下，四题交错相对原始基线 **+97.71%**、相对 Affinity **+0.23%**。已按题排列时比 Affinity 快 **9.74%**，代价是恢复了抢占。混排最短档对 Span 的 P95 降低 **32.22%**，但 128 档等待明显变长。自然两轮的历史未命中比例相对 Affinity 降低 **91.49%**，固定短工具任务却慢 **16.85%**。

两次追加验证分别保留了 [Balanced 的 153 个窗口](experiments/round4-followup/tables.md)和 [Wave 的 108 个窗口](experiments/round4-wave/tables.md)。在独立 Qwen 对照中，Wave 相对同批 Adaptive 把 128 档耗时降低 **48.13%**，固定短工具吞吐提高 **23.50%**。短工具补算量回升，已按题排列时也未解决抢占代价。追加数据与原来的 11 项验收分开。三批合计 951 个窗口、13,736 次调用、1,472,297 个生成 token。所有速度比较都要求相同工作量，自然结束组只用于诊断。

在项目根目录运行以下命令。看板下载后可离线打开。主矩阵重测和两批追加验证的入口分别见[复现说明](docs/round4-methods.md)。

```powershell
# Windows 离线核验，覆盖三份归档、逐请求预算及原始调度事件
python -B -m rollout_bench.round4_check --all
python -B -m rollout_bench.round4_sensitivity --check
python -B -m rollout_bench.round4_figures --check

# 已配置 WSL、GPU 和模型时，重测主矩阵或指定批次，各自写入新目录
.\Round4.cmd
.\Round4.cmd --jobs independent-test components
```

## 第三轮 · 真实采样与前缀亲和调度

[分析报告](docs/round3.md) · [实验方法与复现](docs/round3-methods.md) · [四策略交互看板](experiments/round3/index.html) · [全量附表](experiments/round3/tables.md) · [诊断 CSV](experiments/round3/diagnostics.csv) · [第四轮任务书](docs/round4-plan.md)

Qwen 的主实验中，四题各采样四次，首轮输入 1,024 token，每条输出 128 token，并发上限 8，KV 可用 148 块。前缀亲和在交错顺序下相对原始基线的配对吞吐提升中位数为 **105.04%**。原始基线和新策略的预填充计算量中位数分别为 16,104 和 4,240 token。换成按题排列的同一批输入，吞吐变化为 **−14.38%**。这些是四次等量重复的局部结果。自然结束的样本只做工作量和质量诊断。

第三轮共 272 个窗口、4,288 次模型调用、522,404 个输出 token。56 组等量实验中，新策略在 41 组超过基线、34 组超过长请求优先，相对这两者的配对吞吐变化中位数分别为 +36.43% 和 +3.03%。另 12 组自然停止实验完整保留，前缀亲和有 91 次达到长度上限，基线为 89 次。详见[逐组数据](experiments/round3/pairs.csv)。

在 Windows 下载完整项目后可直接打开 `experiments/round3/index.html`，选择场景、重复序号与时间线指标。GitHub 网页可直接阅读分析和附表。完整重测运行 `Round3.cmd`，会依次启动本地模型，新数据写入 `results` 下独立目录。测试前建议查看[运行清单](configs/round3_campaign.json)。

```powershell
# 在项目根目录无 GPU 核验第三轮归档，含逐步重放与看板复算
python -m rollout_bench.campaign3 --check experiments/round3

# 只重测主实验，默认全量工作不变
.\Round3.cmd --jobs qwen-core
```

## 历史研究

**长短混合负载的三策略实验**　[分析报告](docs/results.md) · [调度设计](docs/admission.md) · [交互图表和同轮时间线](experiments/triple/index.html) · [统计附表](experiments/triple/tables.md) · [逐组 CSV](experiments/triple/triples.csv)

双击 `Triple.cmd` 可在同一推理服务上依次比较原始基线、当前 KV 准入、改进的长请求优先调度。分别让最长的请求排第六、第一和最后，观察整批吞吐、抢占重算及短请求等待。每种负载轮换六种策略执行顺序。

在最初的 `mixed_c8` 场景，Qwen 和 SmolLM2 相对当前准入的吞吐提升中位数分别为 **27.50% 和 26.32%**，相对原始基线分别提升 **2.65% 和 2.69%**。两个模型的 12 组三方对照中，改进调度均为零抢占、零抢占重算。64 token 短请求的就绪到完成时延增至当前准入的约 2.3 倍。若关注整批完成速度，优先查看 `span` 的时间线。

**此前的五场景双策略实验**　[正式实验附表](experiments/tables.md) · [独立复测附表](experiments/replication/tables.md) · [逐对 CSV](experiments/pairs.csv)

在 RTX 3060 Laptop GPU 上，正式实验的 40 对测量共完成 768 个请求。KV 准入将抢占从 56 次降至 0，避免了 9,843 个 token 的抢占重算。仅 11 对测量的吞吐提高。报告分析了长请求的排队以及多轮历史复用的代价。

在本地双击 [experiments/index.html](experiments/index.html)，可以切换 12 项指标并打开两种模型的轨迹时间线。GitHub 网页可直接阅读 Markdown 报告。图表在下载完整项目后离线使用，无需 GPU。

| 毕设交付项 | 查看实现 | 复现入口 |
| --- | --- | --- |
| ② 测试环境与性能采集 | [负载与计时](docs/methods.md) · [重算量核验](docs/scheduler.md) | `Run.cmd` |
| ③ KV 调度优化原型 | [块预留、前缀共享与回填](docs/admission.md) · [准入算法](rollout_bench/admission.py) | `Run.cmd --suite comparison --only mixed_c8` |
| ④ 优化前后对照实验 | [实验方案](configs/comparison.json) · [分析报告](docs/results.md) · [成对指标复算](rollout_bench/compare.py) | `Experiment.cmd` |
| ④ 混合负载三策略实验 | [三种排列](configs/mixed.json) · [三组复核与统计](rollout_bench/triple.py) | `Triple.cmd` |
| ②③④ 真实负载与四策略实验 | [真实题库](data/round3/README.md) · [逐步探针](rollout_bench/round3_probe.py) · [前缀亲和](rollout_bench/affinity.py) · [逐组复核](rollout_bench/campaign3.py) | `Round3.cmd` |
| ②③④ 自适应调度与五策略实验 | [独立题组](data/round4/README.md) · [块追踪](docs/round4-blocks.md) · [调度实现](rollout_bench/adaptive.py) · [全量复核](rollout_bench/round4_check.py) | `Round4.cmd` |

## 在已经配置好的 Windows 电脑上运行

双击 `Run.cmd` 启动快速测试。看到 `Report` 后，打开 `results` 下对应目录的 `report.html`，查看每个场景的吞吐、首 token 等待、活跃 KV 峰值和轨迹时间线。点击场景名可以找到逐请求 CSV 和原始 token ID。

也可以在项目目录的 PowerShell 中执行以下命令。

```powershell
# 3 个场景，16 条轨迹，24 个模型请求，固定生成 416 个 token
.\Run.cmd --suite smoke

# 分别关闭和开启 vLLM 的自动前缀缓存
.\Run.cmd --suite pressure --apc both

# 使用同一个推理服务，在相同实际块容量下交替跑基线和 KV 准入策略
.\Run.cmd --model qwen --suite comparison --strategy both --repeat 4 --warmup 4

# 两个模型、五个场景、两种策略、四轮重复，自动校验并生成对照表
.\Experiment.cmd 4

# 两个模型、三种排列、三种策略、六轮重复
.\Triple.cmd 6

# 只重测最初出现吞吐下降的混合负载
.\Run.cmd --model qwen --suite mixed --only mixed_c8 --strategy triple --repeat 6 --warmup 4

# 只改变并发度，重复三次
.\Run.cmd --suite study --only serial_c1 baseline_c4 burst_c8 --repeat 3

# 同一组多轮轨迹，比较有无工具等待
.\Run.cmd --suite study --only tool_fast tool_slow --apc both --repeat 3

# 全部 10 个研究场景
.\Run.cmd --suite study --repeat 3
```

每次运行生成一个新的 UTC 时间戳目录。双组和三组实验的原始数据、`index.html` 和 `tables.md` 分别存放在 `results/paired-*` 和 `results/triple-*`。归档在 `experiments/` 的实测记录保持不变。使用 Python 3.10 及以上版本即可在 Windows 上离线复核。

```powershell
# 核验随项目交付的原始记录
python -m rollout_bench.check experiments/smoke experiments/pressure experiments/qwen experiments/smol
python -m rollout_bench.check experiments/replication/qwen experiments/replication/smol

# 重新计算正式实验的逐对结果、图表和统计附表
python -m rollout_bench.compare experiments/qwen experiments/smol --out results/recomputed

# 从三组实验的原始请求、探针日志和计数器重建图表和附表
python -m rollout_bench.triple experiments/triple/qwen experiments/triple/smol --out results/recomputed-triple
```

执行过单模型测试后，也可以复核最近一次运行并打开报告。

```powershell
$latest = Get-ChildItem -Directory .\results | Where-Object { Test-Path (Join-Path $_.FullName 'summary.json') } | Sort-Object Name -Descending | Select-Object -First 1
python -m rollout_bench.check $latest.FullName
Start-Process (Join-Path $latest.FullName 'report.html')
```

## 第一次在其他机器上安装

本地脚本面向 NVIDIA GPU、Linux x86-64、Python 3.12 和 venv，需安装 curl、sha256sum，且 `nvidia-smi` 在 Linux 内可用。Windows 脚本默认使用 WSL2 的 `Ubuntu-24.04`。安装时预留足够空间容纳 PyTorch、CUDA 运行库、vLLM 和约 1.26 GB 的模型权重。首次联网安装后，测试使用本地模型。

- Windows 在项目目录双击 `Setup.cmd`，完成后运行 `Run.cmd`。两者应在同一 Windows 和 WSL 用户下执行。
- Linux 或其他 WSL 发行版在项目根目录运行以下命令。使用与 Windows 入口相同的 Python 代码。

```bash
bash scripts/setup.sh
bash scripts/run.sh --suite smoke
bash scripts/run.sh --suite pressure --apc both
bash scripts/experiment.sh 4
bash scripts/triple.sh 6
```

虚拟环境和模型保存在 Linux 的 `~/.local/share/rollout-bench/`。可在安装和运行前设置相同的 `ROLLOUT_HOME` 改变路径。安装脚本读取[依赖锁](requirements.lock)，下载 [Qwen 固定版本](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/tree/7ae557604adf67be50417f59c2c2f167def9a775) 和 [SmolLM2 固定版本](https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct/tree/12fd25f77366fa6b3b4b768ec3050bf629380bac)，按 [Qwen 清单](scripts/model.sha256)和 [SmolLM2 清单](scripts/smol.sha256) 校验 SHA-256。本仓库不分发权重。

## 连接已有 vLLM 服务

客户端只用 Python 标准库。提供独占服务的根地址，服务需要支持 `/version`、`/v1/models`、`/tokenize` 和返回 token ID 的流式 `/v1/completions`。在同一服务上通过 `/metrics` 抓取指标。默认不采集远端主机的整卡显存。客户端和服务在同一台机器上时，可指定 `--gpu 0`。如需认证，将密钥设在环境变量 `VLLM_API_KEY`。

```bash
python -m rollout_bench --url http://127.0.0.1:8000 --suite smoke
python -m rollout_bench --url http://127.0.0.1:8000 --model my-model --suite study --only long_shared
```

仅对确认启动了 `--enable-prompt-tokens-details` 的 vLLM 0.12.0 服务追加 `--details-enabled`，该版本会省略零命中的明细。普通远端服务可采集抢占计数、KV 采样占比等公开指标。精确的重调量及活跃块峰值依赖本地调度器探针。

## 选择实验

| 计划 | 对照方法 | 优先观察 |
| --- | --- | --- |
| [快速自检](configs/smoke.json) | 独立短答、共享前缀混合长短、三轮工具交互 | 成功请求数、输出 ID 数、跨轮历史 |
| [并发与长度](configs/study.json) | 固定 16 条轨迹比较并发 1、4、8。固定平均长度 64 比较等长和混合输出 | 输出吞吐、P95、整批耗时 |
| [前缀与交互](configs/study.json) | 比较单题单采样与双采样、1024 token 输入中共享 0 或 768、工具等待 0 或 250 ms | 前缀命中、历史补算、轨迹时延 |
| [缓存压力](configs/pressure.json) | 固定 256 输入和 128 输出，比较独立串行、独立并发 8、共享 160 token 并发 8 | 抢占次数、重调 token、活跃 KV 峰值 |
| [优化前后对照](configs/comparison.json) | 每场固定 8 条轨迹、首轮 272 输入、整批 1024 输出，分别测试低压、等长、混合、共享和多轮 | 重调 token、计入等待的 P95、吞吐比、整批用时 |
| [长短混合三策略](configs/mixed.json) | 同一长度分布，改变 256 token 预算所在的位置 | 最长轨迹启动、短请求时延、末两条轨迹完成间隔、吞吐与重算 |

`--apc both` 先关后开前缀缓存，分别启动服务。报告按场景和重复序号匹配输入计划，比较两种设置的整批耗时及吞吐。研究时建议交换执行顺序、重复测量，记录其他显卡负载。小模型和缩小的 KV 池用于制造可控压力，不能代表多机训练速度。

| 参数 | 用途 |
| --- | --- |
| `--config PATH` | 使用自己的 JSON，与 `--suite` 任选一个 |
| `--only NAME ...` | 仅执行指定场景 |
| `--repeat N`、`--seed N` | 同一输入重复测量，默认 1 次、种子 42 |
| `--allow-eos` | 允许模型提前结束，按实际 token 计数。默认忽略 EOS 以控制工作量 |
| `--interval 0.1`、`--warmup 2` | 采样周期以秒为单位，每次启动服务先预热两次 |
| `--apc on/off/both` | 本地服务的前缀缓存开关，默认 on |
| `--strategy baseline/kv/span` | 单独选择直接发出、按队列顺序预留 KV、长请求优先预留 KV |
| `--strategy both/triple` | 双组交替或三组轮换。comparison 默认 both，mixed 默认 triple，其他套件默认 baseline |
| `--model qwen/smol` | 本地模型选择。外接服务时此参数改为服务端模型 ID |
| `--kv-mib N` | 显式指定 KV 预算。不指定时 pressure、comparison 和 mixed 用 149 块，其他套件用 512 块，均含一个保留块 |
| `--no-probe` | 使用原生调度器，可评估探针开销 |
| `--out PATH` | 指定输出父目录，默认 `results` |

## 阅读结果和代码

[测量方法与文件说明](docs/methods.md) 解释指标口径、预热隔离、样例手算和实验设计。[调度器观测说明](docs/scheduler.md) 解释抢占恢复时如何精确统计重复调度的位置。

- [负载生成](rollout_bench/workloads.py) 构造受控算术与库存任务。[多轮调度](rollout_bench/runner.py) 负责同题多采样、工具等待以及历史拼接。
- [流式客户端](rollout_bench/client.py) 记录首个和末个 token 到达时间。[监控器](rollout_bench/telemetry.py) 抓取 Prometheus 和显卡数据。
- [本地服务管理](rollout_bench/local.py) 只启动本轮使用的服务。[指标复核](rollout_bench/check.py) 支持离线重复验算。

在项目根目录运行 `python -m unittest discover -s tests -v`，可在无 GPU 的环境中验证接口、计时、异常处理、计数器与报告生成。测试中的内存数据和临时 HTTP 服务只用于验证程序逻辑。

## 常见情况

- **已在运行**。同一 Linux 环境的同一 GPU 编号只能有一个本项目的临时服务。看到 `already running` 时等待该次实验完成。服务进程持有内核文件锁，退出后自动释放，磁盘上的空锁文件可以保留。为避免意外中断，建议在终端用 Ctrl+C 结束运行。
- **启动失败**。先看对应运行目录的 `apc-on.log` 或 `apc-off.log`。在 Ubuntu 内运行 `nvidia-smi` 查看显存余量。显存不足时可先关闭其他 GPU 任务，或连接独立服务。KV 预算只控制缓存，显卡还需要容纳权重和临时计算区。
- **短测的采样峰值偏低**。100 ms 的轮询可能错过短峰。优先查看每次调度更新的 `kv_active_mib_peak`，将 `kv_usage_peak` 用作采样参考。
- **前缀命中显示横线**。查看 `prefix_queries_tokens` 和 `warnings`。未执行前缀查找、未提供指标或计数器发生重置时，无法计算有效比例。
- **终端返回非零**。检查 `requests.csv` 的 `error` 和启动日志。出现失败时保留当场数据，停止继续测试，避免未完成请求污染下一场。
