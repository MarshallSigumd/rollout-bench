# 第八轮复核与复现实验

## 先在 CPU 上检查已经交付的记录

在项目根目录用 Python 3.11 或更高版本执行。默认路径不联网、不加载模型，不提交任何任务。Windows 可双击根目录 Round8.cmd，Linux 可用 bash scripts/round8.sh。

```sh
python -B -m rollout_bench.reproduce8
python -B -m unittest discover -s tests -p 'test_*8.py'
python -B -m rollout_bench.reproduce8 --full
```

第一条校验[文件清单](../experiments/round8/sha256.txt)、工作量、条件、方案、抽签与[离线证据](../experiments/round8/gates/evidence.json)。第二条覆盖故障与判定边界。完整模式还会重建第七轮勘误、52 个离线窗口和 304 个成组及混排窗口，逐窗回放第八轮入队、选择、提交、真正执行、释放、输出和物理版本，复算阶段门、反馈资格、统计和图。复核使用归档的两份文本标签，不能把复算当作重新独立判读。重建表格比较内容，跨平台压缩头可以不同。原始压缩包须逐字节匹配摘要。

如已按原项目环境安装并缓存固定版本分词器，可在该虚拟环境运行 `python -B -m rollout_bench.decode8`，重新解码全部 2,320 条回复并核验 P4 的题干、指令与真实消息。此项另需本机 tokenizer.json，清单和常规完整复算均不需要模型文件。

[交互页](../experiments/round8/index.html)下载后可直接离线打开。选等待条件、启动和策略查看每一条起步、含输出步、释放步和补算位置。浏览器不需要外部字体、脚本或数据服务。仓库网页通常显示 HTML 源码，论文插图可直接查看 [G 与总步数](../experiments/round8/analysis/dispatch.svg) 和 [分段图](../experiments/round8/analysis/segments.svg)。

## 证据定位

|对象|路径或入口|可检查内容|
|---|---|---|
|预注册|[协议](round8-protocol.md) · [源码与负载](../experiments/round8/frozen/protocol.json) · [抽签](../experiments/round8/frozen/lottery.json) · [锁](../experiments/round8/frozen/lock.json)|源码、模型及核心包、真实题序、措辞、工具、种子和所有预定阶段|
|现场|[第一批开发记录](../experiments/round8/dev-00/attempt-000) · [首批原始窗口](../experiments/round8/dev-00/attempt-000/raw)|preflight、manifest、原始请求及回复、快照、引擎步、物理版本、设备、finished 和 checked|
|阶段|[启动与停止](../experiments/round8/status.md) · [各项收据](../experiments/round8/gates)|哪些条件通过、为什么不增加样本|
|主要数据|[全部开发窗](../experiments/round8/analysis/dev/windows.csv) · [逐请求](../experiments/round8/analysis/dev/calls.csv) · [首次分歧](../experiments/round8/analysis/dev/snapshots.json)|首轮指纹、时钟、在途、工具、顺序、实际执行与回收|
|复核|[配对明细](../experiments/round8/analysis/summary/dev-paired.csv) · [估计与敏感性](../experiments/round8/analysis/summary/dev-estimates.csv) · [分段](../experiments/round8/analysis/summary/dev-paths.csv)|每次成对原值、差值或比值，完整启动与设备分层|
|反馈|[题库](../configs/round8_questions.json) · [判读方法](round8-feedback-method.md) · [盲表、定位、资格及结果](../experiments/round8/feedback)|首答与真实提示、各自判读、封存身份、二答及独立回放准入|

原始 json.gz 是标准 gzip 压缩 JSON。每个窗口的 trace.decisions 按从零计的索引排列。ready、active、sleeping 分列，index 为空表示没有提交，detail.v8 内的 n 是本次决定**之前**已成功提交的回访数。commit 只有线程池接收后才写。p16 与 p18 是同一状态的两种报价，hard 含额外占用，aged 是年龄指定的候选下标。v 是该时刻 V 的选择，偏离 v 表示在当前路径同一状态下改选。不同臂各有独立时钟。steps 和 scheduler 各是逐行 JSON 字符串。以下示例仅列第一个开发窗口的第四条检查。

```python
from rollout_bench.study8 import ROOT8, load
r = load(ROOT8/"dev-00"/"attempt-000"/"raw"/"810-fixed0-S16.json.gz")
e = next(x for x in r["trace"]["decisions"] if x["detail"]["v8"]["n"] == 3)
z = e["detail"]["v8"]
print(e["ready"], z["hard"], z["p16"], z["p18"], z["commit"])
```

步表保留引擎步号和从零计的局部步号。释放步是包含释放的最后一步。calls 表中 first_step 来自真实任务条目，first_output_step 包含预填充末位产出的首 token，first_token_ms 是客户端首个 token 回传时刻。客户端排队从就绪到请求线程实际发出，另有 decision_ms、decision_end_ms、release_ms 与 end_ms。不能把同步调度间隔当作纯 GPU 时间。

## 隔离重测方法

以下是研究复现说明，现有归档无须重跑。新测使用独立项目副本和相同固定模型，不能改动正式目录后重新冻结。先按项目环境说明准备原 vLLM 0.12.0、WSL、模型和分词文件，保留 R6/R7 全部历史输入及源码。运行机设置 Python 字节码关闭、OPENBLAS_NUM_THREADS=1、MALLOC_ARENA_MAX=2、TOKENIZERS_PARALLELISM=false。新目录从正式副本选取第八轮的 frozen、offline、errata、secondary、gates/offline.json，其余测量结果只留在原归档。保留同一抽签用于复现固定顺序，不能当作又一套随机验证。新研究应另立来源、时段与统计方案。

按 [study8.py](../rollout_bench/study8.py) 的显式阶段入口单次运行，先 verify 再 cal。校准通过后分别运行 aa 和 dev。两者都过门才考虑 confirm，再按独立性检查决定 bound。只有状态核准才进入下一项。当前数据已关闭后两项。P4 只依赖校准与自身安全检查，使用 p4 命令。每阶段调用格式为 `python -B -m rollout_bench.study8 阶段名`。启动前确认单卡空闲，任何新任务冲突先让出。每个新启动都重验模型、池、版本、盐及输出。启动由实验者显式控制，不提供自动追测入口。

反馈判读按 `python -B -m rollout_bench.blind8 first` 生成首答匿名集。两名判读者各自仅看 first-public，分别给出 first-A.csv、first-B.csv，字段 index、label、note。标签只能为 correct、wrong、ambiguous。把实际判读来源记入复现副本后运行 seal 封存，之后才运行 last 生成二答集，独立标注后运行 closed。达到资格门槛才可调用 study8 follow，再用 blind8 replay 与 paired 复核。原记录执行完整复算时沿用归档标签。
