# 复核第九轮

[研究报告](round9.md) · [原始目录](../experiments/round9/) · [协议](round9-protocol.md) · [第八轮勘误](round8-errata.md) · [交互页](../experiments/round9/index.html)

## 一　离线复算

请在仓库根目录运行。保留原目录结构和历史档案。Windows 可双击 [Round9.cmd](../Round9.cmd)，Linux 可执行 `bash scripts/round9.sh --full`。常规复算用 Python 3.12 或 3.13 标准库，无需访问服务、GPU 或下载模型。

```powershell
python -B -m rollout_bench.reproduce9
python -B -m rollout_bench.reproduce9 --full
python -B -m unittest discover -s tests -p "test_*9.py"
```

第一条检查 [SHA-256 清单](../experiments/round9/sha256.txt)、冻结源码和输入、试验矩阵、前后两次服务收据、真实时钟及关闭决定。报告中的 CLOSED 是预期结果。第二条再复核 R8 勘误、80 窗客户端与物理回放、区间证书、小规模穷举、版本证据、逐步表格和图表。原始 .gz 文件按清单校验，重新压缩后的结果还比较解压内容。校验程序不会续跑实验。第三条执行 31 项本轮合成、故障和历史档案测试。若有 Node.js，可用 `node tests/round9-view.cjs` 遍历全部窗口和可选对照。

根目录下的 [交互页](../experiments/round9/index.html)可直接在本机打开。每个身份的“净省”取切换前减切换后。页面只有历史回放和本轮参照，不含新的正式对照。HTML 里已嵌入数据，GitHub 文件预览不会执行脚本。GitHub 可直接查看[静态图](../experiments/round9/analysis/savings.svg)。

## 二　有已安装的冻结环境时

沿用 [第八轮环境](round8-reproduction.md)。激活安装了 vLLM 0.12.0 的原虚拟环境。下列检查仅使用 CPU。第三条仅需原本机分词器。

```bash
export CUDA_VISIBLE_DEVICES="" PYTHONPATH=.:tests OMP_NUM_THREADS=1
python -B tests/smoke9.py
python -B tests/integrate9.py
python -B -m rollout_bench.reproduce9 --tokenizer
```

前两条使用真实调度器、合成输出或归档词元，检查六种配置。其步数和版本用于对账，没有推理时间含义。分词校验重建全部 59 份输入。需要从上游重建筛选时另见[题库说明](../data/round9/README.md)。

本轮模型调用已经停止。历史锁、旧抽签和失败收据不应删除。启动器用于审阅部署逻辑，不是复核入口。仅有客观外因且符合原锁中断规则才允许按原位整组重开。本次不满足。复核不会对结果不良、设备标记或不明异常重试。

## 三　从原始证据追到结论

|想核对的内容|输入与程序|输出|
|---|---|---|
|矩阵、位置、身份和采样|[冻结](../experiments/round9/frozen/lock.json)、[矩阵](../rollout_bench/matrix9.py)、[工作量](../experiments/round9/frozen/work.json)|[开发与反馈预排](../experiments/round9/analysis/order.csv)、[模板](../experiments/round9/analysis/templates.csv)|
|原系统决策|[旧窗](../experiments/round8/)、[客户端](../rollout_bench/client9.py)|[每个决定](../experiments/round9/offline/client/states.json.gz)、[次序](../experiments/round9/offline/client/windows.csv)|
|物理队列与影子|[原始档案入口](../rollout_bench/replay9_r8.py)、[队列](../rollout_bench/replay9_pool.py)、[证据链](../rollout_bench/replay9.py)、[下界](../rollout_bench/replay9_bounds.py)|[影子摘要](../experiments/round9/offline/recovery/summary.json)、[逐窗证明](../experiments/round9/offline/recovery/proof.jsonl.gz)|
|实际运行|[启动器](../rollout_bench/study9.py)、[服务](../rollout_bench/engine9.py)、[首服务](../experiments/round9/cal-00/attempt-000/)、[中止服务](../experiments/round9/cal-01/attempt-000/)|[参照](../experiments/round9/analysis/calibration.csv)、[现场判定](../experiments/round9/gates/cal.json)|
|原判据与补充核查|[计数和统计](../rollout_bench/stats9.py)、[复核](../rollout_bench/audit9.py)、[中止后说明](../rollout_bench/incident9.py)|[阶段状态](../experiments/round9/status.md)、[拒绝情形](../experiments/round9/analysis/observer-diagnostic.json)|
|离线展示|[派生表](../rollout_bench/exhibit9.py)、[页面生成器](../rollout_bench/page9.py)|[逐对差](../experiments/round9/analysis/paired.csv)、[逐身份差](../experiments/round9/analysis/by-identity.csv)|

所有时间按同机单调时钟测量，UTC 用于跨文件对齐。steps 内 probe9.events 给出同一步内顺序。新版本按盐重新编号，不跨盐合并。原始日志、命令输出和本机故障缓存不进入交付，故障文件只发布存在性、字节数及摘要。没有落盘的首次进程查询不能由核验程序恢复。用于封存的 SHA-256 证明当前文件与给定清单一致，不单独证明时间先后。
