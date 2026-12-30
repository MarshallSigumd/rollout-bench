# 如何复核第十轮

在仓库根目录运行。归档时使用 Windows、CPython 3.13.3 标准库，页面功能另用 Node.js 24.13.0 检查。不需要模型、推理服务、CUDA、网络或设备查询。保留历史文件层级和字节格式。建议直接用 Git 检出，避免文本编辑器批量改换行。

## 1　只读复算

```powershell
python -B -m rollout_bench.reproduce10
python -B -m rollout_bench.reproduce10 --full
```

第一条核 [SHA-256 表](../experiments/round10/sha256.txt)、[交付清单](../experiments/round10/delivery.json)、九份输入与程序锁、已归档的 CPU 夹具、匿名能力摘要及[各阶段未准入收据](../experiments/round10/admission.json)。按身份复算每组代价、按四格核五项差额，重新枚举后续设计，核两张图和交互页。全部带载效果未定义是预期结果。

第二条再从历史归档重建正文所用的 4 份实际路径表、18 份物理回放产物和 4 份事后追查材料，按字节与现有结果比较。所有历史窗口均在内存中处理，不执行抽签、选题、模型推理、首次采集或故障注入。不同平台的浮点库与 gzip 实现若产生字节差异，应定位差异并保留原封存件。不可自动重写摘要。

打开[交互页](../experiments/round10/index.html)，从窗口和对照下拉菜单查看各回访的补算、命中、版本证据和来源文件。页面数据内嵌，图和原始记录用相对链接。浏览器直接打开本地文件即可，建议保留目录。也可单独查看[收益与转移图](../experiments/round10/figures/balance.svg)及[同代次证据图](../experiments/round10/figures/versions.svg)。

## 2　按证据定位

| 命令 | 对应证据 |
|---|---|
| `python -B -m rollout_bench.actual10_refs` | 旧的 80 窗与 3 参照，重查客户端、工作量、时点、进程树及物理版本。单轮参照无回访字段 |
| `python -B -m rollout_bench.factor10 --check` | 原路径、72 个下界证书和 8 个多副本窗。逐版本回放与代价表共 18 份归档 |
| `python -B -m rollout_bench.transfer10` | 已见结果的解释性追查。逐个核同题回访复用的五个版本，17 窗按两种时间设置各记一次 |
| `python -B -m rollout_bench.verify10` | 对表 640 条回访、1,008 个窗内比较、8,064 条身份差、252 个分组和四格边际 |
| `python -B -m rollout_bench.observer10_verify verify` | 按已冻结预期复核 191 份脱敏夹具收据，核缺口和诊断尾段，重建故障及计时表 |
| `python -B -m rollout_bench.idle10` 与 `python -B -m rollout_bench.idle10_guest` | 默认只验两份只读能力摘要，均应显示 not admitted |
| `python -B -m rollout_bench.design10 --check` | 仅核开发、确认、缺失、固定分母、阈值及虚构输入，零正式抽取 |
| `python -B -m rollout_bench.figures10` 与 `python -B -m rollout_bench.page10` | 按衍生表重建 SVG 和离线页面并核字节 |

[基础锁](../experiments/round10/frozen/base.json)列明 266 个输入文件及 83 个原始窗顺序。第八轮只把已见开发与盲对照的测试窗和已知 four 参照计划用于核验。第九轮未完成服务只有旧失败收据，不能还原原始查询。旧的题库文件只作既有输入校验，没有对旧确认题发出请求。实际路径表的成本文件记录首版锁标识，发布前另有[修正锁](../experiments/round10/frozen/actual-v2.json)。[交叉检查](../experiments/round10/crosscheck.json)同时记录两个摘要。

历史实测、同路径开关和简式替换分别保存在 [measured.csv](../experiments/round10/factor/measured.csv)、[shadow.csv](../experiments/round10/factor/shadow.csv)、[substitutions.csv](../experiments/round10/factor/substitutions.csv)。按 window、baseline、variant、identity 查[个人代价](../experiments/round10/factor/by_identity.csv)及[后效](../experiments/round10/factor/witnesses.csv)。事件账本每行一个窗的一种模式，步号及步内位置从 0 计。槽号通过本盐内 aliases 关联，不跨真实窗口对号。

## 3　工程验收与隐私

```powershell
python -B -m unittest discover -s tests -p "test_*10.py"
node tests/round10-view.cjs
```

本轮 55 项测试含虚构输入、受控文件系统和负控，临时夹具目录位于忽略的结果区。Node 检查运行实际页面脚本，遍历 72×14 个组合和 4 个快捷入口，核每行、汇总、零分母和来源链接。浏览器另做版面检查。单元测试不代替受控 CPU 采集或设备正例。

测量机额外运行了 `python -B -m rollout_bench.observer10_verify verify-local` 及 `python -B -m rollout_bench.idle10_guest --private-check`，将本地原始返回、退出记录和首错与公开汇总逐项核对。外部副本不含进程标识、实际设备 UUID 和本机原始诊断。这两条命令仅在原始证据所在机器可用。公开复核能检查已发表事件摘要之间的一致性，不能自行重建未公开的系统原文，也不证明历史全时段独占。两处首版错误和首份设备拒绝详见[执行记录](../experiments/round10/status.md)。
