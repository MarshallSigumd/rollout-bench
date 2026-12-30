# 第九轮未使用的独立确认题

[来源版本](https://github.com/openai/grade-school-math/tree/3101c7d5072418e28b9008a6636bde82a006892c)与[许可](../round3/LICENSE.gsm8k)沿用此前 GSM8K 输入。上游测试文件由 [fetch_gsm8k.py](../round3/fetch_gsm8k.py) 中的 SHA-256 固定。按行保留原文问题、精确计算器校验的中间结果、末行参考值和源行号。

[选择程序](../../rollout_bench/matrix9.py)先验证虚构输入。从 1 计的 1–400 行保留不用，排除历史开发、旧封题、训练示例和重复题干。候选需符合原算式、参考值、上下文和共享几何，从第 401 行顺取至 487 行，23 行因模板或计算器条件未入选，取 64 道，4 道一组。[逐行记录](../../experiments/round9/frozen/selection.json)和[分词合约](../../experiments/round9/frozen/work.json)已锁。没有按模型输出筛选，未生成确认输出。

默认复核从本目录读取，不需联网或加载模型。若需复建筛选步骤，在装好原分词器的 Linux 环境从上述固定修订取得 grade_school_math/data/test.jsonl 的原始字节，放在工作区 results/r9-local/source.jsonl。运行 `CUDA_VISIBLE_DEVICES="" python -B -m rollout_bench.matrix9`。程序校验原文件摘要、按相同顺序和词元几何重新选择，并与既有数据逐字节比较。
