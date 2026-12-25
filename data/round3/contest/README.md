# MATH 短题改写与独立验算

[题库快照](problems.jsonl) 从 OpenAI 发布的 [PRM800K 中的 MATH 测试划分](https://github.com/openai/prm800k/tree/7ecc794703b2877f63226f2477a49b34f9b25163/prm800k/math_splits) 中选出八个数学问题，覆盖该划分的七个科目。保留原题数学条件和整数答案，重新编写英文提问，去掉排版依赖。仅收录题号、科目、难度、来源行号、改写文本和答案。不收录原解答。

选择短题、无图和整数结果便于一致计分。样本经人工筛选且题面经过改写，不能把结果称为 MATH 或 MATH-500 标准评测分数。[负载生成器](../../../rollout_bench/contest.py) 使用模型原生聊天模板，不添加示范、填充或参考答案。只接受原生长度，题号索引为 0 至 7。按最后一行 `#### 数字` 计分，与其他数学任务一致。

## 出处与许可

- [PRM800K](https://github.com/openai/prm800k/tree/7ecc794703b2877f63226f2477a49b34f9b25163) 对应提交 `7ecc794703b2877f63226f2477a49b34f9b25163`。本目录保留 [OpenAI 的 MIT 许可](LICENSE.prm800k)。
- [MATH 原项目](https://github.com/hendrycks/math/tree/985bdc1696e88e8643f081a0ff4719da39f2ae2a) 对应提交 `985bdc1696e88e8643f081a0ff4719da39f2ae2a`。本目录保留 [Dan Hendrycks 的 MIT 许可](LICENSE.math)。
- [来源文件](https://media.githubusercontent.com/media/openai/prm800k/7ecc794703b2877f63226f2477a49b34f9b25163/prm800k/math_splits/test.jsonl) 含 500 行，446,564 字节。Git LFS 对象 SHA-256 为 `35dc41080a3680858b27fa7e0533d2d547825316fc5dafe5d316f4ccc5a06132`。本地快照以 LF 换行计的 SHA-256 为 `fa7f23a0efeda64f64d5d300223ed574d30701eaae81770f5ce309cc8326acdb`。

## 逐题核对

行号从 1 开始。[验算测试](../../../tests/test_contest.py) 通过以下独立计算核对答案。

| 索引 | 原行号 | 科目 | 验算 | 答案 |
| ---: | ---: | --- | --- | ---: |
| 0 | 4 | 数论 | 枚举 1 至 196 中能整除 196 的数 | 9 |
| 1 | 80 | 初等代数 | 指数函数严格递增，8 乘以 3 的平方等于 72 | 2 |
| 2 | 260 | 中级代数 | 共轭乘积为 25 减 3 | 22 |
| 3 | 441 | 代数 | 次数至多为二的表达式在三个不同点取同一值 | 14 |
| 4 | 349 | 组合计数 | 31 个对象选 28 个等于选 3 个 | 4495 |
| 5 | 193 | 几何 | 等腰三角形底边对半，勾股计算高度 | 30 |
| 6 | 47 | 预备微积分 | 四个根互异，逐次用 z⁴ = −z² − 1 化简，首次余式恒等于 1 的正指数为 6 | 6 |
| 7 | 264 | 几何 | 内外角之和 180°，外角 24°，周角除以外角 | 15 |

在项目根目录运行第一条命令可离线核对。第二条需联网，仅读取固定版本，核对来源哈希、行号元数据与整数答案，并列题面供人工复查。

```shell
python -m unittest discover -s tests -p test_contest.py
python data/round3/contest/verify_source.py
```
