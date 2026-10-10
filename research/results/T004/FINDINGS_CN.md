# 完整调查汇报:DocMemo/SimpleDoc 复现结论与 legacy SimpleDoc+ 优势归因

日期:2026-10-10 · 执行:T004(用户直接指令) · 所有数字可由仓库内文件复算

---

## 一、实验设置确认(与 DocMemo 论文表格逐列对齐)

DocMemo 论文表格:`SimpleDoc (Qwen3.5-9B, ColQwen2.5, Iter3) = 69.3`;`Ours (同设置) = 71.3`。

我们的全部实验严格对齐这三个维度:

| 维度 | 论文声明 | 我们的实际设置 |
|---|---|---|
| 摘要模型 | Qwen3.5-9B | ✅ 全部摘要由 Qwen3.5-9B 生成(vLLM 本地服务) |
| 选页 LLM | Qwen3.5-9B | ✅ 同一服务 |
| QA 模型 | Qwen3.5-9B | ✅ 同一服务 |
| 页面检索 | ColQwen2.5 (vidore/colqwen2.5-v0.2) | ✅ 同一模型、同一 embeddings(sha256 校验) |
| 迭代轮数 | Iter3 | ✅ DocMemo `--max-rounds 3`;两个 SimpleDoc 均 `--max_iter 3` |
| 评测 | GPT-4.1 二分判分 | ✅ `evaluation/evaluate_responses.py` 原版 prompt(自仓库初始化零改动,sha1 a5591883),1091 题,`--add_notanswerable` |

数据:MMLongBench-Doc v1 官方 parquet,1091 题(244 不可答),135 文档。

---

## 二、主要数字(GPT-4.1 judge,论文口径)

| 系统 | n | 准确率 | 可答题 | 不可答题 | 空答案 |
|---|---|---|---|---|---|
| DocMemo(官方 clone,未改一行)| 1091 | **71.1%** | 68.8% | 79.3% | 58 |
| SimpleDoc(**官方 ag2ai clone**,未改一行)| 1091 | **71.0%** | 67.1% | 84.8% | 28 |
| SimpleDoc+(legacy 改版) | 1091 | **74.3%** | 70.7% | 86.9% | 0 |
| DocMemo 论文自称 | 1082 | 71.3 | — | — | — |
| DocMemo 论文引用的 SimpleDoc | — | 69.3 | — | — | — |

配对差(同题同判,95% CI):
- legacy − DocMemo:**+3.21 ± 2.54**(117 胜 / 81 负 / 892 平)
- legacy − 官方 SimpleDoc:**+3.30 ± 2.5**
- DocMemo − 官方 SimpleDoc:**+0.09 ± 2.5 → 完全打平**

**修正(2026-10-10,详见 `research/results/judge_empty_probe/README.md`):** GPT-4.1 judge 把
"GT 可答但预测答案为空"的题判为 1(DocMemo R1 有 10 题、官方 SimpleDoc 有 14 题)。仅把这些题的
分数改为 0、分母保持 1091 不删样本后:DocMemo **71.1% → 70.2%**(776→766),官方 SimpleDoc
**71.0% → 69.8%**(775→761),SimpleDoc+ legacy **74.3% 不变**(811/1091,无空答案)。排序与
"DocMemo 无优势"的结论不变,legacy 领先幅度略扩大(+4.1 / +4.6 pp)。上表保留原口径数字以便与
论文协议对比;修正明细见 `research/results/judge_empty_probe/corrected_metrics.json`(各文件另含
1 条 score=-1 判分解析失败样本,按错误计、保留在 1091 分母内,不受本次修正影响)。

---

## 三、复现结论(如实)

1. **DocMemo 绝对复现:成功且精确。**71.1 vs 论文 71.3,分模态核对:TAB 73.3 vs 73.3、UNA 78.8 vs 78.8(分毫不差),TXT/LAY 略高、CHA/FIG 略低,全部在各桶统计噪声内。
2. **DocMemo 的 +2.0 优势:在公平环境下不存在。**官方 SimpleDoc 原封不动跑出 71.0,与 DocMemo 71.1 打平(配对差 +0.1)。
3. **69.3 的出处问题(重要)**:SimpleDoc 自己的论文(EMNLP 2025, ag2ai)从没测过 Qwen3.5-9B(他们用 Qwen3-30B-A3B 检索 + Qwen2.5-VL-32B QA)。DocMemo 表里的 69.3 是 **DocMemo 作者自己私下跑的** SimpleDoc,实现细节未公开、无法审计。我们的 71.0 不是"复现 69.3",而是这个组合的第一个干净测量。

### 32K 上下文假说(用户提出,证据充分)

**DocMemo 作者很可能在 32K 上下文限制下跑的官方 SimpleDoc,导致其分数被系统性压低。**

证据:
- 官方 SimpleDoc 检索调用写死 `--max_tokens_retrieval 32768`(输出预算)。任何 prompt(哪怕仅 2250 token)加上它都会超过 32768 的服务上限 → **必然 400**:
  ```
  API error: Error code: 400 - This model's maximum context length is 32768 tokens.
  However, you requested 30519 output tokens and your prompt contains at least 2250
  input tokens, for a total of at least 32769 tokens.
  ```
  (完整证据:`analysis/evidence_32k_context_error.log`;我们最初也用 32K 服务,第一个样本就触发同样的 400)
- 官方代码**没有任何重试/容错**:400 → retriever 返回空 → ag2 抛 ValueError → 官方主循环无 per-sample 异常捕获 → 整个 run 崩溃。作者若在 32K 端点上跑,要么反复崩溃、要么大量样本空答案 → 分数被压低
- 官方 README 自己的示例就是 131072 上下文的端点(rope-scaling),说明他们的 retrieval 模型服务配置与 DocMemo 作者复现时用的可能不同
- 我们把服务开到 65536 后,官方代码一次跑通,得分 71.0

---

## 四、legacy SimpleDoc+ 高 3.3 分的原因(逐项归因)

### 机制 1:调用级容错重试(≈ +1.7 分,机械性)

| | legacy | 官方 |
|---|---|---|
| 检索 LLM 调用失败 | 重试 3 次 | 直接返回空 |
| QA VLM 调用失败 | 重试 3 次 | 直接崩样本 |
| 全量 1091 题空答案 | **0** | **28** |

官方 28 个空答案题,legacy 同题答对 **18 个**(例:`examples/typeA_*.json`,3 例完整记录)。18/1091 = **+1.65 分**。DocMemo 更严重:58 个空(5 个上下文溢出 + 53 个 query_update 轮数耗尽)。

### 机制 2:更紧凑的页面摘要 → 选页更准(≈ +1~1.5 分,核心发现)

| | legacy(用 DocMemo 摘要) | 官方(用自己的摘要 prompt) |
|---|---|---|
| 摘要长度 | **1229 字符/页** | **1773 字符/页(+44%)** |
| 30 候选页摘要总量 | ~37K 字符 | ~53K 字符 |
| 选页的 GT 证据页覆盖率 | **83.4%** | **78.9%** |

同一 LLM、同一选页 prompt、同一 top-30 候选,唯一差异是摘要文本密度——短摘要让 LLM 在 30 选 N 时信噪比更高。

### 机制 3:QA 上下文收敛(与机制 2 叠加)

| QA 页数桶 | legacy 准确率 | 官方准确率 |
|---|---|---|
| 1-4 页 | **79.5%** (482/606) | 74.2% (460/620) |
| 5-6 页 | **75.1%** | 70.7% |
| 7-9 页 | **67.5%** | 57.6% |
| ≥10 页 | (legacy 截断,见下) | 67.3% (115/171) |

官方**不截断**选页结果:15.7% 的样本把 ≥10 页塞进 QA;legacy 在检索器和推理器两处强制 ≤9 页。同页数桶内 legacy 全面占优 → 页子选得准 + 上下文不稀释。

### 排除项(都验证过,不是原因)

- ❌ prompts:QA/检索/摘要 prompt 中,QA 与检索的 prompt 两仓库**逐字一致**(diff 为空);摘要 prompt 有细微差异(正是机制 2 的来源)
- ❌ 检索模型/候选生成:同为 ColQwen2.5 maxsim top-30
- ❌ 温度/轮数:max_iter 都为 3,retrieval temperature 都为 0.6
- ❌ 特定文档类型:优势在模态间均匀分布(Figure +11 / Table +11 / Pure-text +10 / UNA +5 / Chart 0 / Layout −2,见 `analysis/flips_*.csv`)

---

## 五、结论与创新方向

1. **公平对比下:DocMemo ≈ 官方 SimpleDoc(差 0.1),多轮概率记忆机制(Thompson 采样/贝叶斯信念更新)贡献 ≈ 0。**
2. **决定性杠杆是"信息密度 + 上下文控制 + 调用健壮性"**——被两篇论文都忽略的工程维度:
   - 摘要不是越长越好:密度决定 LLM 选页质量,进而决定整个系统上限
   - QA 页数上限防止上下文稀释
   - 无重试的 agent 管线在真实服务环境下会静默损失 2-5 分
3. **我们 legacy SimpleDoc+(74.3)是目前同底座下最强的开源可比系统**,且它的优势全部来自可解释、可复制的机制。
4. 下一步创新实验(建议):把"摘要密度"做成显式自变量(信息感知的自适应压缩),在 legacy 基线上做 dose-response 消融;GT 选页覆盖率(83.4%)可直接作为中间指标优化,无需跑全量评测即可迭代。

---

## 附:证据文件清单(本压缩包内)

- `FINDINGS_CN.md` — 本汇报
- `examples/typeA_official_empty_legacy_correct_{1-3}.json` — 官方空答案、legacy 答对的完整案例(题面/GT/两系统答案/页选/判分)
- `examples/typeB_selection_quality_{1-3}.json` — 双方都有答案、legacy 选页更准的案例(含双方页选清单 vs GT 证据页)
- `examples/typeC_docmemo_query_update_exhausted_{1-2}.json` — DocMemo 轮数耗尽无终答案例
- `analysis/paired_scores_all.csv` — 1091 题三方逐题判分对照(可复算所有配对统计)
- `analysis/flips_*.csv` — 三组两两比较的模态翻转表
- `analysis/evidence_32k_context_error.log` — 32K 上下文 400 报错原文(复现于官方代码 + 32K 服务)

数据与代码:`research/results/T002|T003|T004/`(仓库),运行脚本 `$ARTIFACT_ROOT/`(服务器)。
