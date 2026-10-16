# T012 Report — SLEUTH same-config reproduction + same-candidates control (user-directed 2026-10-14)

> **2026-10-16 implementation audit: method conclusions below are suspended.**
> `run_t012.py` pairs ranked candidate IDs with images returned in a different order by
> `run_t011.render_pages`, then rebuilds a sorted page mapping for final QA; screening and
> final evidence can therefore refer to different images. Raw rates with `score == 1` are
> **B 686/1091=62.88%, S0 682/1091=62.51%, S1 678/1090=62.20%**.
> The old 1077-row subset also discarded recovered rows; one duplicated question has a GT
> collision. This is exploratory implementation evidence, not a clean negative reproduction.
> See [current review](EXPERIMENT_REVIEW.md); repair and rerun before method claims.

- Status: DONE
- Paper: SLEUTH, arXiv 2511.22850 (Fudan, CVPR26 poster). No official code — reimplemented
  per paper §3 + Appendix F. Prompts verbatim (extracted from arXiv HTML to
  `src/t012/prompts/`, archived at `$ARTIFACT_ROOT/sleuth/`).
- Runner: `src/t012/run_t012.py`. Backbone Qwen3.5-9B (3×vLLM, T=0.1 per paper §4.1),
  dpi-150 pages (same render cache as T011), judge gpt-6-luna `--add_notanswerable`.
- Population note: S1 judged on 1090/1091 (13 rows errored on first pass due to a
  candidate-pages-exceed-PDF bug, fixed `T012 PATCH`, retried; 1 sample absent from the
  judge merge — see ANOMALIES).

## ARMS

| arm | candidates | agents |
|---|---|---|
| B | ColQwen top-5 (same pool as SLEUTH's ColPali role) | none (direct read) |
| S0 | ColQwen top-5 | full SLEUTH (Clue Discovery ∥ Page Screening → Difficulty → Core Decision) |
| S1 | SimpleDoc+ A0's actual QA pages (`full_R2_results.json.relevant_pages`, ≤9) | full SLEUTH |

## RESULTS (gpt-6-luna, paired n=1077)

| arm | overall | answerable (n=833) | NA (n=244) |
|---|---|---|---|
| B (top-5 direct) | **62.77** | **63.15** | 61.48 |
| S0 (SLEUTH, top-5) | 62.21 | 58.10 | **76.23** |
| S1 (SLEUTH, SD+ pages) | 62.40 | 59.42 | 72.54 |

Paired deltas (points, bootstrap 95% CI, McNemar): S0−B = −0.56 [−4.7,+3.4] p=0.69;
S1−B = −0.37 p=0.85; S1−S0 = +0.19 p=0.95 — **none significant**.
Decomposition of S0−B: **answerable −5.05, NA +14.75**.

## ANSWER TO THE DIRECTED QUESTION ("收益来自检索，还是证据提取和输入组织")

1. **在我们配置下，SLEUTH 的 4-agent 机制净贡献 ≈ 0（−0.56, n.s.）**，且换候选集无效
   （S1≈S0）：收益既不来自检索（B 已经 62.8），也不来自它的证据提取/输入组织。
   论文的 +6.01（52.77 vs Base 46.76，Qwen3-VL-8B，rule-based judge）是在一个弱得多的
   Base 上拿到的——reader 越强，该框架的可赚空间越小。
2. **它真正可迁移的是"保守拒绝"**：Page-Screening 过滤 + "No answers found!" 约定把
   NA 从 61.5 抬到 76.2（+14.7），代价是 answerable −5.1。这是与 T011（干扰页伤害全在
   NA）和 T006（证据充足性跟踪 +11.5 NA）完全一致的第三个独立证据：
   **NA 鲁棒性是当前管线的最大可改进面，且"更保守"是有效手段**。
3. 成本：SLEUTH ≈ 12 次模型调用/题 vs B 的 1 次（约 20× token 开销）换 0 净分——
   在我们的 stack 里没有部署价值。

## DEVIATIONS

1. Reimplementation (无官方代码)；Appendix F prompt 逐字使用。
2. Retention rule（论文隐含）：Page-Screening 判 Irrelevant 则丢页；纯文本页（输出
   "none"）仅在 Clue Discovery 报 has_relevant_evidence=true 时保留。
3. Retriever 用我们的 ColQwen top-5 而非 ColPali-v1.3（"同口径"= 与本实验室其它
   实验一致的候选池）；S1 用 A0 实际 QA 页面作为第二个候选集对照。
4. Difficulty Assessment 的输出 d∈{0,1} 仅作为 instruction 文本传给 Core Decision
   （我们只有一个 backbone，不切换 Thinking/Instruct 模型——论文的 Φ 切换在本地不可用）。

## ANOMALIES

1. 13/1091 S1 样本首跑 IndexError（候选页号超出 PDF 实际页数时 render 少给图），
   修复后重跑成功；最终 merge 1090/1091（1 个样本在两次 merge 间缺失，judged 62.29%
   on 1090）。
2. S0 的 'No answers found' 计数为 0：runner 将其规范化为 "Not answerable" 后进入 judge。

## FILES

- per-sample: `research/results/T012/{B}_samples.jsonl`, `{S0,S1}_shard{0,1,2}_samples.jsonl`
  （含完整 clue/screening/difficulty 中间产物）
- judge 输出: `research/results/T012/{B,S0,S1}_eval_gpt6luna.jsonl`
- prompts: `src/t012/prompts/`（Appendix F 逐字）
