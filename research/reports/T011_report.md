# T011 Report — Oracle evidence pages vs +random vs +confusable distractors (user-directed 2026-10-14)

> **2026-10-16 correction: the numerical tables and oracle interpretation below are superseded.**
> All 1091 rows, `score == 1`: E/ER/EC = **69.11/64.07/66.82%**; answerable ER−E =
> **−1.65 pp (p=0.304)**, EC−E = **+5.31 pp (p<0.001)**; NA −16.80/−28.69 pp.
> Empty input for most NA questions supplies an answerability cue, so E is not a realistic
> retrieval ceiling. Annotation/budget exceptions also mean not every arm uses the advertised
> number of pages. See [current review](EXPERIMENT_REVIEW.md) and its paired recount.

- Status: DONE
- Runner: `src/t011/run_t011.py`; arms E / ER / EC (spec: `research/tasks/T011_distractor_pages.md`)
- Backbone: Qwen3.5-9B via 3 × vLLM (ports 8000/8001/8002, util 0.55, coexisting with another
  user's training jobs); reader = legacy SimpleDoc+ QA prompt verbatim (`prompts/doc_qa_prompt.txt`,
  T=0.1, top_p=0.001, rep-pen 1.05, dpi-150, image-only — R2 itself ran with empty page_text,
  per T007), single call, empty document_summary.
- Judge: gpt-6-luna, `evaluation/evaluate_responses.py --add_notanswerable` (n=1091).
- Wall time: ~4h for 3×1091 single-QA calls; all GPUs still occupied by the T010–T013 chain.

## RESULTS (gpt-6-luna, paired n=1090)

| arm | pages given | overall | answerable (n=846) | NA (n=244) |
|---|---|---|---|---|
| E | GT evidence only (≤9; NA→0 pages) | **69.17** | 64.54 | **85.25** |
| ER | E + random fill to 9 | 64.22 | 62.88 | 68.85 |
| EC | E + top-ranked ColQwen non-evidence fill to 9 | 66.79 | **69.74** | 56.56 |

Paired deltas (points, bootstrap 95% CI, McNemar exact):

| contrast | all | answerable | NA |
|---|---|---|---|
| ER − E | **−4.95 [−8.5,−1.3] p=0.0006** | −0.24 [−5.7,+2.9] n.s. | **−16.4 [−23.6,−8.6] p<1e-4** |
| EC − E | −2.38 [−5.7,+1.5] n.s. | **+5.20 [+1.4,+9.9] p=0.0007** | **−28.7 [−35.7,−21.3] p<1e-4** |

By GT evidence-page count: 1-page questions (n=477): E 71.9 / ER 72.5 / EC **76.9**;
2-page (n=247): 59.9 / 55.9 / 64.4; 3+-page (n=113): 48.7 / **38.9** / 51.3;
NA (n=253): 82.2 / 68.0 / **56.9**.

## ANSWER TO THE DIRECTED QUESTION ("多几页到底会不会明显伤害回答")

1. **可答题：不多几页不会伤害。** 随机无关页在 answerable 上影响为 0（−0.24, n.s.）；
   检索来的"易混淆"页反而 **+5.20 (p=0.0007)** —— 它们语义相关，经常携带回答所需的
   邻近信息（单证据页问题上最明显 71.9→76.9）。"多几页稀释注意力"在可答题上没有被
   观察到；3+ 证据页子集上随机页才有可见稀释（−9.8）。
2. **不可答题：干扰页是主要伤害源。** NA 正确率 E 85.3 → ER 68.9 → EC 56.6。
   页面越"像有答案"，模型越倾向于编造——易混淆页比随机页伤害大一倍。
3. **对系统的含义**：真实 SimpleDoc+ 的 QA 上下文 ≈ EC 型组成（EC 的填充页有 28.8%
   与 A0 实际选页重合，即真实管线每 9 页带 ~2.6 页此类干扰）。因此其 56.15 的 NA 分数
   里有可观的"干扰页幻觉税"；**收紧 NA 场景的输入（更少/更不相关的页、或显式
   "证据不足即拒绝"机制）比担心可答题被稀释更有价值**。T006 的证据充足性跟踪正是
   作用于这个环节（+11.5 NA）。

## DEVIATIONS

1. Reader 是"单次 QA"而非 legacy 的 3-iter agent 循环（oracle 实验中 query_update 无意义）；
   prompt/采样参数与 legacy 完全一致。
2. ER/EC 对 NA 题分别填 9 随机页 / 9 检索页（任务规格已定义）。
3. 随机页种子 42，按 (doc_id,question) 哈希逐题确定性采样；页面列表全部落盘可复现。

## FILES

- per-sample: `research/results/T011/{E,ER,EC}_samples.jsonl`（含每题页面清单）
- judge 输出: `{E,ER,EC}_eval_gpt6luna.jsonl`; metrics 复算命令:
  `python src/t011/analyze_t011.py`（bootstrap CI/McNemar 用 `src/t011/paired_stats.py`）
- 统计口径: 全 1091 题，judge `--add_notanswerable`；"多页对比"配对在同一题集上。
