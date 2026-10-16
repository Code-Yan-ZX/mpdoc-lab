# T013 Report — Within-page region ablation: mask irrelevant / crop-zoom (user-directed 2026-10-14)

> **2026-10-16 audit: INVALID REGION ABLATION.** Execution completed, but all 473 P1 rows
> have `n_relevant=0, n_masked=0`; all 473 P2 rows have `n_relevant=0, crop_bbox=null,
> upscale=1.0`. The runner therefore supplied the unchanged full page in every treatment.
> The 79.28/78.86/79.70% scores measure repeated full-page inference, not masking/cropping.
> **Withdraw the no-region-benefit and do-not-build-localizer conclusions below.**
> Original records are preserved for audit. Recount with `python3 scripts/summarize_experiments.py`;
> see [current review](EXPERIMENT_REVIEW.md) and [intervention counts](../results/experiment_review/metrics.json).

- Status: DONE
- Runner: `src/t013/run_t013.py`; population = answerable single-GT-evidence-page questions
  (n=478; 473 judged), all with T009 MinerU parses.
- Reader: same simplified direct QA prompt + T=0.1 as T011/T012 comparanda, dpi-150,
  Qwen3.5-9B, judge gpt-6-luna.
- Layout: MinerU blocks (median 7 blocks/page; types text/title/image/table/list).
  Block relevance via ONE text-only Qwen call per question scoring text blocks
  (T=0, batch listing); **visual blocks (image/table) always kept** — documented
  interpretation: masking charts could destroy figure evidence; text noise is the
  dominant candidate interference.

## RESULTS (gpt-6-luna, paired n=473)

| arm | presentation | acc |
|---|---|---|
| P0 | full page | 79.28 |
| P1 | irrelevant text blocks grey-masked | 78.86 |
| P2 | relevant-block union cropped + upscaled ≥2× | 79.70 |

Paired deltas: P1−P0 = −0.42 [−5.5,+4.7] p=0.85; P2−P0 = +0.42 p=0.86; P2−P1 = +0.85 p=0.57.

## ANSWER TO THE DIRECTED QUESTION ("区分页内干扰与看不清")

**都是 NULL。** 在单证据页问题上，遮掉无关文本块（−0.4）和裁剪放大相关区域（+0.4）
都不改变结果——Qwen3.5-9B 在 dpi150 整页输入下，错误既不是"页内其他内容干扰"，
也不是"目标区域看不清"。

## DECISION (per task spec rule)

P1/P2 gains < 1 pp and n.s. ⇒ **不建议投入自动区域定位组件**（region-localization
judge/model）。若未来换更高分辨率或更小 backbone（真正"看不清"的场景）可重测 P2；
按当前 stack，改进预算应投向 T011/T012/T006 共同指认的 NA 拒绝机制。

## DEVIATIONS

1. Visual blocks never masked/removed (see header); P1 全页无相关块时保持整页不遮。
2. P2 放大倍数 = max(2×, 使裁剪框长边=原图长边)，LANCZOS 上采样。
3. 三臂共用同一 reader prompt（直答式），与 T011 的 legacy-agentic prompt 不同——
   三臂内部配对比较有效，但 P0 (79.28) 与 T011-E 单证据页子集 (71.9) 的差异部分来自
   prompt 差异，不作跨任务直接比较。

## FILES

- per-sample: `research/results/T013/{P0,P1,P2}_samples.jsonl`（含 relevant_ids / mask/crop 元数据）
- judge 输出: `research/results/T013/{P0,P1,P2}_eval_gpt6luna.jsonl`
