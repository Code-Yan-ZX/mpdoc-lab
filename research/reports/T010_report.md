# T010 Report — SimpleDoc+ ablation: retry ON/OFF × 9-page-cap ON/OFF (user-directed 2026-10-14)

> **2026-10-16 correction: the statistics and attribution below are superseded.** Retain
> all 1091 benchmark rows, count only `score == 1`: A0/A1/A2/A3 =
> **63.43/62.51/62.60/64.07%**. Old code merged a conflicting duplicate, counted `-1` as
> correct, and bootstrapped arms independently. Two contrast labels have reversed directions;
> A0−A3 is not an interaction. Correct average retry/cap effects are −0.27/−0.37 pp,
> neither significant. This does **not** establish a causal gain from summary density.
> See [current review](EXPERIMENT_REVIEW.md) and [recount](../results/experiment_review/metrics.json).

- Status: DONE
- Runner: `pipeline/run_simpledoc_chat.py` + `--max_call_retries` flag (T010 PATCH in
  `agent/retriever_agent.py`, `agent/reasoning_agent.py`; default 3 = A0 unchanged)
- Config: identical to T002-R2 (`run_R2.sh`): Qwen3.5-9B, DocMemo summaries, precomputed
  ColQwen top-30 candidates, T=0.6 retrieval / T=0.1 reader, max_iter 3, dpi 150, 1091 questions.
  **Summaries and retrieval held fixed — only the two toggles moved** (per directive).
- Judge: gpt-6-luna, `--add_notanswerable`, paired n=1090.
- Execution: master chain `batch_chain_v2.sh`, 3 shards/arm × 3 vLLM servers (util 0.55,
  coexisting with another user's jobs); A1 6.4h, A2 8h, A3 8h wall (2026-10-14 23:47 → 10-15 22:28).

## RESULTS (gpt-6-luna)

| arm | retry | cap 9 | overall | answerable | NA | empty preds |
|---|---|---|---|---|---|---|
| A0 (=T002-R2) | ✓ | ✓ | 63.39 | 65.48 | 56.15 | 0 |
| A1 | ✗ | ✓ | 62.39 | 64.18 | 56.15 | 2 |
| A2 | ✓ | ✗ | 62.75 | 64.07 | 58.20 | 20 |
| A3 | ✗ | ✗ | **64.22** | **65.60** | **59.43** | 18 |

Paired effects (points, bootstrap 95% CI, McNemar exact) — **none significant**:

| effect | delta | CI | p | w/l |
|---|---|---|---|---|
| retry @cap9 (A0−A1) | +1.01 | [−2.9,+4.7] | 0.44 | 88/77 |
| cap @retry3 (A0−A2) | +0.64 | [−3.4,+4.7] | 0.67 | 104/97 |
| cap @retry1 (A3−A1) | +1.83 | [−2.3,+5.8] | 0.15 | 99/79 |
| retry @cap0 (A3−A2) | +1.47 | [−2.5,+5.2] | 0.26 | 95/79 |
| interaction (A0−A3) | **−0.82** | [−4.6,+3.0] | 0.54 | 80/89 |

## ANSWER TO THE DIRECTED QUESTION ("解释我们已有提升从哪里来")

1. **重试和 9 页帽各自只有 ~+1 点且不显著，两者叠加反而比都不开还低 0.8（n.s.）**。
   T004 在 GPT-4.1 裁判下估的"retries ~+1.7"在 gpt-6-luna 下不成立——这两个工程因素的
   真实贡献在 ±1 点噪声区内。**legacy SimpleDoc+ 相对官方版的 +3.3 优势（GPT-4.1 口径）
   不能主要归因于 retry/页帽**；可复现方向的残余因素是摘要密度（T004，+1–1.5，
   本实验按指令保持不变未重测）。
2. **Retry 的机制 = 修复失败调用，而非知识增益**：关掉 retry 只产生 2 个空答案
   （A0 为 0），整体退化集中在 answerable（−1.3）；NA 完全不动（56.15 = 56.15）。
3. **页帽的代价全在 NA**：关掉页帽（QA 收到最多 30 页）NA 反而升 +2.1/+3.3 ——
   与 T011 的"干扰页在可答题无害、NA 受输入构成影响"完全一致：更多页给"证据不存在"
   提供了更强的否定依据。A3 的 NA 59.43 是四臂最高。
4. **与 ③(T011) 合起来的归因图景**：SimpleDoc+ 的强项不在检索后处理技巧
   （retry/页帽≈噪声），而在 (a) 摘要密度（T004）与 (b) 检索本身已接近 oracle 上限
   （oracle 证据页 69.17 vs 全系统 63.43，差距仅 5.7 且其中 ~5 点来自 NA 场景）。

## DEVIATIONS

1. A1/A2/A3 为新跑（T=0.6 采样），与 A0（既有 R2 预测）比较时含运行间随机性；
   报告的所有 delta 均为配对检验，已把该噪声计入 CI。
2. `--max_pages 0` 关闭页帽沿用代码既有语义（cap 仅在 >0 时生效）；重试开关经
   `--max_call_retries` 实现，默认 3 与 A0 逐字节一致（agent 代码 patch 已标注 T010 PATCH）。

## FILES

- per-arm merged: `research/results/T010/{A1,A2,A3}_results.json`（A0 复用 `T002/full_R2_results.json`）
- judge 输出: `research/results/T010/{A1,A2,A3}_eval_gpt6luna.jsonl`
- 复算: `python src/t010/analyze_t010.py`（统计: `src/t011/paired_stats.py`）
- 分片原始输出与日志: `research/results/T010/{A?}_shard*_results.json`, `logs/`
