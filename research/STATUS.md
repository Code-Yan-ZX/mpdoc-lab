# STATUS

State values: `READY` (brain released it) · `RUNNING` · `DONE` · `BLOCKED` · `HOLD` (not released yet).
The executor only changes the `state`, `gpus`, and `note` columns.
If a task has an `*_AMENDMENT_brain.md` file, it overrides the original spec where they conflict.

| id | title | depends_on | state | gpus | note |
|---|---|---|---|---|---|
| T000 | Environment inventory & migration | - | DONE | - | inventory in ENV.md; smoke-repro step voided by brain decision (rebuild baseline from scratch → T001) |
| T001 | Baseline rebuild → **reduced scope, see T001_AMENDMENT_brain.md** | - | DONE | - | models (sha256-verified), data v1+V2, embeddings 135/135, Qwen3.5-9B vLLM serving check PASS; see T001_report.md |
| T002 | Reproduce DocMemo + SimpleDoc (Qwen3.5-9B, MMLongBench) | T001 | DONE | 0 (server GPU0) | R1 64.0 / R2 64.2 / R3 63.6 (gpt-5.6-luna judge); R1@GPT-4.1=71.1 vs paper 71.3; R1-R2=-0.18±2.59; see T002_report.md |
| T003 | Official SimpleDoc reproduction (user-directed) | - | DONE | 0,1 | official clone @Qwen3.5-9B = 71.0% (GPT-4.1); DocMemo 71.1 → claimed +2.0 advantage absent; legacy SimpleDoc+ 74.3 still best; see T003_report.md |
| T004 | Attribute legacy SimpleDoc+ advantage (user-directed) | - | DONE | - | retries ~+1.7; denser summaries (1229 vs 1773 chars/page) + page cap → GT coverage 83.4 vs 78.9; DocMemo memory contributes ≈0; see T004_report.md |
| T005 | Contrastive page summaries vs normal short summaries (user-directed 2026-10-11) | T002 | DONE | 0 | NULL: selection coverage unchanged (57/57/730), acc 58.7 vs 60.7 (p=0.18); ceiling gap is ranking, not summary content; see T005_report.md |
| T006 | Evidence-sufficiency tracking pilot (user-directed 2026-10-11) | T002 | DONE | 2 | +5.8 overall / +11.5 NA vs R2 (deepseek-flash, paired sign p=0.001/0.0003); multi-evidence n.s.; see T006_report.md |
| T007 | Summary swap/remove diagnostic (user-directed 2026-10-11) | T002 | DONE | 1 | NULL RESULT: doc-summary swap/remove has no effect on QA acc (all deltas n.s.); control-vs-original agreement 89.7%; see T007_report.md |
| T008 | Reproduce MoLoRAG (user-directed 2026-10-12): base/MoLoRAG/MoLoRAG* retrieval + Qwen3.5-9B, full MMLongBench 1091; standing judge → gpt-6-luna (validated: 9/9 probes, 95.5% agreement) | - | DONE | 0,1,2 | MoLoRAG* 39.91 > base 38.35 > MoLoRAG 35.60 (gpt-6-luna); base retrieval == paper (Δ≤0.1pp); MoLoRAG* best on both protocols; training-free MoLoRAG below base (repro negative); GPUs freed |
| T009 | Reproduce DocLens (user-directed 2026-10-12): official code dwzhu-pku/DocLens @1d7e6e64; Qwen3.5-9B + 1091 MMLongBench + gpt-6-luna, same config as SimpleDoc+ | - | DONE | - | **PARTIAL: shard1 subset only (410/1091) per user directive 2026-10-14 — subset acc 68.05 (gpt-6-luna); nav precision 54.0/paper 55.1, recall 78.6/paper 97.3; 4 upstream bugs patched; GPUs freed**; see T009_report.md |
| T010 | SimpleDoc+ ablation retry ON/OFF × page-cap ON/OFF (user-directed 2026-10-14); attribution of existing gains, summaries fixed | - | DONE | 0,1,2 | **NULL: retry +1.0 / cap +0.6, both n.s.; A3 (both off) best at 64.22** — gains come from summary density (T004), not retry/cap; see T010_report.md |
| T011 | Oracle evidence pages vs +random vs +confusable distractors (user-directed 2026-10-14); "多几页是否伤害回答" | - | DONE | 0,1,2 | **E 69.17 / ER 64.22 / EC 66.79 (gpt-6-luna)**: answerable unhurt by extra pages (EC +5.2 p=7e-4), ALL damage on NA (85→69→57); see T011_report.md |
| T012 | SLEUTH (arXiv 2511.22850) same-config repro + same-candidates control (user-directed 2026-10-14) | T011 | DONE | 0,1,2 | **B 62.77 / S0 62.21 / S1 62.40 (all n.s.): agents net ≈0 on identical candidates; BUT NA +14.7 vs answerable −5.1 (conservative-refusal trade); paper gain needs a weak Base; see T012_report.md |
| T013 | Within-page region ablation: mask irrelevant / crop-zoom (user-directed 2026-10-14) | T011 | DONE | 0,1,2 | **NULL: P0 79.28 / P1 78.86 / P2 79.70 (all n.s.)** — neither in-page interference nor illegibility; do NOT build region-localization component; see T013_report.md |
