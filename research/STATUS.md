# STATUS

**Current interpretation (2026-10-19): [实验结果与当前结论](reports/EXPERIMENT_REVIEW.md).**
Standing judge: **gpt-6-luna**. Historical scores below retain their labelled judges.
DONE records execution completion, not validation of a method claim; T012 needs a mapping fix
and T013's region intervention did not execute. Recount: `python3 scripts/summarize_experiments.py`.

State values: `READY` (brain released it) · `RUNNING` · `DONE` · `BLOCKED` · `HOLD` (not released yet).
The executor only changes the `state`, `gpus`, and `note` columns.
If a task has an `*_AMENDMENT_brain.md` file, it overrides the original spec where they conflict.

| id | title | depends_on | state | gpus | note |
|---|---|---|---|---|---|
| T020 | SDP跨页证据补全60题开发诊断（user-directed） | T019 | RUNNING | 1（预定空闲卡） | 元数据冻结24多页+16单页可答/20NA；先代理原PDF oracle与fresh A/R/O，门过才做Q/G/C；900生成/500裁判/单卡4h硬限，不扩样。 |
| T019 | QA thinking/输出预算/抽取执行契约（user-directed） | T018 | DONE | - | 固定80题原抽取A/B/C/D=53/48/50/48；主D−C−2.50pp CI[−9.52,4.23]，D−B0 [−6.76,7.14]，未确认增益。C→D完整终答32→71，length48→3；抽取/NA信用问题已定位，同raw修正另列。346生成/373裁判/84.47min单卡服务已释放，历史及7未提交文件保留；不开发方法或解释历史优势。见T019_report.md。 |
| T018 | 统一gpt-6-luna确认legacy优势，条件性归因（user-directed） | T017 | DONE | - | legacy/官方/DocMemo=693/646/679；主差+4.31pp CI[1.82,6.84]，145/98、p=.00309。P1 parser80题+5.00pp CI[−4.76,14.93]；P2图片顺序80题−2.50pp CI[−8.75,3.53]，均未确认，按两因素停止。20+4原PDF病例；裁判2476/生成326（含4旧取消）/自建服务77.13min，最多同时1卡，已释放；旧数据及未提交工作保留。见T018_report.md。 |
| T017 | Legacy 首轮上的问题约束驱动证据补全（user-directed） | T016 | DONE | - | gpt-6-luna固定原240题：A/B/C=60.83/61.67/60.83%；C−B −0.83pp，95%CI[−2.92,1.25]，p=.6875；质量过、效果门未过，不扩1091。480真实轨迹、720完整判分、10题原PDF病例、9轨迹归档+480journal恢复及独立终审完成；自建GPU0服务/进程组/端口已释放。见T017_report.md |
| T000 | Environment inventory & migration | - | DONE | - | inventory in ENV.md; smoke-repro step voided by brain decision (rebuild baseline from scratch → T001) |
| T001 | Baseline rebuild → **reduced scope, see T001_AMENDMENT_brain.md** | - | DONE | - | models (sha256-verified), data v1+V2, embeddings 135/135, Qwen3.5-9B vLLM serving check PASS; see T001_report.md |
| T002 | Reproduce DocMemo + SimpleDoc (Qwen3.5-9B, MMLongBench) | T001 | DONE | 0 (server GPU0) | Historical gpt-5.6-luna R1/R2/R3=63.98/64.16/63.61; GPT-4.1 R1 corrected=70.21. Current gpt-6-luna legacy R2=63.43 (692/1091); R1 not rejudged. See EXPERIMENT_REVIEW.md |
| T003 | Official SimpleDoc reproduction (user-directed) | - | DONE | 0,1 | GPT-4.1 official raw 71.04→corrected 69.75 (761/1091), DocMemo corrected 70.21, legacy 74.34. Official not rejudged with gpt-6-luna; historical ranking only |
| T004 | Attribute legacy SimpleDoc+ advantage (user-directed) | - | DONE | - | Observational attribution only: retry/summary gain estimates withdrawn as causal claims. T010 does not isolate summaries; historical advantage remains unexplained |
| T005 | Contrastive page summaries vs normal short summaries (user-directed 2026-10-11) | T002 | DONE | 0 | Recount deepseek-flash: baseline 60.95 vs contrastive 59.12 (1091 each), p=0.177; no improvement detected; do not infer all summary changes ineffective |
| T006 | Evidence-sufficiency tracking pilot (user-directed 2026-10-11) | T002 | DONE | 2 | Historical deepseek-flash gain confounded by extra calls/consolidation; T014 gpt-6-luna rejudge604: 57.78 vs54.80, +2.98pp p=.127 n.s.; no stable controller gain established |
| T007 | Summary swap/remove diagnostic (user-directed 2026-10-11) | T002 | DONE | 1 | NULL RESULT: doc-summary swap/remove has no effect on QA acc (all deltas n.s.); control-vs-original agreement 89.7%; see T007_report.md |
| T008 | Reproduce MoLoRAG (user-directed 2026-10-12): base/MoLoRAG/MoLoRAG* retrieval + Qwen3.5-9B, full MMLongBench 1091; standing judge → gpt-6-luna (validated: 9/9 probes, 95.5% agreement) | - | DONE | 0,1,2 | Actual eval 1090 rows (duplicate-question merge): MoLoRAG* 39.91, base 38.35, MoLoRAG 35.60 (gpt-6-luna). QA budgets differ from legacy; GPUs freed |
| T009 | Reproduce DocLens (user-directed 2026-10-12): official code dwzhu-pku/DocLens @1d7e6e64; Qwen3.5-9B + 1091 MMLongBench + gpt-6-luna, same config as SimpleDoc+ | - | DONE | - | **PARTIAL: shard1 subset only (410/1091) per user directive 2026-10-14 — subset acc 68.05 (gpt-6-luna); nav precision 54.0/paper 55.1, recall 78.6/paper 97.3; 4 upstream bugs patched; GPUs freed**; see T009_report.md |
| T010 | SimpleDoc+ ablation retry ON/OFF × page-cap ON/OFF (user-directed 2026-10-14); attribution of existing gains, summaries fixed | - | DONE | 0,1,2 | Recount 1091: A0/A1/A2/A3=63.43/62.51/62.60/64.07. Retry/cap no stable gain detected; no causal conclusion about summary density |
| T011 | Oracle evidence pages vs +random vs +confusable distractors (user-directed 2026-10-14); "多几页是否伤害回答" | - | DONE | 0,1,2 | Recount 1091: E/ER/EC=69.11/64.07/66.82. Answerable ER -1.65 n.s., EC +5.31; NA -16.80/-28.69. E often gives NA empty input, not a realistic oracle ceiling |
| T012 | SLEUTH (arXiv 2511.22850) same-config repro + same-candidates control (user-directed 2026-10-14) | T011 | DONE | 0,1,2 | **Implementation audit: page/image ordering mismatch; method conclusions suspended.** Raw B/S0/S1=62.88/62.51/62.20 (n=1091/1091/1090); repair and rerun needed |
| T013 | Within-page region ablation: mask irrelevant / crop-zoom (user-directed 2026-10-14) | T011 | DONE | 0,1,2 | **INVALID region ablation: all 473 P1/P2 rows used full-page fallback (0 masks, 0 crops, no upscale).** Withdraw no-benefit/no-localizer conclusion; see T013_report.md |
| T014 | Rejudge T006 and isolate recorded final-answer consolidation (user-directed 2026-10-16) | T006 | DONE | - | gpt-6-luna pilot604: R2 54.80 / full57.78 / no-consolidation55.79; full−R2 +2.98pp p=.127 n.s.; consolidation NA+24/A−12 on fixed traces. 9/9 probes, zero unresolved judge errors; see T014_report.md |
| T015 | Operator-conditioned evidence coverage vs fixed/generic/claim controls (user-directed 2026-10-16) | - | DONE | - | gpt-6-luna same240 six arms F0/F1/O0/O1/G1/C1=59.17/58.33/63.75/62.50/60.83/61.25; O1−G1 +1.67pp p=.388. Performance and format-quality gates failed, no full expansion; full PDF/identity/prefix audit passed, zero unresolved judge errors, own GPU0 server stopped. See T015_report.md |
| T016 | Quick audit of complete iterations, incremental evidence and stopping (user-directed 2026-10-16) | T015 | DONE | - | R2 logs1091: 2 retrievals/1 QA, repeated pages and unused query feedback; local DocMemo also lacks a second QA at max_round3. Reused240 traces + fixed80 prefix rejudge, 96 novel judgments, no GPU. Extra reading signal but no stable operator advantage; explicit-cycle runner and optional full-summary pool added, stub integration only, real5/8-cycle quality untested. See T016_report.md |
