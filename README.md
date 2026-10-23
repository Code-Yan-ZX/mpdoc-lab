# mpdoc-lab

Private research workspace for multi-page document VQA.

- **Full attribution running (T029):** [双卡全1091题受控归因协议](research/protocols/T029_full_attribution.md). The independent R2 segment tests the same1,091 identities,29 existing-component arms and48 repeat cases (31,831 logical units) against both SD and DocMemo. The interrupted first segment remains excluded from method effects with its real costs retained. Historical628/664/644 scores stay fixed; new methods remain paused.

  Current snapshot (2026-10-23 15:30 UTC): generation30,633/31,831, valid scores30,541. Both GPU1/2 continue generation at4 workers per card. [Explicit stage03](research/protocols/T029_explicit_judge_stages.md) resolved its one registered transport failure with exactly one unchanged-payload request9242 (226tokens); byte/source checks and lossless evidence restoration passed before ordinary four-worker judging was separately launched (PID1361013). The [effective-view pointer](research/results/T029_r2/judge_effective_view.json) binds stage03. All prior valid labels remain intact; there are no new ordinary unknowns in this snapshot. Case0095 retains17 valid labels,12 nulls and4 planned first-time r3 judgments for the final full-denominator completion stage. No aggregate accuracy or module effects have been computed.

  All7 manual extra requests and the excluded parent remain in cost;9 failed requests have unreported usage, while the unusable HTTP-success5226 has known1,085tokens. The conservative judging bound is30,780 R2/31,060 including the parent, below unchanged hard caps31,720/32,000. Scientific sources, prompts, seeds and generation limits stay frozen. [Recovery history](research/protocols/T029_interruption_recovery.md), [transport recovery](research/protocols/T029_judge_transport_recovery.md), [pending-case continuation](research/protocols/T029_pending_one_case_judging.md) and [truncation recovery](research/protocols/T029_pending_truncated_judge_recovery.md) preserve all original failure evidence.

  An [identification-bounds appendix](research/protocols/T029_held_case_identification_bounds.md) was preregistered before aggregate results. It remains inactive unless the allowed final0095 recovery fails after full generation; every case and real null would remain, and incomplete judging would be reported separately from the original all-valid completion gate.

- **Latest SD-change attribution:** [T028：36病例完整因子实测](research/reports/T028_report.md). In the fixed diagnostic cohort, SD-condition14/36 → summary-resource-only25/36 → summary+candidate26/36. Summary replacement gains11–13 cases in every candidate/cap background; candidate gains0–1 remain unconfirmed. Adding the 9-page cap to the local resources leaves26/36. This identifies the existing summary-production resource bundle as the main pilot signal, not summary length or an isolated PDF-text/thinking setting. The selected pilot does not apportion the old full-benchmark net36. All320 logical results resolved under the gpt-6-luna scoring contract; fixed results preserved, GPU2 released, no new method tested.

- Source/module reference: [SDP方法定义卡](research/methods/SDP.md) and [T027：明确底座与新增模块边界](research/reports/T027_report.md). The backbone uses ColQwen candidates, SimpleDoc summary navigation and multimodal QA, plus DocMemo-produced static summaries. The post-reading filtering interface remains design-only and paused under the latest user directive; T028 is the current attribution result.

- Latest control-design audit (2026-10-22): [T026：全量净36题与局部对照的识别边界](research/reports/T026_report.md). The original 80-question pilot is tied 48/48; all net +36 lies outside it. Only 25 candidate sets changed, the summary×candidate factorial lacks a fourth common-condition cell, and the repeated common cell has five score flips. No extra retries occurred in the 224 discordant traces. Zero new inference/judge/encoder/GPU calls; fixed results preserved.
- **Current SDP working entry:** `python3 pipeline/run_sdp_working.py --describe`. It retains the T021 SDP procedure and disables the page cap (`max_pages=0`) and extra agent retries (`max_call_retries=1`). T028 evaluates its resource/cap combination only on36 selected diagnostic cases under a common execution bridge (26/36); no new full-benchmark score is assigned. Old entrypoints and fixed full results remain historical references.

- Latest fixed-trace audit (2026-10-22): [130赢/94输全部224题逐题归因](research/reports/T025_report.md). Net +36: completion +17, selection +13, reading +7, use −2, true-NA scope 0, unresolved +1. Existing SD-reproduction summaries contain literal placeholders (271 pages); specific summary→selection→completion paths verified. Component causal gains remain unconfirmed. [Per-case table](research/results/T025/case_paths.csv); zero new model/judge/GPU calls, fixed baselines preserved.

- Previous attribution test (2026-10-22): [缓存与官方在线候选交换小试](research/reports/T024_report.md). Same summaries/code/budget, full selection→QA: cached49/80 vs online49/80, 4 wins/4 losses, p=1.00, CI[−7.5,+7.5]pp. Candidate-source advantage remains unconfirmed; fixed baselines preserved, no new methods attempted.
- Previous [页摘要交换小试](research/reports/T023_report.md): local48/80 vs official47/80; summary-source advantage remains unconfirmed.
- Source and diagnostic audit: [SDP来源与72题事实诊断](research/reports/T022_report.md).

- Current experiment review (2026-10-22): [实验结果与当前结论](research/reports/EXPERIMENT_REVIEW.md). Standing judge: **gpt-6-luna**.
- Quick validation (2026-10-16): [真实轮次、补证据与停止诊断](research/reports/T016_report.md).
- Executor protocol: [CLAUDE.md](CLAUDE.md)
- Task queue: [research/STATUS.md](research/STATUS.md)
- Legacy pipeline code (SimpleDoc-based) lives in `agent/ pipeline/ modules/ prompts/ preprocess/ server/ evaluation/ utils/ aamr/`.
