# mpdoc-lab

Private research workspace for multi-page document VQA.

- **Full attribution running (T029):** [双卡全1091题受控归因协议](research/protocols/T029_full_attribution.md), [外部停服后的完整恢复](research/protocols/T029_interruption_recovery.md). The first segment was interrupted by SIGTERM and is preserved with1007 outputs/928 labels, excluded from method effects. The isolated T029_r2 segment reruns the same1091 identities/29 existing-component arms/48 repeat cases with unchanged methods and remaining cumulative budgets. This tests SDP against both SD and DocMemo without assuming either historical difference must reproduce. The old628/664/644 scores remain fixed; no new method is being developed.

  R2 judging stopped on two no-response transport timeouts (11 logical labels). The original10806 resolved labels and11 nulls remain sealed. [Explicit transport recovery](research/protocols/T029_judge_transport_recovery.md) completed exactly two same-payload calls in a separate effective scoring view; both replies were valid and all11 nulls resolved. Root and independent checks preserved all10806 valid rows and348 locked fact rows byte-for-byte. Both failed attempts and unknown usage remain in cost; client waiting is600s with SDK retries0. Generation continues. Three later HTTP400 errors left12 nulls. The first of three registered diagnostic attempts again returned400 with explicit `content_filter`; the other two were not sent. Both scoring views remain sealed. [Pending-case continuation](research/protocols/T029_pending_one_case_judging.md) preserves all1091 cases and12 nulls while ordinary judging of the other1090 resumes after independent preflight; the33 planned units for0095 remain in the final denominator. Full results remain pending.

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
