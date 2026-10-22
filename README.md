# mpdoc-lab

Private research workspace for multi-page document VQA.

- Latest fixed-trace audit (2026-10-22): [130赢/94输全部224题逐题归因](research/reports/T025_report.md). Net +36: completion +17, selection +13, reading +7, use −2, true-NA scope 0, unresolved +1. Existing SD-reproduction summaries contain literal placeholders (271 pages); specific summary→selection→completion paths verified. Component causal gains remain unconfirmed. [Per-case table](research/results/T025/case_paths.csv); zero new model/judge/GPU calls, fixed baselines preserved.

- Previous attribution test (2026-10-22): [缓存与官方在线候选交换小试](research/reports/T024_report.md). Same summaries/code/budget, full selection→QA: cached49/80 vs online49/80, 4 wins/4 losses, p=1.00, CI[−7.5,+7.5]pp. Candidate-source advantage remains unconfirmed; fixed baselines preserved, no new methods attempted.
- Previous [页摘要交换小试](research/reports/T023_report.md): local48/80 vs official47/80; summary-source advantage remains unconfirmed.
- Source and diagnostic audit: [SDP来源与72题事实诊断](research/reports/T022_report.md).

- Current experiment review (2026-10-22): [实验结果与当前结论](research/reports/EXPERIMENT_REVIEW.md). Standing judge: **gpt-6-luna**.
- Quick validation (2026-10-16): [真实轮次、补证据与停止诊断](research/reports/T016_report.md).
- Executor protocol: [CLAUDE.md](CLAUDE.md)
- Task queue: [research/STATUS.md](research/STATUS.md)
- Legacy pipeline code (SimpleDoc-based) lives in `agent/ pipeline/ modules/ prompts/ preprocess/ server/ evaluation/ utils/ aamr/`.
