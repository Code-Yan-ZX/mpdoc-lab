# mpdoc-lab

Private research workspace for multi-page document VQA.

- Latest attribution test (2026-10-22): [既有页摘要交换小试](research/reports/T023_report.md). Same candidates/code/budget, full selection→QA: local48/80 vs official47/80, 7 wins/6 losses, p=1.00, CI[−7.5,+10.0]pp. Summary-source advantage remains unconfirmed; fixed baselines preserved, no new methods attempted.
- Source and diagnostic audit: [SDP来源与72题事实诊断](research/reports/T022_report.md).

- Current experiment review (2026-10-22): [实验结果与当前结论](research/reports/EXPERIMENT_REVIEW.md). Standing judge: **gpt-6-luna**.
- Quick validation (2026-10-16): [真实轮次、补证据与停止诊断](research/reports/T016_report.md).
- Executor protocol: [CLAUDE.md](CLAUDE.md)
- Task queue: [research/STATUS.md](research/STATUS.md)
- Legacy pipeline code (SimpleDoc-based) lives in `agent/ pipeline/ modules/ prompts/ preprocess/ server/ evaluation/ utils/ aamr/`.
