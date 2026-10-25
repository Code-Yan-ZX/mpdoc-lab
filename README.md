# mpdoc-lab

Private research workspace for multi-page document VQA.

- **T036方向选择完成（2026-10-25，尚未运行新实验）：** 首选摘要遗漏感知页集合导航，比较原始源信息与摘要以分配原页阅读预算。全量只读清点、近期一手文献边界和另两候选投入产出已评估；提议外部新48题、四臂同资源控制、两个工作日止损。0新QA/裁判/训练，不延续T035旧题调参。[方向报告](research/reports/T036_report.md) · [小试提案](research/protocols/T036_navigation_pilot_proposal.md)。

- **T035完成（2026-10-25）：** 固定32题/32PDF、同Qwen3.5-9B与共同调用/输出/视觉上限的四臂读取筛选全评。A原图16、B局部图15、C源转录17、D自动证据16；旧正确保留14/12/14/13。B/C各仅1项真实读取修复，未过预设救回/保护/机制门，停止本版路线、不训练、不扩量。0071局部裁片截短及题意/执行混杂已披露，不能称通用完美oracle上限。128生成/65裁判、GPU18.52分钟已释放，独立终审通过。[报告](research/reports/T035_report.md) · [配对表](research/results/T035/paired.csv)。

- **T034完成（2026-10-25）：** 组合条件视觉证据绑定无训练原型，开发8/确认48题，三臂168条全评、0未决。确认U/I/J均22/48；J−I为1胜1负净0，PDF簇95%CI[−6.00,+6.12]pp，J−U全平。旧正确24题J保住21，I保住22；原图认证真实绑定修复0，未过效果/保护/机制门，停止本版扩量。共享取证遗漏正确值或错标来源是明确局限。含初版共194次生成、62次裁判（1失败usage未知），GPU累计0.9987h已释放，独立终审通过。[报告](research/reports/T034_report.md) · [代码说明](src/t034/README.md)。

- **T033可行性验证完成（2026-10-25）：** 已实现跨页同源tile重排与独立执行接口，CPU清点及12例原图复核完成；仅1个明确对象路由观察、1个条件线索，未达预登记真实性门，停止于QA之前。0新增QA/裁判/训练/GPU服务，不能作算法无效或收益结论。[报告](research/reports/T033_report.md) · [代码说明](src/t033/README.md)。

- **当前冻结底座（2026-10-25）：SD + DocMemo页摘要。** 用户选定 T029 `s1c0p0`（S1既有摘要、C0旧SD实际候选、P0无页帽），固定观测为 **661/1091，60.59%**；SD导航/QA、Qwen3.5-9B、每阶段一次请求。[冻结合同与资产](research/baselines/README.md) · [机器可读索引](research/baselines/sd_docmemo_summary_v1.json)。[T032关系保持视觉预算分配小试](research/reports/T032_report.md)已完成：开发8/确认80题、四臂352条全评。确认原始整页A46/80、独立分配I41、完整组统一DPI G46、联合分配J40；J对I净−1、对G/A均净−6，未过继续门，停止本版扩量。G的视觉token约降74.5%且正确数点估计持平，尚未证明非劣或端到端提速。GPU累计4.94小时已释放。下文历史“work”及 `run_sdp_working.py` 仍指 S1C1=659，不能混用；本轮不产生新的全1091成绩。

- **Full attribution completed (T029):** [全1091题SD/DocMemo归因报告](research/reports/T029_report.md)。全1091题/29条件及预定重复共31831结果全评、0未决，双GPU释放。同期SD621、仅摘要S661、work659、历史形态657、DocMemo652；work−SD净38(+3.483pp)，97.5%CI[+0.552,+6.476]、Holm.02734通过；主要收益是既有摘要生产资源包S（四背景净35–51），非短摘要单项或新增阅读算法。候选/本地9页帽未确认独立正收益；work−DocMemo仅7、区间跨0、Holm.6866，未确认稳定优势。旧36=38−2+7−7；旧20=7−2+7−(−8)。旧628/664/644不改，新方法继续暂停。

  66,986项独立统计断言与3,020,829项全量终审断言通过；12病例原PDF事实链、全部31831逐题轨迹、全部模块对比和旧新迁移已交付。永久10份大JSONL共40分片由peer和ROOT分别在空目录实复原、SHA/字节/行数匹配。累计生成17,999、裁判10,625，约49.517 GPU小时（双卡各自低于48小时）；缺报usage为17生成/9裁判，未补零。所有服务和请求结清。

  [主协议](research/protocols/T029_full_attribution.md) · [指标](research/results/T029_r2/judging_final/metrics.json) · [独立终审](research/results/T029_r2/judging_final/final_audit.json) · [交付清单](research/results/T029_r2/artifact_manifest.json)。本轮不覆盖固定历史成绩，也不启动新方法。

- **Earlier selected-cohort attribution:** [T028：36病例完整因子实测](research/reports/T028_report.md). In the fixed diagnostic cohort, SD-condition14/36 → summary-resource-only25/36 → summary+candidate26/36. Summary replacement gains11–13 cases in every candidate/cap background; candidate gains0–1 remain unconfirmed. Adding the 9-page cap to the local resources leaves26/36. This identifies the existing summary-production resource bundle as the main pilot signal, not summary length or an isolated PDF-text/thinking setting. The selected pilot does not apportion the old full-benchmark net36. All320 logical results resolved under the gpt-6-luna scoring contract; fixed results preserved, GPU2 released, no new method tested.

- Source/module reference: [SDP方法定义卡](research/methods/SDP.md) and [T027：明确底座与新增模块边界](research/reports/T027_report.md). The backbone uses ColQwen candidates, SimpleDoc summary navigation and multimodal QA, plus DocMemo-produced static summaries. The post-reading filtering interface remains design-only and paused under the latest user directive; The full T029 report supersedes the selected pilot for population attribution.

- Latest control-design audit (2026-10-22): [T026：全量净36题与局部对照的识别边界](research/reports/T026_report.md). The original 80-question pilot is tied 48/48; all net +36 lies outside it. Only 25 candidate sets changed, the summary×candidate factorial lacks a fourth common-condition cell, and the repeated common cell has five score flips. No extra retries occurred in the 224 discordant traces. Zero new inference/judge/encoder/GPU calls; fixed results preserved.
- **Current SDP working entry:** `python3 pipeline/run_sdp_working.py --describe`. It retains the T021 SDP procedure and disables the page cap (`max_pages=0`) and extra agent retries (`max_call_retries=1`). The preregistered T029 full1091 control measures this combination at659/1091; its historical-cap shape is657. These controlled results do not overwrite the historical664. Old entrypoints and fixed full results remain historical references.

- Latest fixed-trace audit (2026-10-22): [130赢/94输全部224题逐题归因](research/reports/T025_report.md). Net +36: completion +17, selection +13, reading +7, use −2, true-NA scope 0, unresolved +1. Existing SD-reproduction summaries contain literal placeholders (271 pages); specific summary→selection→completion paths verified. Component causal gains remain unconfirmed. [Per-case table](research/results/T025/case_paths.csv); zero new model/judge/GPU calls, fixed baselines preserved.

- Previous attribution test (2026-10-22): [缓存与官方在线候选交换小试](research/reports/T024_report.md). Same summaries/code/budget, full selection→QA: cached49/80 vs online49/80, 4 wins/4 losses, p=1.00, CI[−7.5,+7.5]pp. Candidate-source advantage remains unconfirmed; fixed baselines preserved, no new methods attempted.
- Previous [页摘要交换小试](research/reports/T023_report.md): local48/80 vs official47/80; summary-source advantage remains unconfirmed.
- Source and diagnostic audit: [SDP来源与72题事实诊断](research/reports/T022_report.md).

- Current experiment review (2026-10-25): [实验结果与当前结论](research/reports/EXPERIMENT_REVIEW.md). Standing judge: **gpt-6-luna**.
- Quick validation (2026-10-16): [真实轮次、补证据与停止诊断](research/reports/T016_report.md).
- Executor protocol: [CLAUDE.md](CLAUDE.md)
- Task queue: [research/STATUS.md](research/STATUS.md)
- Legacy pipeline code (SimpleDoc-based) lives in `agent/ pipeline/ modules/ prompts/ preprocess/ server/ evaluation/ utils/ aamr/`.
