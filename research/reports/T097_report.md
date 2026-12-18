# T097 报告 — 自然问句覆盖审计与论文初稿

- Status: DONE
- Commit of code used: 见文末提交
- GPUs used / wall time: 无 GPU；PubTables-QA v3 2,086 题离线审计，秒级

## SUMMARY

下载 PubTables-QA v3 官方 test 集（2,086 题、362 篇文档、CC-BY-4.0），审计其与本文「同一续行两个有序角色 + 四框」接口的覆盖。结果：224 题属于 `Cross-page Continuation`（141 篇文档），26 题标记 `cross_page_header_carryover`（23 篇文档）；按 T090 的逐题人工审计，只有 **2 道**人写题（均来自 PMC10768938 Table 2）标注了同一续行的两个数值及其前页列头框。其余 24 道是表级聚合/计数或缺少角色级框。即四框接口在自然 benchmark 中约 **2/2,086**，是一个稀有但现有指标看不见的失败模式。

同时完成论文初稿 `research/paper/draft.md`：按「基准/测量 + 覆盖机制 + 中等效应方法」定位，包含摘要、任务、可辨识性框架、测量、两层覆盖修复、train/test/val/端到端实验、相关工作、限制与 TODO。自然问句审计已写入 §6.3 与 §8。

## RESULTS

命令：`python -m src.t097.natural_audit`。来源 `research/results/T097/natural_audit.json`、`pubtables_qa_v3_test.jsonl`。

| 指标 | 值 |
|---|---:|
| 问题数 | 2,086 |
| 文档数 | 362 |
| Cross-page Continuation | 224（141 篇） |
| header-carryover cases | 26（23 篇） |
| 其中角色级两值四框接口 | 2（PMC10768938 Table 2） |
| 四框接口占全部问题 | 2 / 2,086 |

类别分布：Single-table Retrieval-Computation 534、Multi-hop 485、Text-Table Reasoning 342、Cross-table Retrieval-Computation 266、Cross-page Continuation 224、Cross-table Structure Match 116、Table-wide Reasoning 85、Table Layout 34。

## DEVIATIONS

- 无 `research/tasks/T097_*.md`；按长期 Goal 做自然问句覆盖审计与论文整理，未新增模型/裁判/GPU。
- 2/26 的结论沿用 T090 的逐题人工审计，本轮未重新打开原页逐题复核；只重算了 26 个 case_name 与类别计数。
- PubTables-QA v3 的 PDF/框不在本轮重新映射；它没有本文的四框标注，因此只能做接口覆盖审计，不能直接算四框成绩。
- 论文初稿是工作稿，POTATR/Ovis fresh 基线、行修复新 split 确认、值/列修复、形式化证明仍为 TODO。

## ANOMALIES

- 224 道 Cross-page Continuation 中只有 26 道标记 header carryover，且只有 2 道是角色级两值接口；大多数自然跨页题是表级计数/聚合，不需要两个有序列头到两个数值的绑定。
- 26 道 header-carryover 分布在 23 篇文档；PMC10768938 贡献了多道，是 T090 已审计的同一张表。
- 自然接口的稀有性意味着本文基准不能声称覆盖大多数自然表格问答；它测量的是答案正确但来源错误这一特定失效模式。

## OWN ANALYSIS

自然问句审计支持论文的限制章节：四框角色级来源是一个**稀有但重要**的测量对象。它的价值不在于覆盖率，而在于揭示 answer-only / table-level 指标看不见的错误。论文应明确这一点，避免审稿人质疑“为什么只有 2/2,086”。同时，T090 的 37 道比较题审计（4 道符合）与 PubTables-QA 的 2/26 一致，说明这不是单一数据集的偶然。

论文初稿已把所有已确认数字串成一条线：train 431→444、fresh 105→108、端到端 97→106、PyMuPDF 43/112、机制 111/112 与 92/108。当前最薄弱的环节是：POTATR/Ovis fresh 基线、行修复的新 split 确认、值/列修复。这三项决定论文是「分析/基准」还是「方法 SOTA」定位；我建议前者。

## NEXT

1. **POTATR/Ovis 四框基线**（fresh 112）——补强学习式解析器对照。
2. **行修复在新 split/模板上的确认**——当前 8/8 是 8 篇 fresh 上设计，需独立复验。
3. **值/列修复**——最后 6 篇端到端失败（行选择、长角色列头、数值池、列投影）。
4. **形式化**——覆盖证书不健全性的命题与贪心 VOI 的近似保证。
5. **论文打磨**——把初稿的 TODO 补完，统一符号/表格，准备内部评审。

## QUESTIONS

无阻塞问题。需要 brain 决定论文定位（分析/基准 vs 方法 SOTA）；我的建议是前者，把两层覆盖修复作为机制验证与方法示例。

## 复算

```bash
PYTHONPATH=. /home/yzx/doct/artifacts/T061/env/bin/python -m src.t097.natural_audit
```

输出：`research/results/T097/natural_audit.json`；数据：`research/results/T097/pubtables_qa_v3_test.jsonl`；初稿：`research/paper/draft.md`。