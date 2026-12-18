# T095 报告 — fresh 机制检查与论文大纲

- Status: DONE
- Commit of code used: 见文末提交
- GPUs used / wall time: 无 GPU；112 篇离线复算，秒级

## SUMMARY

在 T093/T094 的 112 篇 fresh 队列上做两项机制检查，并整理论文大纲。

1. **角色顺序等变**：把两个查询角色交换后，绑定器的物理输出应交换。111/112 通过；1 篇失败（应为无完整双边或边界情况）。
2. **列头文字反事实**：在存储视图中交换两个角色的字面列头，绑定应交换物理数值格。108 篇可交换，**92/108（85.2%）** 实际交换；16 篇未交换。T090 在 train 上用更受控的单框交换得到 426/426；fresh 的较低比例说明机制强但非普遍，可能受多视图重复、同名列头和多层表头影响。

同时建立 `research/paper/outline.md`：当前证据最适合作「新基准/测量 + 覆盖机制 + 中等效应方法」的分析型论文，而不是单一 SOTA 绑定器。大纲列出证据表、贡献、相关工作总结、限制和下一步优先级。

## RESULTS

命令：`PYTHONPATH=... python -m src.t095.mechanism`。来源 `research/results/T095/mechanism_summary.json`、`mechanism.jsonl`。

| 检查 | 通过 / 可用 | 比例 |
|---|---:|---:|
| 角色顺序等变 | 111 / 112 | 99.1% |
| 列头文字可交换样本 | 108 / 112 | 96.4% |
| 列头文字交换后物理值交换 | 92 / 108 | 85.2% |
| base 严格 | 105 / 112 | 93.75% |

## DEVIATIONS

- 无 `research/tasks/T095_*.md`；按长期 Goal 做机制检查与论文整理，未新增模型/裁判/GPU。
- 文字交换是在已存储视图上做的反事实，不修改原 PDF；交换所有精确匹配的列头单元格。多视图重复和同名列头会影响结果，因此 85.2% 是保守下界，不是干净的因果效应估计。
- 角色顺序等变的 1 篇失败未逐例归因；保留在分母。

## ANOMALIES

- 16 篇文字交换后物理值未交换。可能是：(a) 同一角色在多个视图中出现，交换后仍有未交换副本；(b) 两个角色同名列头/多层表头；(c) 绑定器在平分时按 cell id 稳定选择。未逐例审计。
- fresh 的 85.2% 与 train 的 426/426 差距较大；T090 的干预固定在单一来源框并控制竞争列头，本轮交换所有视图，条件更宽松也更 noisy。论文应把 train 的 426/426 作为受控机制证据，把 fresh 的 85.2% 作为迁移边界。

## OWN ANALYSIS

机制检查支持「列头文字控制角色→数值绑定」，但在 fresh 上不是 100%。这与 T092 的覆盖修复结论一致：绑定器本身稳定，真正的失败是证据没被读到；当列头文字被交换但仍有其他副本/竞争时，输出不总是等变。论文应把等变性作为机制证据而非方法卖点。

论文大纲的核心判断：当前最扎实的贡献是**基准 + 覆盖/可辨识性测量 + 非破坏的低成本修复**；方法增益约 +2.7 pp，不足以单独支撑 SOTA 主张。下一步优先自动行端到端、POTATR/Ovis 基线、自然问句和行/列/数值修复。

## NEXT

1. 自动行端到端 fresh 112（最大部署缺口）。
2. POTATR/Ovis 四框基线。
3. 自然问句接口。
4. 行/列/数值修复（4 fresh + 6 train 残差）。
5. 覆盖风险门控与理论证书。

## QUESTIONS

无阻塞问题。

## 复算

```bash
PYTHONPATH=/DataDisk2/yzx/doct/artifacts/T090/transfer/native_runtime:. \
  /home/yzx/doct/artifacts/T061/env/bin/python -m src.t095.mechanism
```

输出：`research/results/T095/mechanism.jsonl`、`mechanism_summary.json`；大纲：`research/paper/outline.md`。