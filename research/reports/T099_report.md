# T099 报告 — 基准重叠与标注一致性审计

- Status: DONE
- Commit of code used: 见文末提交
- GPUs used / wall time: 无 GPU；离线审计，秒级

## SUMMARY

对 T091–T098 使用的基准做来源与标注一致性审计：train 456 篇（452 有自动行）与 fresh 112 篇（39 test、73 val）在文档 ID、PDF SHA-256、首面 SHA-256 上**零重叠**；train 421 个不同角色对、fresh 102 个；train 912 个期望值中 46 个百分比，fresh 224 个中 11 个；fresh 39 篇缺列头件的 `target_headers` 全部为 null；每个参考恰有两个期望值和两个源列头。审计支持「fresh 未参与规则设计」与「四框标注完整」的声明。

## RESULTS

命令：`python -m src.t099.benchmark_audit`。来源 `research/results/T099/benchmark_audit.json`。

| 指标 | train | fresh |
|---|---:|---:|
| 文档数 | 456（452 有自动行） | 112（39 test + 73 val） |
| 重印 / 缺头 | 302 / 154 | 73 / 39 |
| 不同角色对 | 421 | 102 |
| 期望值数 | 912 | 224 |
| 百分比值 | 46 | 11 |
| 缺头件 target_headers 全空 | — | 39 / 39 |
| 期望值框含匹配原生文字 | — | 224 / 224 |
| 源列头框含原生文字 | — | 224 / 224 |

| 重叠 | 数量 |
|---|---:|
| 文档 ID | 0 |
| PDF SHA-256 | 0 |
| 首面 SHA-256 | 0 |

## DEVIATIONS

- train 分母 456 含 4 篇无自动行；T091–T092 的主实验分母为 452，T093/T094 的 fresh 为 112。报告与论文需明确区分。
- `source_url` 域统计只作来源描述：train 为 PMC OA S3，fresh 为 PMC 文章页；两者同属 PMC，不能据此声称出版方独立。
- 本审计不重新人工核验 fresh 四框；它验证标注结构完整与集合无重叠，不替代原页人工审计。

## ANOMALIES

- 零重叠是强证据，但 train/fresh 都来自 PubTables-v2 的 PMC 科学表格，出版方/版式仍可能重叠；论文应把「文档级独立」与「模板/出版方独立」分开表述。
- fresh 的 39 篇缺头件全部 `target_headers=null`，说明分层定义一致；train 的缺头件同样由原页核验得到。
- 112 篇 fresh 中 11 个百分比值，比例低于 train（46/912）；任务以计数/连续值为主。

## OWN ANALYSIS

该审计补上了论文基准章节最容易被审稿人质疑的两点：数据泄漏与标注完整性。零 ID/字节/首面重叠 + 每参考两值两源框 + 缺头件 target_headers 全空，足以支撑「fresh 确认」的声明。但「模板独立」仍不能由 ID 重叠证明；论文应明确只声称文档级独立，模板/出版方分布作为描述统计。

## NEXT

1. 把审计表写入论文 §2.2（已写入 draft）。
2. 若审稿要求，补 fresh 抽样的原页人工核验记录。
3. 继续值/列修复或论文打磨。

## QUESTIONS

无阻塞问题。

## 复算

```bash
PYTHONPATH=. /home/yzx/doct/artifacts/T061/env/bin/python -m src.t099.benchmark_audit
```

输出：`research/results/T099/benchmark_audit.json`。