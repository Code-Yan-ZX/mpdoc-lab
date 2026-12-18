# T098 报告 — POTATR 学习式解析器基线（fresh 112）

- Status: DONE
- Commit of code used: 见文末提交
- GPUs used / wall time: 无 GPU；POTATR CPU 112 篇 614.5 秒（约 5.5 秒/篇）

## SUMMARY

在 T093/T094 的 112 篇 fresh 队列上，用官方 POTATR v1.1-Pub（28.9M 参数）逐页推理、100 DPI 图像、原生词框，接同一个 `place` 行定位与几何绑定器，报告严格双值四框。

结果：POTATR **102/112（91.07%）**，双值 103，四框 102，parsed row found 105。缺列头 34/39，重印列头 68/73。同一分母上：全证据原生 105/112，精确覆盖修复 **108/112**，PyMuPDF lines 43/112。POTATR 比 PyMuPDF 强得多，但仍低于原生全证据 3 篇、低于精确修复 6 篇（+5.36 pp）。这是目前最强的学习式解析器对照，支持「表结构解析器不能表达跨页角色对应，仍需绑定/覆盖层」的论点。

## RESULTS

命令与冻结：`src/t098/potatr_fresh.py`；配置/权重 SHA256 见 `summary.json`；逐样本 `scores.jsonl`。

| 方法 | 严格 | 双值 | 四框 | 备注 |
|---|---:|---:|---:|---|
| POTATR v1.1-Pub | **102/112（91.07%）** | 103 | 102 | parsed row found 105 |
| 原生全证据 | 105/112（93.75%） | 106 | 106 | 同一参考行/页窗 |
| 精确覆盖修复 | **108/112（96.43%）** | 108 | 109 | 两层修复 |
| PyMuPDF lines | 43/112（38.39%） | — | — | 同窗表查找 |
| PyMuPDF text | 14/112（12.50%） | — | — | 同窗表查找 |

分层：

| 层 | n | POTATR 严格 | 原生全证据 | 精确修复 |
|---|---:|---:|---:|---:|
| 缺列头 | 39 | 34 | 35 | 37 |
| 重印列头 | 73 | 68 | 70 | 71 |

## DEVIATIONS

- POTATR 使用参考行（与 T093/T094 主结果同条件），不是自动行；它读完整页窗，不接收参考框。
- 权重/vendor 为 T090 本地冻结件；T061 Python 3.12 下需补 `scipy`/`lxml`（安装到 `/tmp/t098_deps`）并从源码构建 `pylcs`（原 vendor 的 `.so` 是 Python 3.10）。这些是环境适配，不改模型/推理/评分。
- 行定位与绑定沿用 T090 `pymupdf_baseline.place` 和 `binding.select`；POTATR 单元格的词框并集作为物理源。未调 DPI/阈值/后处理。
- 未重跑 OvisOCR3（权重不在本机），T090 的 5/8 小试只作历史参照。

## ANOMALIES

- parsed row found 105，但严格只有 102：3 篇找到行但值/框错，说明解析器的行级定位不是唯一瓶颈。
- POTATR 在缺列头层 34/39，接近原生全证据 35/39；它在重印层 68/73，低于原生 70/73。缺列头层差距小，说明 POTATR 的跨页拼表/上下文能力不弱；差距主要在角色级四框与少量行/值。
- POTATR 输出单元格框，不表达「角色→前页列头」；即使表结构正确，仍需同一绑定器。这与 T090 的结论一致。

## OWN ANALYSIS

POTATR 是最强对照，但仍低于本文的全证据/修复。这个结果对论文很关键：它排除「只要解析器够强，覆盖/绑定问题自然消失」的质疑。POTATR 的 102 与原生 105 只差 3 篇，说明本文的增益不是靠弱基线；相对 POTATR 的 +6 篇（+5.36 pp）是覆盖修复的真实增量。论文应把 POTATR 放在主表，而不是只放 PyMuPDF。

同时，POTATR 的 91% 也说明任务本身并非不可解；剩余差距集中在角色级来源与少数行/值。论文的 claim 应写成「强解析器 + 覆盖修复」的组合优势，而不是「解析器不行」。

## NEXT

1. OvisOCR3 若权重可迁移，补第二个学习式基线。
2. 值/列修复（最后 6 篇端到端失败）。
3. 论文主表加入 POTATR，更新摘要/限制。
4. 行修复在新 split 上确认。

## QUESTIONS

无阻塞问题。

## 复算

```bash
PYTHONPATH=/tmp/t098_deps:/DataDisk2/yzx/doct/artifacts/T090/potatr/vendor/src:\
/DataDisk2/yzx/doct/artifacts/T090/potatr/deps:\
/DataDisk2/yzx/doct/artifacts/T090/transfer/native_runtime:. \
  /home/yzx/doct/artifacts/T061/env/bin/python -m src.t098.potatr_fresh
```

输出：`research/results/T098/scores.jsonl`、`summary.json`。