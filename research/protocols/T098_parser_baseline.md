# T098 学习式解析器基线：POTATR on fresh 112

2026-12-18。论文需要强解析器基线。T090 只在 4 份外部新模板上跑过 POTATR（缺头 1/3），样本太小。T098 在 T093/T094 的 112 篇 fresh 队列上，用官方 POTATR v1.1-Pub 权重、作者逐页推理代码、100 DPI 图像和原生词框，接同一个 `place` 行定位与几何绑定器，报告严格双值四框。

## 冻结

- 权重 `POTATR-v1.1-Pub.safetensors`，config `potatr_v1.json`；SHA256 记录在 `summary.json`。
- 每篇使用 T093/T094 `observations.jsonl` 的 `case.row`（参考物理行）和 `pages`（前二后一页窗）；POTATR 读完整页窗，不接收参考框。
- 行定位/绑定沿用 T090 `pymupdf_baseline.place` 与 `binding.select`；评分沿用 `reader._strict_result`（两值 + 四框，IoU ≥ 0.5）。
- 不调 DPI、阈值、提示或后处理；不新增训练。

## 指标

严格双值四框、双值、四框、parsed row found；按缺头/重印分层；与全证据 105/112、精确修复 108/112、PyMuPDF lines 43/112 对照。成本单列（CPU 秒、页数）。

## 声明

POTATR 输出单元格框，原生词并集作为物理源；它不表达跨页列头角色，必须依赖同一绑定器。因此这是「强解析器 + 同一绑定层」的对照，不是端到端自然问答 SOTA。若权重/环境不可复现，记录失败并保留分母。

## 交付

`src/t098/potatr_fresh.py`、`research/results/T098/scores.jsonl`、`summary.json`；报告 `T098_report.md`。