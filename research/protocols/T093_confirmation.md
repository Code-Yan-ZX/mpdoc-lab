# T093 新 split 上的冻结确认

2026-12-18。T091/T092 的规则在 T090 的 452 篇 train-split 原件上开发，属于 in-sample。T093 在不参与规则设计的 PubTables-v2 test split 上冻结评估；T094 用 val split 扩大样本。两轮都不调参。

## 1. 队列

- 官方 PubTables-v2 Full Documents `test/tables` 标注（HF 镜像 tar.gz）；`val/tables` 同法。
- 用 T087 冻结的 `projection` 谓词筛 2–4 页连续表候选，再用 `ground_table` 做物理核验：目标行两个有序数值、源列头在前页、两值在同一物理行、四个源框可核验。
- 排除所有 T083/T089/T090/T092 已用文档 ID；T093 test 主队列只含从未用于 T092 规则设计的原件。T083 的 16 篇只作次级「不破坏」检查，单列。
- PDF 从 PMC OA 下载，校验 `%PDF-` 与 `pdf_sha256`；标注文件按官方 sha256 校验。

## 2. 观测

- 用 T090 冻结的 Table Transformer detection/structure 权重和 T088 多行读器，条件在参考物理行（`transfer_oracles.true_row` + `reference_window`）。
- 观测生成后写入 `observations.jsonl`；不根据确认集结果改检测、读器、绑定器或阈值。
- 条件行版本隔离「覆盖修复层」；自动行端到端版本另列，不与条件行版本混算。

## 3. 冻结策略

- `full`：全部观测视图 + `nearest_before_row`（T090/T091 冻结）。
- `cert`：T091 证书停止，来源顺序、τ=0.05。
- `repair`：T092 精确触发/动作（abstain 或 page_gap；上扩 24 pt；前 1 页精确字面搜索；同列命中合并；重绑定一次）。
- `repair_tokens`：在精确串无命中时按长度 ≥3 的角色词检索；作为风险消融，不默认开启。
- `fixed_1/2`：T090 固定段顺序预算对照。

## 4. 指标

- 主指标：严格双值四框（两有序值 + 两列头源框 + 两数值源框，IoU ≥ 0.5）。
- 次：双值、四框、错误来源、弃答、触发数/精度、新增标题词、扫描页词、配对胜负与按文档 bootstrap 区间。
- 主比较：`repair` vs `full`；次要：`cert`、`repair_tokens`、`fixed_k`。
- 分层：缺列头 / 重印列头；test 主队列与 T083 次级队列分列。

## 5. 判定

- 若 `repair` 在 fresh 上 ≥ `full` 且破坏 ≤1，方向确认；效应量与区间如实报告，不因小样本宣称显著。
- 若 `cert` 或 `repair_tokens` 在 fresh 上出现破坏，降级为消融/风险分析，不作为默认组件。
- 不通过则记录负结果，转向行/列/数值瓶颈；不针对个别 fresh 样本打补丁。

## 6. 交付

`src/t093/build_fresh.py`、`src/t093/download.py`、`src/t093/observe.py`、`src/t093/evaluate.py`；`research/results/T093_fresh/`；`research/reports/T093_report.md`。T094 复用同一代码与冻结规则，仅改 split/目录。