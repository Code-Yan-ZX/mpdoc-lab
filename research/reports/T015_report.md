# T015 Report — 问题操作与证据覆盖控制实验（阶段记录）

- Status: PARTIAL（2026-10-16；240 题仍在生成，尚无完整效果结果）
- Commit of code used: 初始实现 `9aa7389`、预检修订 `e38b446`；实际恢复运行基于 `69e36cd`，文件哈希见 [study_config.json](../results/T015/study_config.json)。
- GPUs used / wall time: GPU 0；运行中，最终墙钟时间与清理状态待补。

## SUMMARY

检验按问题操作维护证据覆盖、考虑未读页面风险，能否超过固定选页、通用充分性和逐项声明覆盖。
正式实验固定为 240 题、四种策略、六个输出臂，裁判统一 `gpt-6-luna`，提示词沿用原评测器。
已完成 6 题结构预检与上下文容量修复；**当前不报告准确率，也不将先完成的题当作效果证据。**

## RESULTS

| 已核实事项 | 状态／数值 | 范围 | 来源 |
|---|---|---|---|
| 结构预检 | passed；质量检查有 4 个旗标 | 6 题 | [smoke/audit.json](../results/T015/smoke/audit.json) |
| 正式队列 | 固定 240 题，生成中 | NA 54、单／无证据可答 107、多证据可答 79 | [manifest.json](../results/T015/manifest.json) |
| 容量预检 | 最大输入加输出预算 42034 tokens，64K 可容纳 | 全 1091 题候选 | [预检说明](../results/T015/context_recovery/analysis.md) |
| 容量修复实测 | 两题在四策略下全部完成，每条 7 次调用；最大成功输入 39963 tokens | 8 条恢复轨迹 | [恢复验证](../results/T015/context_recovery/recovery_validation.json) |
| 六臂效果与配对统计 | 待全部生成、判分与审计后填写 | 同一 240 题 | 尚未形成完整结果 |

设定按 [冻结协议](../protocols/T014_T015_protocol.md)：Qwen3.5-9B，共用 ColQwen top-30 候选与页面摘要；图片按物理 PDF 页号排序并标记；读页为 5→7→9，thinking 关闭。相同 reader 请求共用已记录观测。QA／控制／整理输出上限为 2048／1500／400 tokens。

F0/F1 是固定排名、最后一轮输出，O0/O1 是问题操作覆盖；0/1 表示关闭／开启最终整理。另有通用充分性 G1、声明覆盖 C1；**C1 是自行实现的 HALT 启发对照，不是官方 HALT 复现。**每条策略轨迹收集 3 次 QA、3 次控制，整理再加 1 次，0/1 共用轨迹。

完整结果出来后，O1 对 F1、G1 须均提升至少 2 个百分点，可答题损失均不超过 2 点，且正式质量门通过，才扩展 1091 题；否则完成诊断并分析失败。门槛不是显著性检验。未据部分准确率调整配置。

## DEVIATIONS

预检保留了页号引用、共同观测、解析及编排修订，详见协议与 [原失败存档](../results/T015/preflight_failure_20261016/)。6 题结构通过但有 4 个质量旗标；小样本旗标用于记录，正式 240 题质量率约束扩展，格式失败仍保留在判分分母。

原 32768 服务容量在 `mmlb-0099/0102` 触发 HTTP 400。受控停止后，统一升至 65536；模型、提示词、图像、页数及输出预算未变。[恢复记录](../results/T015/context_recovery/runtime_amendment.json)保留 71 条完整轨迹（各策略 17/18/18/18）及缓存；8 条明确容量错误及其 12 条预测留在[完整归档](../results/T015/context_recovery/attempt32768/archive_manifest.json)，当前队列对应记录均已成功补跑，未删除任何问题。原成功输出逐字节保持不变；恢复验证还核对了全部三轮调用、页图顺序与选中前缀。

## ANOMALIES

正式生成、判分及最终质量率待完成。原容量故障前的部分调用、被终止的在途请求和重试成本无法完整恢复；**留存 usage／延时不能称为研究总执行成本**。最终须分别报告有效轨迹的逻辑与物理调用、tokens、选择前缀／实际收集页数，以及恢复前后墙钟开销与未知部分。共享缓存归属受调度影响，不能解释为方法效率收益。

## OWN ANALYSIS

这是离线收集相同调用预算、再选择终止前缀的诊断，不能声称在线加速。策略同时改变后续选页和停止位置，两者尚未完全拆开；整理开关仅比较同轨迹最终输出。旧 R2 输入、解码和调用预算不同，只作为同样本历史参考。最终结论必须同时考察可答题损失、NA 错误作答和解析质量，不能仅凭拒答增加认定创新成立。

完整轨迹将在终态按 100 行分片无损压缩，清单绑定原始样本范围、行数及压缩前后哈希；预测和判分仍保留逐题 JSONL。全部生成／判分完成后，新 checkout 从仓库根目录恢复并复算（此草稿未执行以下终态命令）：

```bash
python3 scripts/t015_archive_results.py --results-dir research/results/T015 --restore
TASK_PY=/home/yzx/doct/artifacts/envs/mpdoc/bin/python
"$TASK_PY" src/t015/validate_smoke.py --results-dir research/results/T015 --expected-n 240 --skip-pdf-render-verification
"$TASK_PY" src/t015/analyze.py --results-dir research/results/T015 --expected-n 240
```

容量预检命令见上述预检说明；逐题判分与启动命令由 [driver](../../src/t015/drive_study.py) 和 [运行记录](../results/T015/driver_process.json)保存，密钥仅从仓库外文件读取。统计使用完整身份、错误计零的全队列分母、100000 次配对 bootstrap 和精确 McNemar；子组 p 值为未校正的探索分析。

## QUESTIONS

无新增设计问题；继续原冻结队列，完成后补效果、质量门、成本及终态审计。
