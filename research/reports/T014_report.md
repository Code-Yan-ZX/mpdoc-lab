# T014 Report — T006 新裁判复评与固定轨迹答案整理对照

- Status: DONE（2026-10-16）
- Commit of code used: 基于 `cce33659c3acc266c0837bbe2f31c283137aee15` 的工作树新增 T014 脚本；原 T006 预测未改动。
- GPUs used / wall time: 本次无 GPU；两次判分分别 96.5 秒、52.7 秒（含复用，不含准备与探针，见 `research/results/T014/logs/`）。

## SUMMARY

用 `gpt-6-luna` 复评原 T006 的 604 题，并从同一已生成轨迹恢复去掉最终答案整理的预测。
完整 T006 为 **349/604=57.78%**，同子集 R2 为 **331/604=54.80%**，差 **+2.98 个百分点**，总体未显著（精确 McNemar p=0.1265）。
去掉整理为 **337/604=55.79%**。整理在固定轨迹上使 NA 净多答对 **24** 题，同时使可答题净少答对 **12** 题；总体净增 12 题也未显著。
**旧 deepseek-flash 的 +5.79 点不能作为当前裁判下的提升证据；目前尚未验证独立的控制器收益。**

## RESULTS

全部数值由 `python3 src/t014/analyze.py` 从逐题判分复算，完整统计见 [metrics.json](../results/T014/metrics.json)。
身份为 `(doc_id, question, sorted GT evidence_pages)`，保留同文档同问题的不同标注行；仅 `score == 1` 且无错误算对，所有行保留分母。

| 系统 | 总体，604 题 | 可答 A，360 题 | 不可答 NA，244 题 | 判分文件（`research/results/` 下） |
|---|---:|---:|---:|---|
| R2，同子集 | 331，54.80% | 194，53.89% | 137，56.15% | `T002/full_R2_eval_gpt6luna.jsonl` |
| T006 完整输出 | 349，57.78% | 193，53.61% | 156，63.93% | `T014/t006_full_eval_gpt6luna.jsonl` |
| 同轨迹去掉答案整理 | 337，55.79% | 205，56.94% | 132，54.10% | `T014/t006_no_consolidation_eval_gpt6luna.jsonl` |

| 配对比较 | 总体差值，百分点 | 95% 配对 bootstrap 区间 | 精确 McNemar p |
|---|---:|---:|---:|
| 完整 T006 − R2 | +2.98 | [−0.66, +6.62] | 0.1265 |
| 去掉整理 − R2 | +0.99 | [−2.32, +4.30] | 0.6306 |
| 完整 T006 − 去掉整理 | +1.99 | [−0.33, +4.30] | 0.1189 |

整理的子组变化为：A **−3.33 点**（5 胜/17 负，p=0.0169），NA **+9.84 点**（26 胜/2 负，p=0.00000303）。
完整 T006 相对 R2 的 NA 为 +7.79 点，A 为 −0.28 点。子组检验为探索性分析，未做多重比较校正。
发生成功整理的 199 条中，完整输出正确 87 条、去掉整理正确 75 条；其余 405 条预测保持一致。

复算与 API 命令如下，从仓库根目录执行。可恢复判分器复用原 `evaluation/evaluate_responses.py` 的函数及提示词，包含 NA，禁用 autogen 缓存；URL 按 SDK 规范省略 `/chat/completions`。

```bash
TASK_PY=/home/yzx/doct/artifacts/envs/mpdoc/bin/python
TASK_KEYFILE=/home/yzx/doct/artifacts/secrets/gpt6luna_key
"$TASK_PY" src/t014/prepare_inputs.py
"$TASK_PY" scripts/t014_probe_judge.py --key-file "$TASK_KEYFILE"
"$TASK_PY" scripts/judge_resumable.py \
  --input research/results/T014/t006_full_results.json \
  --output research/results/T014/t006_full_eval_gpt6luna.jsonl \
  --key-file "$TASK_KEYFILE" --model gpt-6-luna \
  --base-url https://llm-api.net/v1 --workers 48 \
  --reuse research/results/T002/full_R2_eval_gpt6luna.jsonl
"$TASK_PY" scripts/judge_resumable.py \
  --input research/results/T014/t006_no_consolidation_results.json \
  --output research/results/T014/t006_no_consolidation_eval_gpt6luna.jsonl \
  --key-file "$TASK_KEYFILE" --model gpt-6-luna \
  --base-url https://llm-api.net/v1 --workers 48 \
  --reuse research/results/T014/t006_full_eval_gpt6luna.jsonl \
          research/results/T002/full_R2_eval_gpt6luna.jsonl
"$TASK_PY" src/t014/analyze.py
"$TASK_PY" src/t014/test_local.py
```

API 命令对已完成输出会续跑跳过；纯本地复算无需密钥。准备与统计脚本也支持绝对路径调用及自定义输出目录。

## DEVIATIONS

遵循 [T014/T015 协议](../protocols/T014_T015_protocol.md)。这是历史 604 题子集（全部 NA 与多证据可答题），不是全 1091 题实验。
去掉整理复用原轨迹，成功解析的 QA 仅存解析答案，`original` 类型存原文；保留 55 条独立 `not_answerable_confirmed` 后处理。200 次整理尝试中，199 次成功，仅这 199 条预测改变。
没有重新生成页面、QA 或 ledger，因此不能由该对照隔离控制器因果贡献，也没有匹配 R2 与 T006 的额外调用预算。

## ANOMALIES

- 九次无缓存的正确／空／错误答案探针 **9/9 通过**，见 [judge_probe.json](../results/T014/judge_probe.json)。这是连通性与基本行为检查，不是裁判全面校准。
- 两份 `*.meta.json` 均为 **604/604 完成、0 未解决判分错误**；两份逐题结果均无 `score=-1`。完整输出复用 8 条，其余 596 条新判；去整理复用 405 条，其余 199 条新判。仅完整 GT 身份与预测内容一致、已有有效 0/1 分且无错误时复用。详见同目录判分 meta 与 `scripts/judge_resumable.py`。
- 原 T006 有历史实现限制：图片函数按页号排序，提示中的页号沿检索顺序传入，可能对应错位；轮次记录直接保存可变页面列表，后续追加可能改写早期快照；ledger 未把上一轮状态传入下一轮，不能称为真正累积的证据账本。本次仅重评原预测，不修写这些历史轨迹。T015 使用统一页号／图片顺序与哈希、复制各轮列表、传递前轮状态来规避。

## OWN ANALYSIS

最明确的新发现是答案整理改变了回答与拒答之间的取舍：NA 改善伴随可答题损失。它不是稳定的全面增益，也不能把完整 T006 的差值全部归给证据控制。去整理后相对 R2 仅 +0.99 点，区间跨零，当前证据不足以把历史 ledger 包装成已成立的方法贡献。
T015 应继续检验问题操作与未读证据风险能否在共同 reader、候选池、输出格式和调用预算下提供额外收益，并同时约束可答题损失；其结果应独立报告。

## QUESTIONS

无。T014 已完成；T015 的方法验证另行推进。
