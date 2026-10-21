# T021：统一配置新基线

- 状态：RUNNING；报告生成：2026-10-21 18:00:57 CST。
- 仓库提交：`491f10f635a3ffa403473c9fdbb85107de8ce89d`；实际执行源码以 `run_freeze.json` 的摘要为准。
- GPU：1；尚未确认本次服务释放；不标记DONE。

## SUMMARY

当前优先执行统一试跑与四套新基线；正式结果尚未齐全，不发布最终准确率或方法排名。
Qwen3.5-9B、原生thinking关闭、输出上限16384、上下文131072；同一原提示词gpt-6-luna仅评终答。DocLens保留Te=8/Ta=8及裁决。
共同200题在新评分前仅按数据元信息冻结：NA45、单页87、多页65、可答无有效证据页标注3。六题smoke与其无交集，正式全量重新生成。

## RESULTS

进度快照：2026-10-21 18:00:57 CST，来源 [progress.json](../results/T021/progress.json)。以下为快照计数。

| 方法 | smoke生成/6 | 正式生成/计划 | 正式已评分 |
|---|---:|---:|---:|
| SD | 6/6 | 6/1091 | 4 |
| SDP | 6/6 | 7/1091 | 5 |
| DocMemo | 6/6 | 5/1091 | 4 |
| DocLens | 6/6 | 0/200 | 0 |

Smoke执行门：通过，来源 [smoke_gate.json](../results/T021/smoke_gate.json)；该门检查执行完整性，不以准确率选配置。

正式准确率：未发布。缺失/未决或校验状态：尚无正式metrics.json。

`reading_pages`是回答阶段源页阅读次数，重复和DocLens回答采样计入；图像暴露另含裁剪图。导航OCR页、回答源页、裁剪图分列，裁剪不当作新页面。静态摘要/向量/排名/OCR资源沿用，离线预处理成本未知，不能并入本轮在线速度收益。

## DEVIATIONS

保留方法检索、选页、分析、重试与停止流程；修复SD/SDP物理图像与标签对齐，统一明确终答抽取。原max_round=3仍是聊天轮次，不解释为三次完整QA。

## ANOMALIES

首次试跑因SDK默认httpx2绕过最初记录器，已知3条完成HTTP200日志；完整请求数、实际thinking和token成本未知。已停止并归档transport_uninstrumented_v0，不评分；后续强制受记录httpx后重跑。未知成本不计为0，已知token总量只能视为下界。
原始裁判结果保留；execution_failure_zero_v1仅将生成/抽取失败的报告分覆盖为0。裁判异常或无效JSON保留未决，不当作已正常判错。
元信息v2修正：原始0144/0189/0941的证据页[0]无效，改列无有效页标注；全量该层12题、单页477题。共同200题的ID和顺序完全不变，仅0941移层；smoke文件不变。原数据/输入身份不改，v1文件及原prepare源码先归档metadata_v1；迁移前无正式行及smoke判分，原始抽样时间与修正时间、父版本摘要分开保留。

## OWN ANALYSIS

T021当前任务是建立新基线。随后从新版SDP轨迹冻结60–80题，区分找页、选页、读事实、用事实；包含正确和NA对照。先在开发集验证一个对应改动，再用独立固定小样本确认，有效才跑新方法1091题及消融。T020六十题仅作已知问题回归。

## REPRODUCIBILITY

实际启动命令及时间见 [executed_commands.jsonl](../results/T021/executed_commands.jsonl)；来源摘要见 [report_inputs.json](../results/T021/report_inputs.json)。该清单绑定本次读取的进度/结果；运行中的账本后续会继续增长。

```bash
python -m src.t021.prepare --verify
python -m src.t021.run status
python -m src.t021.report
```

## QUESTIONS

无新增用户确认请求；未完成阶段保持未完成状态。
