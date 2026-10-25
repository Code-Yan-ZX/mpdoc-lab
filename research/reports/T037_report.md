# T037 Report — 摘要遗漏感知页集合导航外部小试

- Status: **DONE — FEASIBILITY_FAIL_STOPPED**，关闭当前评分配方。
- 分支：`codex/t037-omission-navigation`；v1 实测源码 `2a29a133`，v2 实测源码及独立审查 `d25686f9` / `504aaaa8`。
- 零训练；所有服务已释放，成本账本已结清；正式48题未运行。

## SUMMARY

已完成A摘要导航、B源相关性、C普通覆盖、D遗漏加权覆盖及冻结/执行/判分/分析管线，
并准备48题/48个新外部PDF（single24/multi24）及2份独立接口文档。
C/D使用相同输入、去重、MMR、覆盖函数、权重、求解和reader，仅覆盖权重为
`r`与`r*(1-c)`。108项CPU测试及独立实现/输入/预算审查通过。

实际共享评分器未通过批量实验前的语义门。v1的3次合成调用正常返回，但删除摘要
事实后c/m没有变化；封存后按原T036允许的预正式接口校准，做唯一一次v2提示澄清，
用独立新事实验收2次，仍得到 **c_keep=c_omit=1、m_keep=m_omit=0**。
因此按已登记规则停止，不做v3，不继续生成摘要或正式回答。

这只表明当前Qwen3.5-9B一次共用r/c评分配方没有可靠表达目标信号。
没有测到D-C收益，不能据此认定整个摘要遗漏方向无效，也不能宣称选页增益或SOTA。

## RESULTS

| 项目 | 实测结果 | 可复算凭据 |
|---|---|---|
| 外部确认集/接口 | 48题/48PDF + 2题/2PDF；无按原错题或模型结果选题 | [数据独审](../results/T037/data_independent_review.json)、[身份](../results/T037/data_identity.jsonl) |
| 新旧内容排重 | 对旧132物理PDF与新50份复核，7,825对无重复标记 | 数据独审及[data_audit](../results/T037/data_audit.json) |
| 共同候选 | 4378页、50查询实际编码；每题top30 | [candidate_index](../results/T037/candidate_index.json)、[独立复算](../results/T037/candidate_audit.json) |
| 共同导航占位容量 | 50份通过；v2共享最长17316/20000token | [capacity_pre_summary](../results/T037/capacity_pre_summary.json) |
| 摘要准备 | 1500个原图作业完整复用；实际摘要调用0 | [adoption](../results/T037/summary_jobs_v2_adoption.json)、[输入独审](../results/T037/preparation_input_independent_review.json) |
| CPU检查 | 108项通过，前后源码SHA一致 | [CPU收据](../results/T037/v2_prelaunch_cpu_tests.json) |
| v1 实际合成 | 3次HTTP200/stop；c/m顺序失败；重复max/无效/未知锚点控制通过 | [不可覆盖封存](../results/T037/attempts/scorer_v1/attempt_manifest.json) |
| v2 实际合成 | 2次HTTP200/stop；r均1，c均1，m均0；再次失败 | [原始结果](../results/T037/scorer_probe.json)、[独立执行审查](../results/T037/scorer_v2_execution_independent_review.json) |
| 实际题导航/QA、判分、训练 | 均0；没有正式准确率、配对增益或证据修复结果 | [最终停止审计](../results/T037/final_stop_audit.json) |

v2使用独立作者事先固定的虚构小说章节事实：完整摘要将“37”语义改写为
“thirty-seven”，遗漏摘要保留书名和章节主题但删除数量。同一物理PDF、原文、
锚点、问题、seed及解码，只改变摘要；[固定定义](../results/T037/scorer_v2_fixture_definition.json)
在两次调用前冻结。独立审查确认新提示确实进入两个发送body，字段映射正确，
新旧响应字节和正文不同，没有完整响应复用；失败不是已发现的传输或字段接线故障。
具体为何c仍取1尚未证明。

| 成本 | 已结算实际值 |
|---|---:|
| ColQwen页/查询前向 | 4378 / 50 |
| 编码GPU占用 | 1308.433秒 |
| v1 / v2生成服务GPU占用（含加载/关闭） | 241.853 / 193.550秒 |
| 全部GPU占用 | **1743.837秒（29.064分钟）**，小于8小时 |
| v1 / v2合成物理调用 | 3 / 2，累计5 |
| 合成token | 2280输入 + 888输出 = **3168**，usage全部已知 |
| 合成HTTP请求耗时之和 | 42.376秒；不与GPU占用相加 |
| 页摘要 / 实际题导航QA / 判分调用 | 0 / 0 / 0 |

48小时起点保守设为2026-10-25 20:00 Asia/Shanghai，包含下载、去重、准备和修复。
最终审计快照在该期限内；[准备CPU记录](../results/T037/preparation_cost_notes.json)
保留已测CPU阶段及未计量阶段，未把未知CPU时间写为0。
全部原始PDF、页图、完整提示和wire在`/home/yzx/doct/artifacts/T037`，不进入git；
仓库保存源码、身份/哈希、脱敏收据、独立审查与合成固定定义。

复算实际停止结果及成本（本地读取，不访问模型/API）：

```bash
PYTHONPATH=/home/yzx/doct/mpdoc-lab /home/yzx/doct/artifacts/envs/mpdoc/bin/python research/results/T037/audit_scripts/final_stop_audit.py
/home/yzx/doct/artifacts/envs/mpdoc/bin/python -m unittest discover -s src/t037 -t . -p 'test_*.py' -q
```

上述审计从两个版本原始响应重算失败门及全部5次usage，读取全局GPU账本并检查
下游零调用、源码绑定、服务释放。不得再次执行`run`来覆盖失败。

## DEVIATIONS

- v1失败后依据T036原提案第39行允许的正式前合成/接口校准，做唯一一次v2提示澄清。
  这明确修订了T037初始“合成失败即停止”和3次诊断上限：累计5次诊断、Qwen总上限1805。
  [修复协议](../protocols/T037_scorer_repair_v2.md)先登记，再修改/调用；旧失败和成本完整保留。
  48h/8h、正式48题、模型/解码、C/D算法与正式效能门均未改变；v2失败后不做v3。
- 共同候选容量检查在实际编码后完成；准备GPU全量入账。新文档没有旧DocMemo摘要，
  采用其原生产配方准备候选并集，最终未发出摘要调用。
- 原生源片段统一每页2块×96token、导航摘要320token；缺失保留unknown，图形不人工转写，
  正文稀疏页不换题。线索簇取成员最大权重，不声称每页局部摘要损失已准确测出。
- 没有已确认的自然NA层，不声称NA保护或官方LongDocURL成绩。

## ANOMALIES

正式调用前修正了官方旧脚本误注0基页码、官方题号可能泄漏构造页范围、Unicode
截断不能保证token上限、原生非字符串答案类型、成本必须读冻结生产根目录等问题。
对近重复线索增加有序数值保护；源码和所有修改均在实际题推理前冻结，standing评测未改。
早期原生解析和一次未进入模块的后台启动记录仍保留，不隐去准备成本。

底座科学资产终审21项与v1前git对象完全一致；另1项未入git的旧服务收据，其mtime/ctime
均早于本研究起点，终审记录当前SHA，不将其说成有事前git SHA可比。详见
[底座终审](../results/T037/baseline_closeout_review.json)。历史661/1091成绩和轨迹未改。

## OWN ANALYSIS

当前瓶颈先于选页收益评估：共享评分器在两个不同领域的合成删除检查中都未给出
可用的摘要保留度变化，即使v2明确排除了原文存在、source_valid、问题和新生成overview。
没有有效信号时继续批量比较，不能回答“遗漏信号是否超越普通相关性/覆盖”的研究问题，
故在低成本可行性阶段关闭当前配方。

正式门仍为D-C净≥4、损失C原正确≤1、D>B、D≥A，以及≥4项跨≥3PDF的真实新证据修复，
但本轮尚未进入该阶段，不能把未运行计为某臂失败或0分。48题未用于调参，可保留冻结
身份供未来另行登记的独立方案；本轮不自动改模型、训练、重开试验或选择新方向。

## QUESTIONS

无。当前配方按预定停止规则结案；代码、准备数据索引、实际失败及全部成本已保存。
