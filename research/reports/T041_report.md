# T041 Report — 来源绑定可执行回答真实效能验证

- Status: **DONE — PILOT_GATE_FAIL_STOPPED**，全32题/96逻辑结果完整判分，无未决。
- 用户在T040接口结案后明确要求实际验证，原T040全部保留。
- 协议：T041_source_grounded_execution.md；固定同38PDF/32formal/4dev/2interface。

## SUMMARY

**本版来源绑定可执行回答不值得扩量或训练。** A直答18/32，B普通受限PoT11/32，
C来源绑定PoT11/32；C−B两胜两负、净0，C−A三胜十负、净−7，两项继续门均失败。
两个C−B胜例均是B输出失败而C正确拒答，不是三臂正常时的计算修复。来源绑定的22个
正常结果中17个是显式拒答，只5个程序数值答案；没有得到普通PoT之外的自然QA收益。

这是已开发题上的一次完整负向小试，不证明所有来源绑定思路都无效。停止的是当前
机制配方；不把“来源有出处”“程序可执行”或格式修复当创新成功。数值门失败后不做
源修复认证，认证数量保留null/not_assessed；符合三臂正常要求的候选为0，不混淆二者。

## RESULTS

接口6logical全部完成（5normal、1格式失败0），5次原站立裁判输出均有效；dev12logical
完整生成（9normal、3失败0）。首次formal在7physical/9logical后触发记录重放实现错误，
该时点全研究23physical/27logical均已持久化；没有未知HTTP，不删/不重新生成它们。
15:58启动独立登记的技术续跑，只完成剩余formal79physical/87logical，没有重发旧请求。
最终102physical生成/114logical结果全部完成；78physical裁判覆盖88正常logical，
另26个已知格式/执行失败为0 overlay；无缺失、无无效裁判、无未知请求。

| 正式32题指标 | A 直接回答 | B 普通受限PoT | C 来源绑定PoT |
|---|---:|---:|---:|
| 正确数 | 18 | 11 | 11 |
| 准确率 | 56.25% | 34.375% | 34.375% |
| 正常完成 | 32 | 20 | 22 |
| 格式失败，显式0 | 0 | 8 | 8 |
| 格式合法但执行失败，显式0 | 0 | 4 | 2 |

主比较均用全32分母；失败不删除，不把仅正常子集的准确率当主指标。

| 预设主比较 | C胜 / C负 / 净增 | 门槛 | 结论 |
|---|---|---|---|
| C−B | 2 / 2 / 0 | 净增≥3且损失≤1 | 未通过 |
| C−A | 3 / 10 / −7（−21.875pp） | 净增≥3且损失≤1 | 未通过 |

C−B胜：0565、0883；负：1036、0922（均前缀mmlb-）。两胜中B均为输出失败，C均为
显式not_answerable且获原裁判正确标签，不能计为来源数字/单位/算术修复。修复候选
数组为空；没有额外调用模型或为凑机制而审题。完整逐题分数见formal_outcomes.jsonl。

已准备114logical/102physical；原生数字为空的10formal/2dev沿事前C=B中性别名。
38题同源148张原页，源文字最大40174 tokens，总输入最大47218、visual最大16640，
0源截断。来源与GT按原SHA复用，不换题、不按答案调提示。正式22题适用来源绑定，
10题C=B严格中性别名，全32均保留。
原题/GT/图片/完整请求仅在artifacts/T041与只读原T040，仓库保留匿名身份和统计。

准确率、胜负、分母与原wire/裁判完整性复算：

```
/home/yzx/doct/artifacts/envs/mpdoc/bin/python -m src.t041.recovery analyze --reader-plan /home/yzx/doct/mpdoc-lab/research/results/T041/reader_plan.json
/home/yzx/doct/artifacts/envs/mpdoc/bin/python -B -m src.t041.recovery account --plan /home/yzx/doct/mpdoc-lab/research/results/T041/reader_plan.json
/home/yzx/doct/artifacts/envs/mpdoc/bin/python -m src.t041.diagnostics
```

实际按事前规则选择GPU0（检查free35487MiB，满足至少32GiB），计划SHA
c6f243a9952bdd53b7841f3122395c9dce4d153eb32d72f05c7e2a989768d013，freeze SHA
f20795689889c155a5fd8eee664dc69821d61fccf5f6a21cac283dd819e50fb8。
原最多一张卡/4GPU小时、20:50绝对截止均满足。最后实验动作16:34:01.777+08，
其后CPU统计/复核不再调用模型或裁判。原12:50预算锚点至该动作13441.776742秒，含
资源等待及会话中断，不能称连续劳动/推理时间。

| 资源与验证 | 实测或保守上界 | 复算来源 |
|---|---|---|
| 生成physical / logical | 102 / 114，6/10/86各阶段physical；12别名 | accounting.json、generation_outcomes.jsonl |
| 正式裁判physical / normal logical / known0 | 66 / 74 / 22；固定96全齐 | formal_complete、原formal_judgments |
| 全研究裁判physical | 78（interface5/dev7/formal66），有效全结清 | accounting.json、judge_requests |
| 生成prompt/completion/total tokens | 2004887 / 13729 / 2018616 | 原102份wire usage、accounting.json |
| 裁判prompt/completion/total tokens | 9774 / 1781 / 11555 | 原78份wire usage、accounting.json |
| 生成HTTP / 裁判HTTP合计 | 989.358234 / 863.974715秒 | 两durable journal |
| 第一GPU会话 | 1248.822049秒保守上界，非精确实耗 | 人工独审结清end |
| 第二GPU会话 | 1102.314682秒精确计时，正常released | gpu_sessions.jsonl |
| 本轮GPU合计 | **≤2351.136731秒（≤39.185612分钟）**；含加载/空闲/退出 | accounting.gpu，上界标记true |
| T040另列成本 | 4生成、120930tokens、384.592220秒GPU，0裁判 | 原T040/result_summary，未改 |
| 两轮相关GPU合计 | ≤45.595483分钟，T040不并入本轮预算 | 上两项直接相加 |
| 新训练 / 新检索模型编码调用 | 0 / 0 | 固定执行流程；视觉prefill包含在QA成本中 |
| 原保护资产 / 非模型资源 | 209项SHA未变 / 619项SHA通过 | final独审与frozen_resource独审 |

CPU测试37(program31+prepare6)、50(runtime26+runner24)、43(grader27+analyzer16)、
accounting20均通过，命令/源码SHA/耗时在对应CPU收据；不是QA样本或增益证据。
host-agent tokens、CPU开发/审计总时长和美元成本未知且不为0。GPU上界不是全项目
成本，也没有单独测得GPU active inference时间。原T040成本不清零、不混作新成绩。

最终final_independent_review.json的42项机械检查全部通过：96分母/原GT/standing
payload/78原wire及有效标签、22正式known0、原23请求和27行前缀、只续79、别名、
service访问日志、209保护、619资源和两会话成本全部独立复算一致。另有
numeric_reconciliation_independent_review.json直接从原判分/终答类型复算18/11/11、
两项胜负及拒答诊断，与ROOT完全相同。两审均无新API或代理自判QA；审计PASS表示
执行和统计可信，不表示研究创新通过。正常退出后wrapper的Z状态不占GPU，live身份
为空，私有服务组及端口均无活进程；不将它误报为仍在推理。

## DEVIATIONS

T041是用户新授权后的独立实验，不回写T040。接口兼容和继续方式是事前公开的新规则；
原T040旧失败仍为效能未评估。selection仍是T040确定性选择，元数据历史experiment
身份保留，新data_adoption_receipt.json绑定逐字复用。初始study锚点采用登记前180秒
近似，首次模型前改为保守12:50+08预算边界，缩短截止至20:50；它不是实测工作开始时间。

CPU准备后会话在13:01附近被用户中断，自动等待服务当时尚未启动，期间没有T041
GPU或模型运行。用户15:26告知显卡空出后恢复检查，15:28启动已冻结的实际workflow；
原20:50绝对截止不重置。不能将中断间隔写成持续运行或持续监测的实验时间。

首次formal的unit_check.dimension留下内层Python tuple；JSON落盘自动变list，原
collect_results直接Python==误报。ROOT和两位独审证明全27行canonical JSON逐字节
相同，只有B/C同响应中性别名2行的容器类型不同，答案/数值/错误/状态不变。独立
T041_record_recovery.md、recovery.py和resume_study.py只在记录返回边界做JSON往返，
保原7冻结源码/plan/manifest、所有raw和原27行。恢复freeze同时强制校验原23raw、
journal和27行/已有5裁判前缀，以及23已发与79未发严格互斥；不重新发已结清请求。
此为首次推断后的技术实现修复，明确偏离“执行入口完全固定”，没有科学配方变更。

首次服务清理时进程归属校验失败，原进程实际已退出但账本未自动结清。具体竞态原因
缺少当时进程身份快照，不能归因为僵尸或argv变化。独立两次
PID/私有组/端口/GPU检查确认原进程全无后，ROOT按审计append一个end，未删原start，
并归档原未决worker。第一会话以1248.822049秒**占用上界**扣费，含已经释放后的空闲，
不是精确实耗；实际释放时刻不能由日志推定。原14400秒和20:50不重置。最终总GPU
成本若含此项也只能称上界。原始异常及独审/结清证据保留，未向未知进程发信号。

第一次恢复freeze在发出任何恢复请求前补充了新服务PID就绪检查：旧released worker
在新wrapper校验期间不能被误当新服务终止。旧freeze保留为recovery_freeze_prelaunch，
当前freeze af6c9c54…在恢复前提交，recovery.py的JSON等价适配本身未改变。

## ANOMALIES

准备期GPU0/1/2空闲仅1804/9515/4831MiB，均不足以加载服务；恢复时已满足选卡条件。
不停止其他进程。
原数据解析、MuPDF警告及0279身份风险沿T040保留，未改GT或排除题目。

## OWN ANALYSIS

实测C对B净0，对A净−7；C只少2个执行失败，没有转成整体QA收益，且原B正确还损失
2题，超过保护门。结果不支持继续本配方。source出现一个数仍不证明选对行/实体/年份/
范围；本实现没有机器证明这些语义，因此“能引用”不能替代“选对操作数”的实证。

正常C结果中17个显式拒答、5个程序数值答案；11个正确中9为正确拒答、2为程序数值
回答。B对应9拒答/11程序答案、7正确拒答/4正确程序答案。该诊断只复用原裁判分数与
原终答类型，不由代理重新判断题意，也不证明因果源错误。A的answer标签不是“从不
拒答”的语义判据，不能仅按标签声称A无拒答。详见reader_diagnostics.json。

PoT、GBFR等直接近邻和T034旧抽取边界沿T040，未因接口修复得到新算法贡献。这是
已开发问题的内部小试，不能外推所有来源绑定方案无效，不能称独立确认或SOTA。
两项预设数值门失败，当前配方关闭，不扩1091、不训练、不对已见结果再调版本。

## QUESTIONS

无用户信息阻塞。实际QA、裁判与成本均结清，GPU释放；按门停止当前配方。
