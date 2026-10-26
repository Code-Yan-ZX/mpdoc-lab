# T041 Report — 来源绑定可执行回答真实效能验证

- Status: **RUNNING — 记录层技术恢复后续跑**，尚无完整T041效能结果。
- 用户在T040接口结案后明确要求实际验证，原T040全部保留。
- 协议：T041_source_grounded_execution.md；固定同38PDF/32formal/4dev/2interface。

## SUMMARY

修复T040的JSON numeric literal与Decimal字符串表示兼容问题，B/C同一执行器、C仍
严格禁止字面值。程序格式/执行失败单列0并继续固定题集，基础设施/裁判异常不伪造0。
对比A直接回答、B普通受限PoT、C来源绑定PoT。C−B与C−A均净增至少3、损失至多1，
并3项双审真实机制修复才考虑继续。该条件须由正式结果和源审判断，不能由接口修复推定。

## RESULTS

接口6logical全部完成（5normal、1格式失败0），5次原站立裁判输出均有效；dev12logical
完整生成（9normal、3失败0）。首次formal在7physical/9logical后触发记录重放实现错误，
该时点全研究23physical/27logical均已持久化；没有未知HTTP，不删/不重新生成它们。
15:58已启动独立登记的技术续跑，仅剩formal79physical/87logical。最终结果仍待结清。

已准备114logical/102physical；原生数字为空的10formal/2dev沿事前C=B中性别名。
38题同源148张原页，源文字最大40174 tokens，总输入最大47218、visual最大16640，
0源截断。来源与GT按原SHA复用，不换题、不按答案调提示。最终QA结果待实际运行。
原题/GT/图片/完整请求仅在artifacts/T041与只读原T040，仓库保留匿名身份和统计。

CPU准备命令：

```
/home/yzx/doct/artifacts/envs/mpdoc/bin/python -m src.t041.prepare
```

实际按事前规则选择GPU0（检查free35487MiB，满足至少32GiB），计划SHA
c6f243a9952bdd53b7841f3122395c9dce4d153eb32d72f05c7e2a989768d013，freeze SHA
f20795689889c155a5fd8eee664dc69821d61fccf5f6a21cac283dd819e50fb8。
最多一张卡、4GPU小时、全stage8小时。资源等待计入stage预算，不假称已开始推理。
结束后填实际tokens、时间、站立裁判全32
分母与逐题元数据；原T040累计4调用/384.592220秒GPU不归零或混作新成绩。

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

首次服务清理时进程归属等待发生竞态，原进程实际已退出但账本未自动结清。独立两次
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

只测来源绑定是否带来普通PoT之外收益，不把支持JSON数值本身算创新。原文存在数字
不证明选对行/实体/范围；unknown单位不算已核验。此为已开发数据小试，不能证明SOTA。

## QUESTIONS

无用户信息阻塞。当前已实际启动，待固定三臂和原站立裁判结清后更新效能结果。
