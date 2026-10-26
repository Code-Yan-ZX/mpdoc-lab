# T041 Report — 来源绑定可执行回答真实效能验证

- Status: **RUNNING — CPU准备完成，等待可用GPU**，尚无T041模型/裁判结果。
- 用户在T040接口结案后明确要求实际验证，原T040全部保留。
- 协议：T041_source_grounded_execution.md；固定同38PDF/32formal/4dev/2interface。

## SUMMARY

修复T040的JSON numeric literal与Decimal字符串表示兼容问题，B/C同一执行器、C仍
严格禁止字面值。程序格式/执行失败单列0并继续固定题集，基础设施/裁判异常不伪造0。
对比A直接回答、B普通受限PoT、C来源绑定PoT。C−B与C−A均净增至少3、损失至多1，
并3项双审真实机制修复才考虑继续。当前只是准备，不是该条件已成立。

## RESULTS

已准备114logical/102physical；原生数字为空的10formal/2dev沿事前C=B中性别名。
38题同源148张原页，源文字最大40174 tokens，总输入最大47218、visual最大16640，
0源截断。来源与GT按原SHA复用，不换题、不按答案调提示。最终QA结果待实际运行。
原题/GT/图片/完整请求仅在artifacts/T041与只读原T040，仓库保留匿名身份和统计。

CPU准备命令：

```
/home/yzx/doct/artifacts/envs/mpdoc/bin/python -m src.t041.prepare
```

计划在首张空闲显存至少32GiB的卡上冻结并运行，最多一张卡、4GPU小时、全stage8小时。
资源等待计入stage预算，不假称已开始推理。结束后填实际tokens、时间、站立裁判全32
分母与逐题元数据；原T040累计4调用/384.592220秒GPU不归零或混作新成绩。

## DEVIATIONS

T041是用户新授权后的独立实验，不回写T040。接口兼容和继续方式是事前公开的新规则；
原T040旧失败仍为效能未评估。selection仍是T040确定性选择，元数据历史experiment
身份保留，新data_adoption_receipt.json绑定逐字复用。初始study锚点采用登记前180秒
近似，首次模型前改为保守12:50+08预算边界，缩短截止至20:50；它不是实测工作开始时间。

## ANOMALIES

准备期GPU0/1/2空闲仅1804/9515/4831MiB，均不足以加载服务。不会停止其他进程。
原数据解析、MuPDF警告及0279身份风险沿T040保留，未改GT或排除题目。

## OWN ANALYSIS

只测来源绑定是否带来普通PoT之外收益，不把支持JSON数值本身算创新。原文存在数字
不证明选对行/实体/范围；unknown单位不算已核验。此为已开发数据小试，不能证明SOTA。

## QUESTIONS

当前仅GPU资源等待，无新模型推断或准确率结果。用户可提供可用卡或兼容推理服务信息，
CPU准备与自动等待继续进行。
