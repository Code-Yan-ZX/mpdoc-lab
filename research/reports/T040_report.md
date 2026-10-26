# T040 Report — 来源绑定的可执行回答

- Status: **DONE — INTERFACE_GATE_FAIL_STOPPED / efficacy NOT_EVALUATED**。
- 真实接口失败后按预设停止；这不是正式QA负结果，也没有否定来源绑定假设。
- 协议：`920f11ab`；首次调用前技术门/可用性修订：`6a746edf`、`245a3fb5`。
- 代码、完整源信息与实际计划SHA见results/T040/reader_plan_freeze.json。
- 冻结输入/执行源码提交`0e24a42f`，实际工作流`9ae4cbe7`；后续独审/分析提交
  `1ba30cc2`、`e7a42f6a`、`c01ab2fb`，均未改变冻结请求/reader/program。
- 实际生成4次，裁判/训练0次；GPU1服务占用384.592220秒，已释放。

## SUMMARY

把本轮投入从选页转到拿到相同页面后的可执行回答。固定32道自然计算措辞题，另4道
dev和2道interface，38份不同PDF。A直接回答，B普通受限PoT，C来源绑定PoT，三者同图、
同原文数字库存、同一次生成上限。主检验C能否同时超越B和A。

实际只到第一道interface：A一次格式正常，B初次和两次额外技术重试均输出完整合法
JSON，但literal叶为JSON数值，严格AST要求Decimal字符串，三次均报ast_schema。
固定seed和同payload产生相同content，本次重复未带来格式修复。两次额外重试耗尽后
自动停止并释放自有服务；C、第二道interface、dev、formal及裁判均未调用。
因此A/B/C准确率、主比较和真实修复数均为null/not_assessed，不能把缺测记成0/32。

原生数字缺失的10道formal和2道dev采用事前固定C=B的严格中性回退。全部32正式题
保留；只有22题适用来源绑定，不把没有机器可引用的原文数字当作不存在图像证据。

## RESULTS

实际结算见result_summary.json，逐次匿名记录见generation_outcomes.jsonl。
两者由下列只读CPU命令从冻结计划、durable请求日志和原始wire重放；该命令不会调用
GPU、生成或裁判，也不会在原结果上修正模型输出：

```
/home/yzx/doct/artifacts/envs/mpdoc/bin/python -m src.t040.closeout --plan /home/yzx/doct/mpdoc-lab/research/results/T040/reader_plan.json
```

| 实际指标 | value | source file |
|---|---|---|
| 生成物理调用 | 4：A初次1；同题B初次1＋技术retry2 | artifacts/T040/reader/requests.jsonl |
| HTTP200 / stop / 已结清 | 4 / 4 / 4；未知请求0 | 同上与4份原始response.bin |
| 格式通过logical | 1，要求6；尝试的不同logical为2 | generation_outcomes.jsonl |
| 格式失败 | 3次ast_schema；三次completion内容相同，原HTTP包各自不同 | 同上及原wire |
| C / dev / formal生成 | 0 / 0 / 0 | requests.jsonl |
| 裁判 / 训练 | 0 / 0 | 无judge_requests记录；无训练阶段 |
| 实际prompt / completion / total tokens | 119917 / 1013 / 120930（包含所有重试） | 原wire usage |
| 实测prompt token与预备计数差 | 4次均0 | generation_outcomes.jsonl |
| GPU1加载＋空闲＋推断＋释放 | 384.592220秒，单次服务会话，已结清释放 | gpu_sessions.jsonl |
| study起点到GPU释放 | 1607.428644秒；其后CPU诊断/结案另行发生 | study_start.json与GPU ledger |
| A/B/C正确数、C−B、C−A、真实修复数 | null，未评估 | result_summary.json |
| 旧基线/T039保护资产 | 148项SHA全部未变（含22项旧基线资产） | protected_before.json，closeout重放 |

以下只是先前CPU准备量，不是QA结果。旧准备收据中的qa_calls/judge_calls=0是准备
时点的快照，不能覆盖上述最终实际调用4/0。

| metric | value | source file | command |
|---|---|---|---|
| 题面狭义计算regex命中 | 96题/47物理PDF | results/T040/selection.json | python -m src.t040.data select（已封存，不覆盖） |
| 固定样本 | 4dev/2interface/32formal，各PDF互斥 | 同上 | 同上 |
| 同源输入 | 148张150dpi RGB原页，17544原生span，4423数字token | data_artifact_validation.json | 原执行收据与data.py |
| 原生数字为空 | 12题，其中formal10 | native_token_counts.json | 原CPU计数见收据 |
| 共同文字截断 | 0题 | request_preparation_receipt.json | python -m src.t040.prepare |
| 共同源token / 总输入token / visual最大值 | 40174 / 47182 / 16640 | 同上 | 同上 |
| 预备请求 | 114logical / 102distinct physical | 同上 | 同上 |
| 源文件与计划 | 9sources / 610resources | freeze_receipt.json | python -m src.t040.freeze |

全部原文、图像、题目、GT、完整请求均在/home/yzx/doct/artifacts/T040。仓库仅身份、
页号、哈希、统计与代码。原GT完整字符串保留，模型请求不含GT/旧预测/评分。数据
selection先封存，再转移所选标签；本数据曾参与T029，不能称独立确认。

ROOT已运行program/runtime/runner 71项CPU测试，原命令及源码SHA在
root_cpu_verification.json；grader、输入与程序的独审分别在对应metadata收据。
全部4423实际公开数字token经严格C return(ref)执行0失败，收据source_token_compatibility.json。
这些检验只验证实现，不证明模型会生成正确程序或提高自然QA。准备时独立AutoTokenizer
完整兼容性探针因本地Torch导入停顿未完成，保留unknown；实际已运行4次的服务prompt
usage与轻量计数完全一致，未测试其余未发请求的服务usage。

原始账本/输出、源信息与case身份由冻结计划SHA绑定；closeout再次核对执行源码、协议、
全部114个预备请求和原始图片，并重放4次原wire。runtime_runner、external_data独立
诊断实际literal类型失败，selector独立复算成本/计数/预算/保护状态；代理未判QA对错。
独立实际运行收据smoke_execution_independent_review.json与序列化诊断
interface_serialization_independent_diagnosis.json保存在results/T040；对模型内容的私有
事后探针留artifacts/T040。该探针只将原numeric literal转成Decimal字符串，其余表达式
不变，三次均正常执行；它没有读取GT、判答案正确或改写原结果，不是一次真实QA修复。
最终closeout_independent_review.json给出独立PASS：9个冻结源码、558项非模型资源、
52项模型库存闭包与148项保护SHA均符合，ROOT两份结案输出重放字节完全相同，
自有wrapper/child及私有进程组均已退出。此处PASS仅表示结案记录可复核。

资源账本只列可核实的GPU服务占用与实际模型usage。查新、CPU准备、测试、代理审计及
结案工作成本不为0，host-agent tokens、美元价格和首次study时钟前查新时长未知，
不能把384.592秒称为全项目总成本。GPU关闭后未重启任何生成服务。

## DEVIATIONS

两个首次推断前修订保留原协议与study时钟：第一，接口区分传输/格式与程序能力失败，
后者不重采样而保留0overlay；C−A继续门由不少于A加强为净增至少3。第二，实际发现
12题无原生数字库存后固定C=B同请求/同响应回退，未改样，不伪造OCR或来源引用。
具体原文见T040_pre_inference_amendment.md和T040_pre_inference_availability.md。

原有QA页超过8的0112与0033按事前规则取历史前8不同合法页再升序；不是原T029复现。
0279保留known_anomaly_pdf_sha标志，question-level identity anomaly为false，不据此
自动改GT、排除或认证。涉及它的机制修复必须额外审来源身份。

首次调用后没有更改被冻结的prompt/程序/reader、没有新增v2、没有放宽接口门或重置
预算。正式QA未执行是原先接口失败停止规则的实际触发，不是从正式结果中删题。
结案closeout.py是只读元数据重放，未替换reader或模型响应。该研究的实际实施至此完成，
科学效能比较未完成，两种完成状态必须区分。

## ANOMALIES

第一次CPU准备因transformers导入本地Torch/Triton库IO停顿而中断自己的进程，标签和
已冻结选择保留；改用轻量tokenizers计数，不加载模型或更换科学配置。MuPDF在301/617
对象上报告6次颜色空间warning，148张图均正常生成且尺寸/字节核验通过。这不是语义
正确证据，潜在解析限制保留。data对signed-parenthetical数值存在保守边界，当前4423
实际token中此类0个；执行器对歧义会拒绝而不是默默取错值。

真实接口失败定位在mmlb-1073的B：JSON解码成功、stop正常、仅一层return操作，
数值叶类型为float而非str，在Decimal数值、单位和实际算术执行前被_syntax拒绝。
因此不能描述为HTTP故障、截断、无效JSON语法、源引用错误或已证实算术能力失败。
提示的literal示例有引号，但未另用强句强调JSON number禁止；严格schema与模型输出
约定不匹配是当前接口失败的窄结论，不能据此评价C来源约束。模型内容三次完全相同，
原HTTP response bytes各自不同；这是实际重试，不是把同一raw重复计费。

## OWN ANALYSIS

这轮只有一个狭窄机制假设：强制数字引用与可证明的量纲/执行检查是否比普通受限
PoT多提供QA收益。错行、错误主体或年份中的数字也可能合法存在，机械绑定不能
证明语义适用性。先前T034已经有条件/操作数/引文结构抽取，因此不把新JSON格式
重命名为新条件绑定框架。

[Program of Thoughts](https://arxiv.org/abs/2211.12588v4)早已将计算交给外部执行器。
[GBFR](https://aclanthology.org/2026.acl-long.1273/)已有指标图约束、证据边界与安全拒答。
本轮是同源强控制的机制诊断，尚无独立算法或SOTA证据。预设同时满足C−B与C−A净增
至少3、分别损失原正确至多1，以及3项双源复核的自然程序修复，才考虑独立文档确认。
这次未进入该比较，不能说该门通过或数值门失败。

当前可部署配方未通过接口可用性门，按本轮一次性规则关闭；来源绑定能否产生自然QA
收益仍未知。后续若重开研究，必须单列新协议和既有暴露/成本，并在昂贵源准备和模型
加载前验证真实输出schema兼容性；那属于新的实验，不能事后修正本轮结果。也不能
因为接口细节可能修复，就把这个方向称为更有希望或高概率SOTA。

## QUESTIONS

无用户信息阻塞。当前配方已按预先规则停止，所有已发请求与GPU服务结清；无正式
准确率结论、无源机制修复认证，不扩量、不训练。
