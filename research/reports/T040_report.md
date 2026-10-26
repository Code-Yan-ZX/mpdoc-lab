# T040 Report — 来源绑定的可执行回答

- Status: **PARTIAL / RUNNING**，真实请求已准备并冻结，尚无新QA效果结果。
- 协议：`920f11ab`；首次调用前技术门/可用性修订：`6a746edf`、`245a3fb5`。
- 代码、完整源信息与实际计划SHA见results/T040/reader_plan_freeze.json。
- 当前实验GPU、QA、裁判、训练调用均0；查新、CPU准备与代理工作成本不为0。

## SUMMARY

把本轮投入从选页转到拿到相同页面后的可执行回答。固定32道自然计算措辞题，另4道
dev和2道interface，38份不同PDF。A直接回答，B普通受限PoT，C来源绑定PoT，三者同图、
同原文数字库存、同一次生成上限。主检验C能否同时超越B和A；暂无实际效能结果。

原生数字缺失的10道formal和2道dev采用事前固定C=B的严格中性回退。全部32正式题
保留；只有22题适用来源绑定，不把没有机器可引用的原文数字当作不存在图像证据。

## RESULTS

当前下表仅为CPU准备量，不能当QA结果。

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
这些检验只验证实现，不证明模型会生成正确程序或提高自然QA。

## DEVIATIONS

两个首次推断前修订保留原协议与study时钟：第一，接口区分传输/格式与程序能力失败，
后者不重采样而保留0overlay；C−A继续门由不少于A加强为净增至少3。第二，实际发现
12题无原生数字库存后固定C=B同请求/同响应回退，未改样，不伪造OCR或来源引用。
具体原文见T040_pre_inference_amendment.md和T040_pre_inference_availability.md。

原有QA页超过8的0112与0033按事前规则取历史前8不同合法页再升序；不是原T029复现。
0279保留known_anomaly_pdf_sha标志，question-level identity anomaly为false，不据此
自动改GT、排除或认证。涉及它的机制修复必须额外审来源身份。

## ANOMALIES

第一次CPU准备因transformers导入本地Torch/Triton库IO停顿而中断自己的进程，标签和
已冻结选择保留；改用轻量tokenizers计数，不加载模型或更换科学配置。MuPDF在301/617
对象上报告6次颜色空间warning，148张图均正常生成且尺寸/字节核验通过。这不是语义
正确证据，潜在解析限制保留。data对signed-parenthetical数值存在保守边界，当前4423
实际token中此类0个；执行器对歧义会拒绝而不是默默取错值。

## OWN ANALYSIS

这轮只有一个狭窄机制假设：强制数字引用与可证明的量纲/执行检查是否比普通受限
PoT多提供QA收益。错行、错误主体或年份中的数字也可能合法存在，机械绑定不能
证明语义适用性。先前T034已经有条件/操作数/引文结构抽取，因此不把新JSON格式
重命名为新条件绑定框架。

[Program of Thoughts](https://arxiv.org/abs/2211.12588v4)早已将计算交给外部执行器。
[GBFR](https://aclanthology.org/2026.acl-long.1273/)已有指标图约束、证据边界与安全拒答。
本轮是同源强控制的机制诊断，尚无独立算法或SOTA证据。只有同时满足C−B与C−A净增
至少3、分别损失原正确至多1，以及3项双源复核的自然程序修复，才考虑独立文档确认。

## QUESTIONS

无用户信息阻塞；继续按已授权计划实际运行接口和正式QA，结清后更新本报告。
