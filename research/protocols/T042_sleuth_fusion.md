# T042：冻结底座上的 SLEUTH 启发证据整理小试

用户在2026-10-26提出“下一步可以尝试的idea，要不尝试融合一下 SLEUTH的思路”。本次直接实施小规模真实QA对照，不再改裁判或追逐论文表格分数。原冻结系统为 `sd_docmemo_summary_v1`（T029 s1c0p0 replica1，661/1091）；本实验不更新这个历史成绩。

## 问题与方法

检验在完全相同的历史导航输出上，逐页结构化线索和图像筛选是否比普通逐页阅读更有助于最终VQA准确率。论文依据为 [SLEUTH §3.3 / 式3](https://arxiv.org/html/2511.22850v1#S3.SS3)：保留全部候选页文字线索，独立选择最终图片。本版每页一次调用合并线索提取与筛图；固定原模型和thinking，不做difficulty路由，不声称完整四agent复现或复现作者分数。

| 组 | 逐页阶段 | 最终QA输入 |
|---|---|---|
| A | 无 | 历史原QA payload精确复用，重新生成 |
| B | 每张原页一次普通问题相关阅读笔记 | 原导航概览、全部笔记、全部原图 |
| C | 每张原页一次结构化clue及CR/R/IR分类 | 原导航概览、**所有页**clue、CR/R及解析不确定页原图 |

C仅在正常stop、完整合法JSON、物理页号一致、明确IR时删图。截断/解析失败保图且保留原始文字；图片被删不删该页clue。C−B测的是结构化表示与筛图的组合，不能单独归因于筛图。B/C最终共同附加同一说明和实际图像页号；原QA说明与终答格式保留，仅准确更新`retrieved_pages`为实际附图页。A不增加该说明或页号标签。所有组使用原`t021_terminal_v2`抽取；query_update无新一轮，仍无有效终答计0。

## 固定样本与输入

从完整1091题身份清单按`sha256('42001:'+sample_id)`排序，排除既有审计确认异常的doc_id，按真实PDF SHA去重；前2题interface，后48题formal，一题一PDF，不按旧正确率、GT、oracle覆盖、页数或生成结果选样。正确NYU身份仍保留，错误mi_phone别名被排除；不把异常别名所指向的正确文档一起排除。

共50题/50PDF/241原页；formal48题238页，interface2题3页；单题1–30页，不额外截断候选。所有原QA wire恢复的241张PNG都与正确PDF物理页150dpi重渲染像素核对一致。严格保持原图片顺序、导航概览、最终采样seed及解码配置。模型只读`cases.jsonl`和原QA payload；原GT完整保存于独立`analysis_cases.jsonl`，只供既有裁判与分析。

这是反复用于研究的MMLongBench内部开发小试，**不是未接触确认集**。一题一PDF样本的分布也不是完整1091题的加权缩影；小试准确率不能与661/1091直接相减。

## 资源与执行

- Qwen3.5-9B，同原权重/模板，131072上下文，原生thinking=false，temperature=.1、top_p=.001、repetition_penalty=1.05。
- A/B/C最终一次QA最多16384输出、各题沿用其原seed；B/C每页一次调用最多2048输出、seed42001。B/C新增调用数与上限相同；**并非精确等token或等时延**。分别记录实际prompt/completion token、图像暴露、调用数及耗时。
- 精确最多632物理生成请求：150最终QA + 2×241逐页。无SDK/应用重试；先跑2题interface，不看其GT/分数，不调提示，再跑固定48题。
- 每页已知HTTP/解析失败用保守保图回退，最终已知HTTP/抽取失败计0并保留分母。若超上下文，保留原错误并计失败，不删notes、不换题、不扩预算重试。未知transport停止自动继续，保留原请求/响应及未知成本。
- 单卡独立本地端口8043，显存占比.55，预留至少4096MiB；启动前选显存满足条件的最低index并写入plan。服务最多累计4小时，全研究启动至绝对8小时；只停止自己启动且PID/start-time匹配的进程组。生成完即释放GPU，再进行外部裁判。
- 所有源码、选样、模型资源与协议首次调用前冻结，逐请求保存payload、原始响应、finish_reason、usage和哈希。以唯一sample_id/arm/stage/page恢复完成请求，不重复发已知或未知请求。

## 判分与判读

150条生成全完成才判分。唯一主裁判是未改`evaluation/evaluate_responses.py`中的gpt-6-luna，512输出、temperature0，显式add_notanswerable=True，提示不变。只评有效最终答案；执行失败0；裁判未知仍未知，禁止当0或丢题。同题同答案可共享同一次原始裁判响应；最多150次物理裁判，无自动重试。

主比较为formal的C−B，辅以C−A、B−A。报告全分母准确率、可答/UNA分层、执行失败、可答题显式not_answerable终答比例、配对胜负/净差、按物理PDF聚类bootstrap95%区间、题级McNemar参考。显式标签只是格式可观测的拒答，不称语义穷尽的误拒答率。记录A原正确中被B/C损害的题数。所有非平局病例保留原文/轨迹供审核，区分正常回答改善与执行失败恢复；自动裁判分数不等于已人工认证事实修复。

同时检查C合法解析、真正删图、全线索保留与回退比例，避免将未生效组件称已测过。结果不触发自动扩1091、训练或提示v2；这轮交付可复算的小试结果与下一步判断。若C不优于B，不能把多读一轮的收益写成新机制贡献；若仅局部正收益或区间很宽，仍是待验证信号而非创新成立。

## 执行与复算

```bash
/home/yzx/doct/artifacts/envs/mpdoc/bin/python -m src.t042.data
/home/yzx/doct/artifacts/envs/mpdoc/bin/python -m unittest discover -s tests -p 'test_t042*.py'
/home/yzx/doct/artifacts/envs/mpdoc/bin/python -m src.t042.runner check
/home/yzx/doct/artifacts/envs/mpdoc/bin/python -m src.t042.runtime run
/home/yzx/doct/artifacts/envs/mpdoc/bin/python -m src.t042.grade check
/home/yzx/doct/artifacts/envs/mpdoc/bin/python -m src.t042.grade run
/home/yzx/doct/artifacts/envs/mpdoc/bin/python -m src.t042.analysis
```

准确CLI以各模块`--help`为准；最终报告提供实际执行命令。大图与wire位于`/home/yzx/doct/artifacts/T042/`，小型结果位于`research/results/T042/`。
