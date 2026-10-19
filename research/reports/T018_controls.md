# T018：冻结因素对照与原页核查

这是本benchmark内部开发验证，发现阶段20文档全部排除。只回放与官方留存输出绑定的同一检索raw，两臂均在相同新服务重新回答；不以旧预测作控制。协议、完整80题名单、请求体、统计及分支已在新增消融判分前冻结，见[T018_factors.md](../protocols/T018_factors.md)、[续跑配置](../protocols/T018_resume.md)和[冻结记录](../results/T018/resume_freeze.json)。

| 因素 | 旧→新正确/n | 新胜/负 | Δpp，文档聚类95%CI | 97.5%CI（主信号门） | 精确McNemar p | 结论 |
|---|---:|---:|---:|---:|---:|---|
| P1：first tag→思考后最后完整选页tag | 41→45/80 | 12/8 | +5.00 [−4.76,14.93] | [−6.10,16.42] | .5034 | 未确认；不重复P1，按预案进入P2 |
| P2：原排序图片→既有页码标签顺序 | 执行中 | — | — | — | — | 尚未判分 |

P1的54文档、80题中，49个parser变化样本为21→25正确（11胜7负），31个输入完全相同的负控为20→20（1胜1负）。这些是预设诊断分组，不能替换80题主指标或作为全量原因比例。相同seed/输入仍有负控差异，不能声称单次生成完全确定。每项100000次整文档聚类bootstrap、seed20261018，至多两因素的主信号门使用97.5%区间下界>0；通过后还需按原方案真实新生成重复。P1没有达到门槛，小样本区间宽，不能写无效或等效。

P1两臂各80个有效返回，接口失败0，裁判解析/未决错误0；各39条finish_reason=length。所有截断、空/长答案都保留分母，沿用原2048输出上限和`postprocess_answer`，没有调参、删题或按子组改主比较。153个新裁判请求，另7条精确复用；[逐题判分](../results/T018/ablation/scores)、[配对转移](../results/T018/ablation/P1_transitions.jsonl)、[完整指标](../results/T018/ablation/P1_metrics.json)。

当前160题路径的text_doc缓存均缺失，两臂按原wrapper回退为空文本；这已体现在预冻结请求和实际journal中。历史缓存可用性未知，不能倒推历史也是空文本。没有恢复历史实际QA raw/usage/finish/HTTP图片载荷，重建部分只按源码和绑定raw陈述。当前控制可隔离目标因素，但不能精确量化原47题差距的来源。模型权重、模板、共同服务配置与原图PNG均已记录哈希；两臂实际请求逐一通过冻结载荷核验。

下面按[判分前冻结规则](../protocols/T018_control_case_checks.md)，从每个方向选哈希第一题，P1优先parser_changed。人工只核对源事实，标签均来自gpt-6-luna；这些病例不能估全量原因比例。完整源与实际输入见[control_cases.json](../results/T018/ablation/control_cases.json)，核查见[control_case_checks.json](../results/T018/ablation/control_case_checks.json)。

| 病例 | 原PDF与实际执行 | 解释边界 |
|---|---|---|
| P1新胜0416 | 原物理p12图上2014/2018总销售11/43，43÷11≈3.91。旧输入0图、空文本、摘要仅`...`；新加入2/7/12，原图可直接支持计算。旧length2048；新stop1603且有最终答案。 | 确有加入直接事实的机制实例；不是全量或稳定贡献证据。原抽取仍会截入分析文字，未一并修复。 |
| P1新负0283 | 两臂有p2五模块架构。旧图覆盖1–10，新为1/2/3/4/7；原p5的reasoner实现明确是FLAN-T5或InstructGPT，新未读p5。双方共有6607字符摘要，含“四个模块”的误导断言及reasoner线索；双方length2048。旧分析提到五模块及3.5，新持续寻找reasoner实现而截断。 | 标注p2不是全部所需实现事实；p5是相关额外证据，共同摘要也提供替代线索与冲突。不能把负例单独归因于漏页、摘要或截断。 |

复算（不调用模型）：`python -m src.t018.factor_analyze P1`、`python -m src.t018.factor_score_audit`、`python -m src.t018.factor_audit`；环境和完整命令见[src/t018/README.md](../../src/t018/README.md)。独立审计逐一检查原身份/GT/预测、精确复用来源与实际裁判返回，并独立复算精确McNemar和整数索引文档bootstrap（seed20261019）；不改变冻结门槛。
