# T019 同raw的最小结束标签修正（post hoc诊断）

原四格生成、原抽取主结果、两个预定主比较、原strict_v0列与统计全部保留，不修改原冻结文件。未新增生成；不增加SimpleDoc+优势归因因素。原strict_v0在定义上排除未关闭scratchpad，但代表病例发现它会把`<scratchpad>... </think><answer>真实终答</answer>`误归为空。这是严格候选的已知局限，不能作为已验证修复。

机制核查：实际160种服务tokenize前缀逐一匹配bool；160条false输出全部从可见scratchpad开始、无新think开标签；true输出均从模型思考段开始。false14条（A5/B9）在未关闭scratchpad时生成think关闭标签。请求/模板/响应起始模式均可观测，归为生成标签错配，不把孤立think关闭标签当作服务回退默认。关闭模型thinking不等于去除QA提示要求的可见分析。

在v1任何判分前冻结纯结构规则，对全部320份相同raw统一应用：仅当thinking=false、raw从scratchpad开始、没有生成think开标签、最后think关闭标签出现在未关闭scratchpad中时，把该关闭标签视作可见分析结束。取其后区段中、scratchpad之外的最后一个非空完整answer/NA标签；若满足则使用它，否则维持strict_v0输出。其他raw一律维持strict_v0。不得看GT/标签或改prompt/输入/采样，不能从截断思考猜终答。

这是post hoc后处理诊断，不是新thinking/预算效果。保留strict_v0判分（包括其误丢终答行为）和raw；v1逐题记录旧/新文本、原因与raw哈希。优先精确复用原/strict_v0同身份/同GT/同实际文本/同模型与提示的有效判分；冲突不择优，否则原evaluate_responses.process_item、gpt-6-luna/512/temperature0/add_notanswerable=True，最多一次重试。最多14个改变文本，新增裁判至多28；发起前核剩余700实际请求预算，不足则不启动可选v1评分。所有成本仍进同一本账。空NA获分继续单列，不作为事实质量或答案完成增益。

原严格完整率按冻结定义仍报告为“协议完整率”，病例注明结束标签错配可能误伤；v1的答案恢复另列，不回写原完整率或主结果，不事后挑最高抽取版本作结论。后续是否采用任何修正仍需独立验证。
