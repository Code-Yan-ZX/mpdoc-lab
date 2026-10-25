# T039 — 真实证据交换监督：数据可行性与受控小试

2026-10-26，用户“直接去实验吧 看看”授权执行。先落实T038数据门，过门后才在
同一授权下冻结下一阶段的模型、训练预算与对照；未过则停止本配方，不换数据凑数。
本协议及源认证规则须在正式至多80题选样/标签打开和真实候选挖掘前提交。

## 1. 时限与阶段

数据阶段以2026-10-26 00:00 Asia/Shanghai保守起算，绝对截止2026-10-27 00:00，
包含来源准备、去重、代码、源复核和分析。机器记录见study_start.json。
现阶段仅CPU、原PDF阅读和独立来源关系审查；0生成服务/QA/裁判/训练/编码器。
源关系认证不是QA准确率评分。后续若到回答实验，沿用既有gpt-6-luna裁判及
evaluation/evaluate_responses.py --model gpt-6-luna --add_notanswerable。
不修改旧实验、底座和evaluation/，不恢复T037评分器。

## 2. 来源、资格和一次性选样

使用dengchao/LongDocURL固定revision
`5c96dbe9055f0382f207228d0f84b77206b6bcb6`；元数据
`/home/yzx/doct/artifacts/T037/official/LongDocURL_public_with_subtask_category.jsonl`
SHA256为`cf4497a6067f80cb915b1d6fe5d1a4ecd43fc99b35e9536a3f6594dcd224725f`。
原396份PDF本机可用，不按题目可挖性下载或替换来源。
该来源本轮被明确用作开发/训练候选，不能称其官方split为训练集。

首先按公开doc_no跳过T037全部50份PDF（48正式+2接口）的整行，不解码/展示其答案。
将其余数据投影为question_id/doc_no/question/question_type/task_tag/total_pages，
资格与选样函数只能接收这份投影。答案、证据页、详细证据与旧预测不能参与选样。
原始JSON机械投影不等于人工查看标签；保留投影路径及SHA。

题面预筛固定为question_type=extract，且以下year或metric命中、interrogative命中、
multiple不命中，全部re.I：

```text
year = \b(?:19|20)\d{2}\b
metric = \b(?:revenue|income|profit|rate|percentage|percent|amount|number|total|count|cost|price|value|ratio|population|expenditure|assets|liabilities|employees|staff|sales|share|dividend|margin|output|return|capital|budget)\b
interrogative = \b(?:how many|how much|what (?:is|was|were|are)|what percentage|what percent|which (?:company|organization|country|year|month|date|value|number))\b
multiple = \b(?:list|all|each|compare|comparison|difference|differences|sum|average|calculate|increase|decrease|growth|change|maximum|minimum|highest|lowest|largest|smallest|between)\b
```

对全部预筛题做一次只看题面的同一资格审查：问单个事实性标量/名称/日期/比例，
不要求计算、枚举、多项对照或解释；题面有明确主体（命名对象或清楚的人群/业务对象），
并有时间、指标或适用范围。无法仅凭题面判断的记不合格/未知，不打开PDF或答案补资格。
每项记录理由和entity/year/metric/scope的逐字question span，全部资格先冻结。

物理去重独立于资格：排除旧MMLongBench物理文档、T03750文档及其他已开发文档；
核对SHA、规范化标题、全篇文本/页级近重复及适用的视觉指纹，复用T037已登记标准，
仅将输入/输出改到T039。保留比较集合、阈值、全部排除和无法检查的情况。
冻结后按SHA256('3901|question_id')排序，每物理PDF至多2题，取前至多80题，至少40PDF。
可用题不足80但覆盖至少40PDF时，固定全部可用题继续；不足40PDF才停止，不放宽资格或换到旧题。
实际入选身份/资格/内容排重清单提交后，才打开其官方标签用于离线挖掘。
之后发现复杂答案、无原生文本、标注歧义或没有配对都保留在分母，不替题。

## 3. 确定性CPU候选挖掘

保存完整原生PDF文字span、bbox和物理页号；图表内容不足时保留unknown，
不伪造转录。全文BM25固定k1=1.5,b=.75及源码冻结的停词表，不能只取页首片段。
主体/年份字面出现强控制只使用预冻结question spans，不从答案或原页补问题约束。
主体span可能是长名词短语，因此主体presence定义为同BM25分词下全部非停用词token
在全页出现，允许词序变化和跨表头位置；年份仍要求完整年份字面。另保留整短语命中
字段供复核，不以整句substring缺失冒充关系难例。空token集合不可满足条件。
所有非标注页仅是待审候选，不能自动标负；完整标注页集合也不能自动视为充分正例。

每题从非标注页选至多4个不同物理页；按下列槽位顺序，每槽BM25降序、同分页码升序：

1. 答案完整字面或显式组件命中，且全部主体/年份字面条件出现。
2. 答案命中，但至少一个上述字面条件缺失。
3. 答案不命中、上述字面条件齐且出现其他非年份数字。
4. 剩余BM25最高页。

各槽去重，缺额最终按剩余BM25排序补至4；正文不足仍可进入候选并标unknown。
无主体/年份条件时必须显式标记，不能以空集合全满足认证“非平凡关系”。
保留全候选排名/分数/字面presence，不能依认证结果追加第5页。

原始答案类型保留。短str(≤128字符)保留完整字面；数字+单位中的数字可辅助提名，
标component_only；原生数字使用其JSON表面。列表只允许显式字符串元素组件提名，
不把整个对象str()；复杂答案unknown。NFKC/casefold/空白规范化不得删除负号、
百分号、单位或否定，组件命中不自动获得同答案资格。

## 4. 源认证和强控制

每个(sample_id,candidate_page_id)最多计一个pair。两名不同reviewer独立读原页，
绑定同一候选SHA、PDF SHA、实际查看的页及渲染SHA；第二名在提交前不能看第一名结论。
不能只读挖掘snippet；检查整张候选页及完整正支持集/共享上下文。

两名预定源审阅者为/root/external_data与/root/runtime_runner，各自完成原页审查记录，
不互看语义结论；ROOT只组织材料和总审，/root/selector核查执行与计数。
审阅顺序在候选产生前固定：每PDF内按四槽优先级再candidate_id排序，PDF按
SHA256('3901|pdf_sha256')排序，每轮每PDF取一候选，逐轮直到全候选。
共同question-only焦点字段只是目标标识，不含源支持结论。完整页150dpi机械渲染；
所有计入门槛的页需由ROOT从冻结PDF重新渲染核对SHA，防止缓存图/物理页错位。
若已达到全部数据门，可停止继续审阅，未审仍unknown并完整报告；这仅是种子数据
可行性审计，不能把有序早停样本推成总体来源错误率或QA收益。

计入24对的语义对象为**完整支持集中的页交换**：确定positive_support_pages、
replacement_anchor_page和shared_context_pages。正集支持目标单值事实；以候选页替换
anchor而保持共享上下文后，负集不支持该目标主体/时间/指标/范围，且负集中没有
其他等价有效支持。只认证单条局部关系但不能建立完整支持差异的source_relation_only
可记录，但不计继续门。不假设全PDF只有这一套正确证据。

必要条件：问题目标明确、正支持充分、负集无等价支持、共享上下文完整、单位/量级/
符号/否定核对、物理页准确；所有项须两人同意，否则unknown。两人对页集合、anchor
或焦点关系不一致也unknown，不通过“多数票”自动抹掉疑点。独立审查可指出上游标签错，
但不能修改官方标签或据此重判QA准确率。

同答案8组额外要求：正负真实事实的完整带符号值/单位可比、答案相同而适用关系不同；
单纯出现相同数字不够。0/1、yes/no、common_short单列，须有具体非平凡关系理由，
不能仅靠自然高频重复计数；不同单位/量级可作普通适用性对，不计同答案子门。

非简单字面可分8组要求：原页正负均出现关键主体/年份等约束文字，错误发生于关系归属，
而非负页单纯缺少某个题面词。至少存在有内容的主体及另一时间/指标/范围约束；
若原生text缺失导致规则不可测，记unknown，不能把解析失败当词法方法失败。
报告BM25在认证正负上的排序、主体/年份presence规则结果和两者可区分率。
若全部认证差异都被这些廉价控制分开，则不启动新训练路线。

## 5. 一次性门与下一阶段

完整身份/来源/预算检查通过，并同时达到：
- 固定至多80题、至少40物理PDF；
- 至少24组双重认证的完整支持交换对，来自至少12份PDF；
- 至少8组同答案、不同适用关系；
- 至少8组非简单主体/年份字面出现可分；后两子集允许重叠。

这是训练数据可行性门，不是QA增益或统计显著性门。记录全部unknown、拒绝和未审候选；
未审不能算阴性。若机械可认证数上界已低于任一门，可停止，但必须保存上界定义和
完整候选分母，不能把部分审阅说成全量语义审阅。到时限不足同样停止，不凑样或改门。
24对仅证明有种子，不证明足够训练；记录采集/复核成本、答案分布及可扩展性。

若通过，沿当前授权继续先冻结下一阶段：强源检索/同页重读/源认证选页必要条件诊断，
再是同原页/同认证标签/同骨干预算的普通pairwise与setwise训练控制。额外源信息要给所有
主要控制；数据价值与算法价值分开。不得将同答案压力集的来源改善替代自然QA净增。
训练/开发/确认按物理PDF和内容近重复隔离；T03748正式题保持封存。
任何oracle或源审阅用过的新文档都成为开发文档，不能再称独立确认。

未通过则T039以FEASIBILITY_FAIL_STOPPED结束，报告不声称方法QA无效或SOTA结论。
新源码置src/t039；大PDF/文字/图片/题目答案置artifacts/T039，仓库仅存审核/来源元数据，
不提交数据集或大文件。所有调用和保护检查逐阶段结清。

选样前口径校正（2026-10-26）：087072a4将T038的“最多80题”误写成必须80题；
在尚未选cohort、打开标签或挖掘前恢复为≤80且≥40PDF。既有24/12/8/8门不变。
