# T057：全部 B−A 正式分歧的来源复核

审计范围：standing 判分后固定 24 题中全部 4 处 B−A 分歧（B 0 胜、4 负、20 平）；没有筛选支持假设的例子。结论是对可观察输入、源页、输出和标签的描述，不是新的准确率判分或因果实验。分数仍使用 `judgments.jsonl`，不改标签、不补评分。图像证据为原文件或从已冻结的 B 实际上下文逐字节解码的图像；文件哈希、路径和自动核验见 `source_review_provenance.json`。单人来源复核，未做新的人工双盲判分。

## mmlb-0381：被筛掉的页面，及参考答案与原文的冲突

- 问题要求统计整个课程的 quizzes。A/B 的固定前5物理页为 `[17, 3, 16, 6, 15]`，B 将第15页标记 `explicit_empty` 并丢弃；实际 B 输入整页仅为 `[3, 16, 6]`。A 的原生PDF文字及页图包含第15页。
- 第15页明确列出 `Quiz #2` 和 `Quiz #4`；B 实际上下文的文本仅列 `#1/#3/#5/#6`，其三张实际整页图也未见 `#2/#4`。B回答中显式称只见4项后给出4。第16页本来可见 `Quiz #6`，且B原回答开头也曾写6，因此不能断言“缺第15页”单独造成了最终答案，也未实验补页是否有效。
- 更关键的评分疑点：问题范围是**整个课程**。固定 top5 两臂都没有第10页；17页原PDF的第10页明确列出 `Quiz #7`，而第15/16页汇总只列到 `#6`。DocLens 实际导航和采样输入均包含第10页，终答7；standing 记录的参考答案为6、参考证据页为15/16，按原评估将 A 的6记1、B的4记0、L的7记0。源文档的 `#7` 与参考6有直接冲突，评分需后续人工/数据集作者核查；本报告不自行把任一方法改分，也不声称其它题的标签都有问题。
- 证据：第15页原图 `/home/yzx/doct/artifacts/T057/packets/mmlb-0381/p15.png`；全PDF第10页 `/home/yzx/doct/artifacts/DocLens/data/MMLongBenchDoc/documents/f8d3a162ab9507e021d83dd109118b60/10.jpeg`；B真实上下文 `/home/yzx/doct/artifacts/T057/extracted/mmlb-0381/context/result.json`；L实际 wire 可由 `generation_requests.jsonl` 中对应 sample 和 AnswerSampler 请求定位。

## mmlb-0751：图中箭头计数，无法推断内部错误路径

- 固定池为 `[15, 8, 17, 16, 7]`。B 保留第15页的低分辨率完整图和 `[408,273,874,691]` 的局部图；图中 ECU 右侧可见7个向外的输出方框及箭头，左侧是输入传感器箭头。原页的箭头说明在完整图内，局部裁片没有保留旁边的说明文字，但箭头本身仍可见。
- B 交给回答器的这一图证据文本仅有“ECU connected to multiple components”的概括，没有枚举输出/方向；对应完整图和裁片都实际提供给了回答器。A终答7、B终答8；B没有展示具体计数过程，不能认定它多算了哪条线、没有看到图片，或断言补充图结构一定能修复。
- 证据：`/home/yzx/doct/artifacts/T057/source_review_T057/mmlb-0751-context-3.png`（B实际整页图）、`mmlb-0751-context-6.jpg`（实际裁片）和 `/home/yzx/doct/artifacts/T057/extracted/mmlb-0751/context/result.json`。

## mmlb-0135：错误证据描述与不受源页支持的输出并存

- 问题要求列有 CQC logo 的页；A终答 `[1,5]`，B终答 `[1,2,5]`。B实际输入的第2页整页图左上角是 `Summary of findings` 色块，并非 CQC logo；第2页裁片是关于约束行为的正文。B却显式声称该页左上角有 logo，实际图像不支持这一说法。
- 另一个独立冲突发生在第13页：4B模型评论将框 `[638,38,946,72]` 称为 `CQC Logo`，而该实际裁片与最终OCR均为 `Requires improvement` 评级框。B终答并未把第13页列入答案，不能据此证明这条错误评论导致了对第2页的判断；该错误可能与阅读器、页面映射或其他上下文共同作用。
- 证据：B实际图 `/home/yzx/doct/artifacts/T057/source_review_T057/mmlb-0135-context-32.png`（第2页）、`mmlb-0135-context-22.jpg`（第13页裁片）及上下文 `/home/yzx/doct/artifacts/T057/extracted/mmlb-0135/context/result.json`。

## mmlb-0785：终答标签缺失

- B 的 HTTP 200、`finish_reason=stop`，原始文本列出了 Chen Mapo Doufu、Yu Zhi Lan、Wenshu Monastery Teahouse，与 A 输出的三个名称一致；但 B 未输出规定的 `<answer>` 或 `<not_answerable>` 终答标签，既有解析器记录 `missing_terminal`、预测为空，standing规则记为已知执行失败0。
- 这是格式/解析层面的观测，原回答和成本完整保留；没有补标签、重发、重新判分，也不推断修复格式后的实际分数。可复核 `arms/B/results.jsonl` 的该样本及其派生上下文 `/home/yzx/doct/artifacts/T057/extracted/mmlb-0785/context/result.json`。

## 研究含义

四例涉及证据筛页、图形结构、证据描述与图片冲突、终答格式，以及一处参考答案和完整PDF冲突；并未观察到可重复的“表格表头/数值绑定缺失”，不能据此宣称该模块有效。`mmlb-0381` 提示可研究**完整性核查**：对“全部/总数/列表”问题，保留来源页和候选项，检测序号缺口、重复与范围未覆盖，再从被过滤页或扩大后的页池补证据。缺号只触发核查，不得自动补数；本例第10页不在原 top5，必须说明扩页成本。该方向已有证据覆盖、自适应检索及推理早停等相关工作；此处只是待验证假设，尚非新颖性或性能结论。应以原 DocLens、固定预算的完整页输入、普通扩页/检索及简单格式修复为对照，在另行冻结、文档隔离且核对答案来源的数据上检验，不能用这24题反复调参。
