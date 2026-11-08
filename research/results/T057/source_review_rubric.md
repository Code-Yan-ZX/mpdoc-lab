# T057 结果后来源复核指南

本文件是运行等待期间、只读公开源码和当前协议形成的机制复核指南。编写时未读取本轮预测、裁判分数、真值或旧成绩，未调用模型。它是冻结实验之外的新分析说明，不修改协议、样本、方法、判分或完成审计。实际逐例复核须等根代理确认全部结果和 standing labels 已结清后另行指派。

准确率、B−A 胜负及执行失败记分只沿用 standing evaluator；人工复核只描述原始页面、实际输入与输出之间可观察的变化。不能自行改分，不能把一个最终答案倒推为模型的内部选格、注意力或计算过程。

## 代码已经保证了什么，又没有保证什么

官方源码固定 commit `15703444c9eadfd24ca268d57a04af7d179ec7e9`。

| 可核查行为 | 对复核的约束 | 原始源码 |
|---|---|---|
| 原提示已经要求完整证据链、可脱离页面理解的 evidence 文本，且对具体事实要求使用工具 | “加一句保留表头/上下文提示”不能直接宣称新方法；应找出训练后策略仍违反这些要求的具体输入缺口 | [AgenticOCR.py:60](/home/yzx/doct/artifacts/AgenticOCR-T057/src/agents/AgenticOCR.py:60) |
| 工具按指定 bbox 从原图裁切、旋转、缩放；没有自动向原图外围扩展真实内容 | 工具 bbox 外的表头不会自动进入这次 OCR；必须检查模型是否另开了覆盖表头的工具调用 | [MinerUTool.py:149](/home/yzx/doct/artifacts/AgenticOCR-T057/src/agents/MinerUTool.py:149) |
| `region` 使用布局检测和逐块 OCR；`table/text/equation` 使用对应内容识别 | 应分开判断“根本未裁入”和“裁入了但 OCR 没读出”，不能把两者都叫上下文缺失 | [MinerUTool.py:195](/home/yzx/doct/artifacts/AgenticOCR-T057/src/agents/MinerUTool.py:195)、[MinerUTool.py:255](/home/yzx/doct/artifacts/AgenticOCR-T057/src/agents/MinerUTool.py:255) |
| 最终 JSON 的 bbox 独立决定最终裁片；它不必等于任何历史工具 bbox | 必须同时看工具阶段和最终 evidence 阶段；工具曾经读到表头，不代表它最终交给了 9B | [loader_common.py:133](/home/yzx/doct/artifacts/AgenticOCR-T057/src/loaders/loader_common.py:133) |
| 最终 bbox 再做一次真实 OCR；15% padding 是**白色边框**，不是扩大原图取景范围 | 不能说“已有15%扩框，所以应已包含邻近表头”；该参数不能恢复 bbox 外的源内容 | [MinerUTool.py:299](/home/yzx/doct/artifacts/AgenticOCR-T057/src/agents/MinerUTool.py:299)、[MinerUTool.py:345](/home/yzx/doct/artifacts/AgenticOCR-T057/src/agents/MinerUTool.py:345) |
| B 给 9B 的上下文为：有 evidence 的页的低分辨率整页图、最终裁片、最终 bbox 的 Raw OCR、Model Comments | **裁片/OCR 缺表头不等于整个 B 输入没有表头**。同页整页图仍可能包含它，另一 evidence 也可能补全它 | [RAGAgent.py:226](/home/yzx/doct/artifacts/AgenticOCR-T057/src/agents/RAGAgent.py:226)、[RAGAgent.py:253](/home/yzx/doct/artifacts/AgenticOCR-T057/src/agents/RAGAgent.py:253)、[RAGAgent.py:269](/home/yzx/doct/artifacts/AgenticOCR-T057/src/agents/RAGAgent.py:269) |
| 没有 evidence 的页不进入 B 的整页图上下文 | 同一 top5 页池仍可能因提取器筛页产生不同 reader 页集合；这应记为证据筛选/页面丢弃，不自动记为局部表头边界问题 | [RAGAgent.py:226](/home/yzx/doct/artifacts/AgenticOCR-T057/src/agents/RAGAgent.py:226) |
| 原 loader 仅要求 list of dict；缺 bbox 可回退原整页 crop；解析/轮数耗尽也可能返回空列表 | 分开记录 `explicit_empty`、`parse_defaulted_empty`、schema 回退；不能将默认空列表解释为语义上确认无证据 | [loader_common.py:12](/home/yzx/doct/artifacts/AgenticOCR-T057/src/loaders/loader_common.py:12)、[loader_common.py:62](/home/yzx/doct/artifacts/AgenticOCR-T057/src/loaders/loader_common.py:62)、[loader_common.py:160](/home/yzx/doct/artifacts/AgenticOCR-T057/src/loaders/loader_common.py:160) |
| 十轮上限、最后两轮不再使用工具、空结果和过长轨迹的有限重试已经存在 | 请求数多、失败或耗尽首先属于执行/策略预算证据；不能据此推断“模型不懂表格” | [AgenticOCR.py:243](/home/yzx/doct/artifacts/AgenticOCR-T057/src/agents/AgenticOCR.py:243)、[AgenticOCR.py:286](/home/yzx/doct/artifacts/AgenticOCR-T057/src/agents/AgenticOCR.py:286)、[loader_common.py:101](/home/yzx/doct/artifacts/AgenticOCR-T057/src/loaders/loader_common.py:101) |

当前 A/B 共用相同 top5，A 有完整原生 PDF 文字和缓存 MinerU 页文字，B 有动态提取、最终 raw OCR 和 comments；两者并非等 token 或等计算。A/B 整页图的面积上限、插值和编码一致。B 只保留有 evidence 的页。顺序等适配细节以[当前协议](/home/yzx/doct/mpdoc-lab/research/protocols/T057_agenticocr_pilot.md)及[冻结的 reader_payload](/home/yzx/doct/mpdoc-lab/src/t057/study.py:106)为准。

## 何时可记为“局部表格上下文缺口的候选证据”

必须同时记录下列事实，不能仅凭 B 输给 A 赋予此类别：

1. 来源表格及候选数值在本题固定 top5 中，且可定位到具体物理页、行列或坐标。只依据公开问题和源文档建立来源关系，不读取答案标注来挑单元格。
2. B 确实保留了该表格的有关数值区域；指出最终 bbox 中的数值及其必要限定信息，例如多级列头、年份、行名、单位、合并表头、统计口径或源脚注。限定信息必须在原表中有可见关联，不能由人工编造。
3. 逐通道核对限定信息：工具 crop/OCR、最终 crop、最终 raw OCR、Model Comments、B 的其他 evidence、B 实际整页图、A 实际文本/图像。分别记“明确存在”“明确缺失”“存在但无法可靠辨读”“未核实”。
4. 指出发生缺口的阶段：初始工具裁切；工具曾获得信息但最终 bbox/comments 未保留；最终 OCR 识别/序列化丢失；或完整页面被筛掉。最后一种单独归类为证据筛选，不能混入局部裁片边界问题。
5. 明确同页整页图是否仍提供限定信息。如果它仍在 B 的整页图中，结论只能是“高分辨率裁片/文本通道没有保留该关联，整页通道仍可用”，不能写“B 没看见表头”。人工放大原图才能辨认也不等于模型在实际输入上无法辨认；需保留实际编码图及原图两种证据。
6. 若最终输出显式写出了错列名、错误年份/单位，或显式引用了不同来源数值，可以记录这种可观察的不一致。只有一个数值答案时，即使能凑出同值算式，也不能确认内部选格或运算路径。

满足这些条件可以支持未来检验一个局部问题：“原本已找到的数值，其必要来源限定是否在 evidence 传递中保存得不够充分？”它仍不是因果结论。A 的完整文本、B 的附加模型、不同上下文长度、随机生成等也可能影响结果。

## 分类与反例

允许主类别加多个并存标签；证据不足必须保留 `unknown`，不强行收敛为一个原因。

| 类别 | 可观察证据 | 不能推出的结论 |
|---|---|---|
| `local_table_context_gap` | 有关数值保留，源表中的必要限定在最终 crop/文本中未保留；已核对其他 evidence 与整页图，并指出工具阶段/最终阶段的具体差异 | 不能自动称为所有输入都缺上下文；不能证明补表头一定提升准确率 |
| `ocr_or_structure_loss` | 真实 crop 已包含表头/行标，但对应 raw OCR 漏字、错字、错行列或拼接失去关联 | 不是裁框太小；扩大 crop 未必能修复 |
| `comment_source_conflict` | Model Comments 中有原图/实际 OCR 不支持的年份、单位、数值或对应关系；应列出具体冲突，且检查信息是否来自该页其他区域 | 不能仅因comments与最终答案一致就认定9B采信它；不能把所有未引用的comments称幻觉 |
| `evidence_selection_or_page_drop` | top5 内有关页/区域被 explicit empty 或其他 evidence 选择排除，B reader 完全没有该页/该区域的独立展示 | 不等同于检索器漏页，也不直接支持局部表头补全 |
| `fixed_pool_insufficiency` | 所需来源材料经源图核对在共享 top5 外，且本轮没有相应输入；无法确认时只记 insufficient/unknown | 不能责怪提取器没有从未收到的页找到表头；L 页池更大带来的胜负不能作等页池消融 |
| `parse_or_schema_fallback` | `parse_defaulted_empty`、无最终 agent 输出、坏 bbox/整页回退，或终答不符合既有解析器 | 不等同于语义上无证据；不计入表格缺口支持例 |
| `known_execution_or_budget_failure` | 原始已接收失败响应、调用帽证据、已完成与未完成页、B 零 reader 请求等，与审计一致 | 不等同于事实回答错误；只能沿用standing的既定失败覆盖，不能再解释为阅读机制 |
| `unresolved_execution` | 未结请求、HTTP/usage 未知、全局停止或未运行 | 不得填0、不得进入完整胜负归因，先交回运行审计 |
| `reader_output_mismatch` | 实际交给9B的某通道已明确给出来源值及限定，但输出显式写出矛盾内容，或遗漏输出要求 | 只能说输入与输出不一致，不能声称内部注意力/推理的原因；也要记录矛盾comments等并存因素 |
| `arithmetic_or_rounding_observation` | 输出显式展示操作数/运算或舍入形式，可与源单位和数值比对 | 未显示操作数时不据答案反推唯一算式；只观察到答案不同不够 |
| `format_scope_or_abstention_change` | A/B 差异是单位格式、回答范围、拒答或终答标签；按原样记录 | standing分数变化不自动是来源绑定改善 |
| `other_or_unknown` | 多种解释仍成立、源图不清、实际输入不完整，或不是表格任务 | 不为了构造研究故事把它并入表格缺口 |

所有表格标签都要求真实来源表格。图例、地图、正文等可以有相似上下文问题，但须分开标为对应内容类型。

## 实际复核入口和记录

只在完整CPU审计通过且根代理指派后操作。先固定全部正式 B−A 胜负列表，同时覆盖 B 胜与 B 负；不只挑支持假设的损失。接口两题不进入正式机制频次。若追加 ties 的检查，另行记录选择规则和覆盖数，不假装已检查所有24题。分歧子集内的比例不能当作全部错误的发生率。

读取路径与用途：

- `research/results/T057/paired.json`：机械读取 standing 胜负及样本身份；原分数不改动。
- `research/results/T057/arms/{A,B,L}/results.jsonl`：实际终答、终止状态、derived input 与物理请求引用。L仅作不同预算方法背景，不混入B−A局部来源因果解释。
- `/home/yzx/doct/artifacts/T057/public_cases.jsonl` 与各 `packet_path`：公开问题、固定页池、物理页号、原图和源哈希；不打开 private truth。
- `/home/yzx/doct/artifacts/T057/extracted/<sample_id>/pageNNNN/result.json`：官方episode输出、evidence、最终bbox/crop、parse/schema状态、tool events。
- 同目录 `events.jsonl` 及 `context/result.json`：实际工具阶段、最终bbox OCR、完整B content。`official_outputs`中的历史工具文本不自动等于最终9B输入。
- `/home/yzx/doct/artifacts/T057/reader_inputs/<sample_id>/{A,B}.json.gz` 和 `generation_requests.jsonl` 指向的 request/response bytes：最终以真实 wire 为准，检查实际图片字节、文字、n及响应。可离线解码并用图片查看工具核对，不调用额外模型。

每个被复核的分歧建议写一条独立的新记录，至少包括：

```json
{
  "sample_id": "<fixed id>",
  "analysis_type": "posthoc_source_mechanism_review",
  "standing_comparison": {"A": "copied integer", "B": "copied integer", "changed": false},
  "execution_status": {"X": "recorded", "A": "recorded", "B": "recorded"},
  "source_page_and_region": [],
  "actual_artifact_paths_and_sha256": [],
  "channels_checked": {
    "A_text_and_page": "present/absent/unclear/not_checked",
    "B_tool_crop_and_ocr": "present/absent/unclear/not_checked",
    "B_final_crop": "present/absent/unclear/not_checked",
    "B_final_raw_ocr": "present/absent/unclear/not_checked",
    "B_model_comments": "present/absent/unclear/not_checked",
    "B_other_evidence": "present/absent/unclear/not_checked",
    "B_actual_full_page_image": "present/absent/unclear/not_checked"
  },
  "primary_category": "one observed category or unknown",
  "coexisting_categories": [],
  "observed_evidence": [],
  "alternative_explanations": [],
  "supports_local_table_context_hypothesis": "yes_limited/no/unknown",
  "entire_B_input_lacks_context": "yes/no/unknown",
  "causal_claim": false,
  "reviewer_changed_accuracy": false
}
```

记录具体源词、数字、bbox、哪一条OCR或comments支持判断，避免只写抽象标签。有争议的例子可做第二人独立来源复核；先保存各自记录，再对照，不以投票替代standing裁判。必要时保留分歧。

## 研究含义的上限

只有在多例来源复核重复出现明确的通道缺口时，才值得将“保留数值所依赖的行列限定、单位和脚注关系”作为下一轮局部改进目标。目标是减少 evidence 传递的信息损失，不是给现有采样/仲裁换名称；原作者已经要求自足证据，简单增加文字提示或扩大bbox本身不构成新颖性证明。

未来验证至少要区分普通等面积扩框、完整表格输入、保留必要限定的机制，以及同样额外像素/token或OCR调用的强对照；保持固定页池、回答器和standing指标，并在另行冻结、与开发PDF隔离的数据上判断。当前复核不得补跑这些干预，也不得借本24题选择提示、训练样本或最佳参数。没有稳定缺口就应报告未找到该局部改进的证据。
