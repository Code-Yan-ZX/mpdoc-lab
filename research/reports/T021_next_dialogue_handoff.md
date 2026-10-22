# T021交接：核查SDP来源，进入创新点的小规模验证

日期：2026-10-22。用户已接受当前固定基线，并要求推送远端；准备在下个对话先核查SDP来源，再接续此前讨论的创新方向。此次只整理交接，不创建新对话，不启动新模型实验。

## 从这里继续

下一轮先读取本文件、`CLAUDE.md`、`research/USER_DIRECTIVES.md`和`research/STATUS.md`，再看以下两个报告：

- [终答修订与小试最终报告](T021_revision_v2_report.md)：当前正式基线。
- [统一配置生成报告](T021_report.md)：原生成、原评分、资源、异常和后续修订链接。

**固定基线已经完成，不再把继续改进轮次/预算当作重新确定基线的前提。** 后续方法以这次实际执行流程和统一终答后处理v2为对照。若改变控制流程、轮次、候选范围或预算，单独定义新版本和公平对照；不要覆盖旧结果或把挑错题补跑混成新全量结果。

`GOAL_NEXT.md`、`RESEARCH_DIRECTION.md`等较早文件保留着历史建议与旧成绩，部分写于T016时期。先以最新用户指令和T021工件为准，不能照旧文重做已完成的基线；本次未修改`GOAL_NEXT.md`。

## 固定基线与已有资产

Qwen3.5-9B，原生thinking显式关闭，实际输出上限16384，上下文131072，原方法流程保留；gpt-6-luna/原提示词/仅评终答/不可答处理一致。终答修订是对同一批raw的后处理，不冒充把新parser接入Agent后重新运行的新控制流程。

| 方法 | 全量1091题 | 固定共同200题 |
|---|---:|---:|
| 官方SD | 628/1091（57.56%） | 114/200（57.00%） |
| 本地legacy SDP | 664/1091（60.86%） | 107/200（53.50%） |
| DocMemo | 644/1091（59.03%） | 119/200（59.50%） |
| DocLens | 未跑全量 | 133/200（66.50%） |

不能用DocLens200题和其他方法1091题直接排名。全部3473条同raw已统一重抽：81恢复、31撤销，仅112条变化文本重评，3361旧有效判分精确复用，0新增生成。原结果、原分和所有成本保留。恢复终答不等于恢复正确答案；最终正确性由同一裁判决定。

关键路径：

- `research/results/T021/run_freeze.json`：实际执行源码、方法依赖、资源和配置摘要；自身SHA256为`473f786543d06845ced459ef6556d50a7d90f21a7502de62776c667b83d2ee0f`。
- `research/results/T021/formal/`：原正式结果、原评分与请求账本。
- `research/results/T021/revision_v2/formal/`：修订后的完整结果、变化明细和评分。
- `research/results/T021/revision_v2/analysis/metrics_new.json`：当前正式统计及可答/NA、单页/多页、共同子集结果。
- `research/results/T021/revision_v2/{freeze,audit,costs,completion,artifact_manifest}.json`：修订冻结、独立核验、增量成本与完成状态。
- `research/results/T021/revision_v2/pilot/`：16次执行小试、真实请求、裁判及释放记录；GPU服务已释放，无在跑全量任务。
- `research/results/T021/revision_v2/{reuse_inventory_summary.json,unresolved_execution_inventory.jsonl}`：3147条明确终答继续复用，326条执行/格式路径分类待处理；该清单不是已决定重跑326题。

基线和小试完成发布点为`b65c6368c2ba1b533379678d21b594e0254817db`，已核对远端`origin/main`包含此提交。本交接及完成发布元数据随本轮后续提交继续推送。

## 下个对话首先核查SDP实际来源

已能确认的本地事实：

1. `src/t021/baselines.py:SOURCES`将`sdp`指向本仓库ROOT，`sd`指向`/home/yzx/doct/artifacts/SimpleDoc`，二者不是同一份代码。
2. T021的SDP实际导入`agent/retriever_agent.py`、`agent/reasoning_agent.py`、`pipeline/groupchat_controller.py`，后续调用`modules/step02_page_retrieval.py`、`modules/step03_target_page_qa.py`及`utils/openai_helper.py`；提示词为本仓库`prompts/page_retrieval_prompt.txt`、`prompts/doc_qa_prompt.txt`。
3. 仓库另有`pipeline/run_simpledoc_plus_chat.py`→`groupchat_plus_controller.py`→`RetrieverPlusAgent/ReasoningPlusAgent`，**T021没有走这个带plus名称的入口**。不能因为冻结清单包含某文件，就认定它实际被调用。
4. 当前标签“SDP/legacy SimpleDoc+”是本地历史实验的称呼；不能据此宣称已经证明对应某个官方SimpleDoc+上游版本。当前origin是`https://github.com/Code-Yan-ZX/mpdoc-lab.git`，只能证明本研究仓库的远端。
5. 首批逐题trace的SDP来源commit为`491f10f635a3ffa403473c9fdbb85107de8ce89d`。55份冻结来源文件的inventory SHA256为`bf991b9b626fa159d851b304bf644d95421aff8dbcd68853b441627bba95d290`，位于`run_freeze.json`的`config.dependencies.sources.sdp`。逐题trace也可能记录`fcac508`或`7924d5d`，因为逐题结束时读取HEAD；这些提交之间相关代码/提示词无差异。追溯以冻结文件摘要为准，不用当前HEAD倒推源码，也不把单题HEAD称为整轮唯一固定HEAD。
6. 原代码历史根提交`2468ba8f92fa10aa2881cf8c366fd1452260030f`中已经包含legacy代码，README仅称SimpleDoc-based；目前仍不能证明导入前的上游URL/commit。下一轮应沿Git历史、入口/文件差异和摘要资源来源补证据，不猜测。

来源核查应形成明确的调用图与版本/资源表：本地legacy、官方SD、带plus入口分别是什么，哪些文件/配置/摘要真正参与T021，哪些历史改动已知、哪些来源未知。先做只读核查，不因命名疑问重跑全量。

SDP本轮使用既有原问题top30候选缓存、最多9个QA页、`max_round=3`；关闭了MaxSim注入/强制top5/预算替换。`max_round=3`是聊天消息上限，不是三次完整QA。16次小试已说明直接加32k或多一次阅读不能视为通用修复。

## 此前创新点的优先级及必要对照

中心问题仍是：**系统怎样确认真正取得了回答所需的事实，并决定继续找页、精读当前页，还是完成回答。** 以下是候选假设，不是已经成立的方法贡献。

| 优先方向 | 触发它的诊断证据 | 必要公平对照 |
|---|---|---|
| 从少量候选原页先取得具体事实，再选用/补读 | 必要页已在候选，但未选入回答输入 | 相同阅读页数、调用/输出预算的普通补读；报告实际图像/tokens/耗时，不能把多读的收益归为策略 |
| 检查事实主体、年份、单位、统计范围与完整性 | 已读出事实但条件混用、错误合并或计算 | 两组相同页面、相同事实，一组普通合并，一组条件检查；保留原正确题和NA |
| 真正的页内精读、表格行定位、裁剪/放大 | 页已输入，但具体事实没有读出 | 验证局部图确实生成并送入reader，避免全页fallback；匹配读取预算 |
| 少量可靠跨页关系 | 必要页在候选外或明确引用关系未利用 | 表格→脚注、正文引用→条目、续表→前后页等；稠密元素图暂靠后 |

T020多数缺口属于“候选已有而未选入”，不能说成模型已经读过却没读好。T020的oracle说明存在可补必要事实空间，**自动Q/G/C尚未证明机制独立有效**。T017的约束补读未胜过普通补读；不得重复把提示式覆盖检查、增加工具/agent或修格式包装成已验证创新。

T013裁剪/放大没有真正执行，不能作为该方向无效的证据；T012有页图映射问题，相应SLEUTH效果结论暂停。标注页未命中也不等于事实不可达，要查原文及替代事实链。较早文献笔记仅作线索，正式提出新颖性前需再核一手论文/官方实现，不提前声称“首次”或SOTA。

## 实际推进顺序

1. **核清SDP来源与现有实现边界。** 固定T021-v2作为当前对照，来源核查不修改旧成绩。
2. **完成已有72题诊断。** `research/results/T021/diagnostic/`中的`cohort.jsonl`、`worksheet.jsonl`、`freeze.json`已固定72题，但全部尚未完成原文事实复核；按“找页→选页→读事实→用事实”逐项定位，执行/格式故障单列。v2映射见`revision_v2/diagnostic72_revision.jsonl`与`diagnostic72_summary.json`。成员/顺序不改，不重跑四方法。
3. **根据诊断选择一个最有希望的改动。** 固定小开发集与同预算/同证据控制，真实模型小试，保存页面、原始事实、输入图、轨迹及成本；别同时堆多个模块。
4. **冻结方法后在本轮未参与调参的固定样本确认。** 检查增益复现及原正确题退化，保留NA；已查看的开发案例不能冒充独立确认。
5. **确认通过才做新方法1091题与必要消融。** 不为追涨分反复改基线，不把T020那60题反复调参后当有效性证明。

T021小试的6个预留确认case没有运行。MMLongBench此前已被多轮开发使用，不能把这个数据集整体称为独立held-out；需要时再设计独立样本/第二数据集确认。所有正式正确性统一gpt-6-luna原提示词，自己或子代理只做机制核查、不充当准确率裁判。

## 可直接给下个对话的开场说明

请接续`research/reports/T021_next_dialogue_handoff.md`。T021-v2基线已接受并推送，不重跑基线。先核查SDP实际调用的本地legacy代码、带plus入口、官方SD之间的来源和差异，分清已证实与未知；随后复用已有72题轨迹和原PDF定位找/选/读/用瓶颈，结合此前候选原页取事实、事实适用检查、精读和可靠关系扩展的讨论，选择一个方向做同预算小规模验证。保留全部旧结果，通过独立确认后才扩全量。
