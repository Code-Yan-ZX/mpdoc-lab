# T017：保留 legacy 首轮的问题约束驱动证据补全

- 状态：**PARTIAL；正式 240 题结果、判分、扩样决定与最终交付均 pending。**
- 来源：用户授权 [GOAL_NEXT.md](../../GOAL_NEXT.md)，按[预登记协议](../protocols/T017_evidence_completion.md)执行。
- GPU：启动记录为 GPU0、Qwen3.5-9B 单服务；正式总耗时、服务释放与资源清理 pending。
- 本轮代码提交及 push：pending；逐版本源码指纹保存在配置和快照中。

已完成可运行原型、真实三版 smoke、容量与边界检查，以及少量原 PDF 事实核查。**目前只证明补读接线真实可运行；尚未证明约束策略超越普通补读或改善准确率。** 原页检查同时发现真实缺操作数、合法页号下的错页引文、无关新增事实及控制状态截断。本报告骨架不以这些手选案例替代正式效果评估。

## 设计与比较口径

固定使用 T015 原 240 题开发样本：186 可答、54 不可答；107 单页/无标注页可答、79 多页可答。自动文本规则标记 calculation 42、comparison 31、other 167，属于预定义诊断分组，不是人工穷尽的问题类型标注。固定名单及来源哈希见 [manifest.json](../results/T017/manifest.json)，各臂始终以相同 240 题为分母。

| 臂 | 已固定的实际行为 |
|---|---|
| A | 原始 T002-R2 legacy SimpleDoc+，保留原 final_answer，包括历史 list 型 query_update；不以 T015 固定 top-5 或后来的 verifier 版本替代。 |
| B | 从同一 legacy 首轮出发，普通迭代补读；重看初始原图建立事实状态，再用普通信息缺口更新查询。 |
| C | 相同起点及执行器，状态明确主体、年份、指标、单位、统计口径、运算与必要操作数，针对缺失条件更新查询。 |

初始页由 R2 **第一次 retrieval 的前 9 项**重建，之后按原 renderer 去重、排序并过滤越界。6 个零页样本和 6 个 list 答案全部保留。历史原预测和日志可核，但现存 AG2 缓存没有一条通过原请求/答案/图片的严格匹配；240 题原始 QA raw、usage、finish_reason 等未知字段保持 null，不能记为零。[缓存核查](../results/T017/legacy_cache_recovery_summary.json)

B/C 同用 Qwen3.5-9B、缓存页面摘要、150dpi 原图、temperature 0.1、top_p 0.001、repetition_penalty 1.05、关闭 thinking。固定两次补读，每次至多 2 个新页，累计至多 13 页；最多 5 个增量逻辑调用：grounding 2×2,400、selection 2×1,000、统一 final 2,000，合计输出上限 8,800 tokens。控制器成本包括在双方预算内；相同上限不表示实际输入 tokens、输出 tokens、图片呈现或延迟相等。

两臂的 next_query 都实际进入全文缓存摘要 BM25 排序，再与旧 top-30、已读邻页合并，最多展示 50 个未读候选，每页摘要最多 500 字符。这是摘要补检索，不是重新运行 ColQwen；缺摘要页仍不可见。最后一批新页由统一 final 原图调用读取。候选耗尽仍生成 final；would_stop 仅作记录，不主张自适应停止或在线省算力。

统一修订门要求新读页上的事实及支持页引用，否则保留 A 原值。它检查页号范围和非空引文，**不认证引文真实或与答案相关**；也可能挡住只需重算初始页事实的修正。B/C 共用此门与最终提示，不能从本比较归因其独立贡献。

## 真实 smoke、版本与异常

同一 6 题为 1041、0166、0111、0008、0022、0001，每版各 12 条 B/C 轨迹。版本修复依据接口错误，未按正式 B/C 分数调参；失败版本、原始输出、源码快照及成本全部保留。[版本历史](../results/T017/version_history.json)

| 真实版本 | 中间格式失败 / 48 | length / 60 调用 | 观测及处理 |
|---|---:|---:|---|
| v1 | 22 | 13 | 另有 13 条原始未读页事实引用、2 条非法支持声明。保留在 smoke_v1；两臂同加选页 regex 契约。 |
| v2 | 12 | 0 | 中间失败包括 7 次候选外选择、5 次状态字段类型错误。保留在 smoke_v2；两臂统一三阶段结构输出契约。 |
| v3 | 0 | 0 | 候选页/附图页约束和原 JSON 类型约束生效，68 张唯一原图重新渲染 SHA 一致；保留原始生成在 smoke_v3。 |

各版统计直接来自对应目录 audit.json；以上不是准确率。v3 的合法页号部分来自结构输出约束，不能包装为事实 grounding 改善。虽然语义提示、预算及策略未改，结构约束仍可能改变生成分布，必须作为双方共同实验条件披露。

独立容量探针成功输入 13 张 150dpi 图片，包含 top-30 外页面；模型返回首标签 1、末标签 13、数量 13。它没有输入 benchmark 问题或答案，只验证容量与标签顺序。[容量证据](../results/T017/capacity_probe.json)

3 个边界样本（零初始页 0071、list 答案 0579、池外费用 1010）也完成真实调用。boundary_v3 的 25 张唯一原图 SHA 全部重渲染一致，但存在 **1 次中间格式失败及 1 次 length**；C 为 1/15 调用截断，超过 5%，该小边界集合的分臂质量门为失败。不能把“结构可执行”写成“所有检查通过”；正式 240 题质量门及是否扩 1,091 仍 pending。[边界审计](../results/T017/boundary_v3/audit.json)

## 原 PDF 机制核查

六道历史失败/比较题及 smoke 初始证据的核查见 [T017_source_cases.md](T017_source_cases.md) 与 [source_diagnosis.json](../results/T017/source_diagnosis.json)。以下均是人工式事实核查，**不是准确率裁判**；物理页与印刷页脚分开记录，PDF/图片及逐条轨迹均有 SHA。

**纠正 T016 的 Nike 归因。** mmlb-1041 标注 p59 虽在 top-30 外，但初始 p34 的收入 44,538 减 p36 毛利 19,962，已经得到成本 24,576；p61 有存货 6,854/7,367。legacy 原答案已据此算出 3.46。因此不能再说“三策略都拿不到分子”，也不能用标注页缺失证明事实不可达。T015 operator/generic 还存在 p36+p88+p61 的池内替代链；历史产物保留，本轮明确修正推断。

v3 的 1041-C 实际补读 p59/p60、p1/p20。p59 给出成本直接来源，却没有补上原本不可得的数值。更严重的是，首轮将毛利引到物理 p34（实际 p36）；补读后及最终将两年存货引到新 p59（实际原已读 p61）。页号合法、数字真实仍可构成错页引文。最后未请求修订，所以此例不证明错误修订被门接受。[v3 原页核查](../results/T017/smoke_v3_source_checks.json)

mmlb-0166 的原 p30 已有总 base 4,021、智能手机问题 base 2,875、Yes 38%。基于 base 的估算为 38%×2,875/4,021≈27.17%；使用已舍入的 72%×38%则得到 27.36%。v3 C 新读 p31/p32/p36/p39 是媒体可信度、新闻偏好、广播及网络访问频率，没有新增缺失手机操作数，最后保留 A。该例仍有分母/舍入口径问题，不能归因成召回缺页；缺少 calculation 对象也意味着没有执行代码算术检查。

首版另外核实：0008-C 新 p11 的“85% 民主党人认为经济制度偏向强势利益”是真事实，却与 2024 投票缺口无关；0001-B 将初始 p19/p20 称为新读页，0001-C 理由指称 A 将两组等同，但 A 实际分别列 795 和 1,051 后比较。它们均未接受修订；这些负面语义证据不会随格式修复而被删除。[首版四条核查](../results/T017/smoke_v1_case_checks.json)

**1010 是真实缺操作数与输出预算失败的组合。** A 初始 p69 等 8 页有资产 19,845、资本化软件 376、摊销 204，却未取得费用 998；p37/p47/p70 均在原 top-30 外。B 首轮读 p47，下一状态已记录 998；C 首轮读 p70，下一 grounding 的原始输出也已正确提取 998、FY2019、百万金额与表头依据。C 随后枚举大量损益项目，至第 20 条事实时达到 2,400 tokens、JSON 未闭合；代码保留旧状态并回退原问题。这支持**截断/格式造成已提取事实未进入接受状态**，不支持“模型没读出 998”。之后 C 补 p47，最终两臂都引用相关新 p47 和旧 p69，提出 998/19,845≈0.0503。[独立原页与 raw 核查](../results/T017/boundary_1010_source_check.json)

p47 的分子是 2019 年 Product development 费用，p69 是同一合并主体、年末、百万金额的资产；初始 p77 解释未资本化开发费用进入 Product development。将此科目操作化为 R&D 分子仍须说明会计映射条件。此例表明两臂都可能补到相关事实，**不能证明 C 独立优于 B**；0.0503 仅作为后续官方 judge 输入，未在此自行判分。

## 共同算术修复与生成谱系

v3 原算术核验将 Nike 的 3.46 与未舍入结果 3.456297 按 1e-6 比较，错误地拒绝题目要求的两位小数。仅共同 `check_calculation` 增加按模型报告小数精度的 ROUND_HALF_UP 核验；其它引擎 AST、语义提示、模型解码、页数/调用/token 预算不变，16 项 CPU 检查通过。[变更证明](../results/T017/arithmetic_reprojection_proof.json)

修复交接时正式生成进程已经启动，因此保持同一已加载原源码的进程继续生成，不重启或重采样。原始生成保存在 smoke_v3、boundary_v3，正式完整原始生成将保存为 study_generated；三者在正式 B/C 判分前统一从同一 raw 做 CPU 投影为 smoke、boundary、study。配置分别绑定生成源码与后处理源码，原 prompt/raw、query、页面、状态、usage、finish、缓存和实耗时间不变。正式 study_generated→study 的完整谱系核查仍 pending。

已完成的 CPU 投影新增模型调用 0；smoke 的 12 条答案均未改变，boundary 的 6 条中允许 2 个原本提出的 0.0503 修订，分别属于 1010-B/C。已逐条验证这些模型 payload 未变；不能把后处理改变的答案称为重新生成、在线节省或新增实验观测。[smoke 投影](../results/T017/smoke/reprojection.json)、[boundary 投影](../results/T017/boundary/reprojection.json)

reported_precision_rounding 只核算模型报告的精度，不认证题目指定精度、操作数来源、会计/统计口径、单位、答案文本一致性或事实相关性。1010 原题没有指定小数位，0.0503 为比值四位小数、相当于 5.03%；这个数学关系不替代正式裁判。物理成本必须按原始生成来源去重，不能把投影目录里保留的 physical_request 标记再累加一遍。

## 正式 240 题结果：全部 pending

固定裁判为 `gpt-6-luna`，沿用 `evaluation/evaluate_responses.py` 原提示、包含不可答题；复用判分须匹配 doc_id、原问题、evidence_pages 与相同预测。不得修改 evaluation，也不由本报告作者或子代理补判。

| 正式交付项 | A | B | C / 对比 |
|---|---|---|---|
| 完整固定 240 题及判分身份核对 | pending | pending | pending |
| 总正确数 / 240、准确率 | pending | pending | pending |
| 可答 / 不可答、单页 / 多页、calculation / comparison | pending | pending | pending |
| 错误→正确、正确→错误 | — | pending | pending |
| C−B 主比较，B−A / C−A 次比较，配对 CI / McNemar | — | — | pending |
| 错误拒答、格式、截断、预算耗尽、请求/接受/拒绝修订 | — | pending | pending |
| 新页事实增量、召回/读取/口径/计算/拒答机制 | — | pending | pending |
| 实际 tokens、逻辑/物理调用、缓存、页/图片呈现、时间 | 历史未知项不填零 | pending | pending |
| 原 PDF 改善/伤害及 B/C 胜负案例（最多 10 个） | — | pending | pending |

配对统计固定 100,000 次 bootstrap、seed 20261017，并报精确 McNemar；分组和多比较为未校正的探索性分析。扩 1,091 必须同时满足质量门、C−B≥2pp 且 95% CI 下界>0、C−A≥0、可答 C−A≥−1pp。**继续/修订/停止结论 pending，不能以 smoke 成功或手选案例触发扩样。** 当前样本反复开发使用，不称为独立 held-out，也不据此声称 SOTA。

## 旧 legacy 优势的次要观察

全量 1,091 题保存的选页列表中，legacy/官方超过 30 项为 8/97，含重复为 16/110，含无效页为 12/70。旧 parser 取第一次标签及其中所有数字，思考中的标签可引入年份/解释性页码。两个 renderer 都排序去重，但提示仍可接收未排序标签；按 wrapper 推导的顺序风险为 509/405。保存列表长度不等于实际读图数；legacy 截前 9 项，官方 wrapper 没执行 launcher 中 max_pages=10 的切片。检索请求输出上限还分别为 4,096/32,768，摘要和候选流程也不同。[逐项可复算证据](T017_source_cases.md)

这些因素尚未直接消融，不能归因摘要密度或某一 parser 缺陷造成全部优势。官方 SimpleDoc/DocMemo 尚未同 judge 完整重评，不能用历史 GPT-4.1 顺序声称当前本地排名。本轮没有将 T012/T013 无效的历史干预作为页内精读无效证据，也未并行扩大第二数据集或 1/3/5/8 轮质量曲线。

## 复现与待完成交付

代码说明见 [src/t017/README.md](../../src/t017/README.md)。下面列出已有及待完成的复算入口；命令清单本身不是执行完成的证明。

```bash
TASK_PY=/home/yzx/doct/artifacts/envs/mpdoc/bin/python
python3 -m unittest src.t017.test_engine -v
"$TASK_PY" src/t017/inspect_source_cases.py
"$TASK_PY" src/t017/check_smoke_sources.py
# 已归档轨迹先恢复/校验；正式目录须实际齐全后执行后续命令：
python3 src/t017/archive.py --restore
python3 src/t017/archive.py --verify
"$TASK_PY" src/t017/audit.py --rerender
"$TASK_PY" src/t017/analyze.py
python3 src/t017/select_case_checks.py
"$TASK_PY" src/t017/independent_audit.py
```

正式判分/指标、最多 10 题源核查、所有版本与投影去重成本、最终质量/扩样门、独立完成审计、GPU 释放、STATUS/USER_DIRECTIVES 终态、commit 和 push **均 pending**。全部满足后才能将 T017 与用户 goal 标记完成；不存在需要用户补充信息的常规执行问题。
