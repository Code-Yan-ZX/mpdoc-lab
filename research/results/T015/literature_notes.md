# T015 相关工作与创新边界

核查日期：2026-10-16。下表优先使用会议论文集／ACL Anthology；arXiv 的作者接收声明与官方论文集分开标注。差异列是基于这些论文的定位判断，**不是“尚无人做过”的证明**；没有修改冻结的实验协议或源码。

| 工作与一手来源 | 可确认发表状态 | 已有内容；T015 需要建立的差异 |
|---|---|---|
| [Sufficient Context: A New Lens on Retrieval Augmented Generation Systems](https://proceedings.iclr.cc/paper_files/paper/2025/hash/33dffa2e3d2ab74a783d1a8c292f66d9-Abstract-Conference.html) | **ICLR 2025 主会**，官方论文集确认。 | 已提出上下文充分性评估和由充分性引导的选择性回答／拒答；T015 只能进一步检验**不同问题操作的覆盖条件及未读页改变答案的风险**，不能把“判断充分性后拒答”写成新贡献。 |
| [DocLens: A Tool-Augmented Multi-Agent Framework for Long Visual Document Understanding](https://aclanthology.org/2026.acl-long.1234/) | **ACL 2026 主会 Long Papers**，Anthology 确认；与 2024 年医疗文本评价的同名 DocLens 不同。 | 已包含文档到页内视觉元素定位、答案采样与裁决，并报告不可答题优势；T015 的候选差异是**对全量计数／极值所需集合覆盖的控制**，而非更多 agent、裁剪或一般答案验证。 |
| [Doc-V*: Coarse-to-Fine Interactive Visual Reasoning for Multi-Page Document VQA](https://aclanthology.org/2026.acl-long.2129/) | **ACL 2026 主会 Long Papers**，Anthology 确认。 | 已有主动选页、结构化工作记忆、序贯证据聚合及模仿学习／GRPO；T015 当前是**冻结 reader 下的操作覆盖提示控制实验**，不是首次主动获取或记忆，也尚未训练新策略。 |
| [SLEUTH / Resolving Evidence Sparsity: Agentic Context Engineering for Long-Document Understanding](https://openaccess.thecvf.com/content/CVPR2026/html/Liu_Resolving_Evidence_Sparsity_Agentic_Context_Engineering_for_Long-Document_Understanding_CVPR_2026_paper.html) | **CVPR 2026 主会**，CVF 官方论文条目确认。 | 已通过多 agent 从粗到细整理文本／视觉线索并构造证据密集上下文；T015 必须证明**控制遗漏证据风险**有独立价值，不能把证据整理、多 agent 或紧凑上下文作为核心新颖性。 |
| [HALT: Verification-Aware Stopping for Retrieval-Augmented Search Agents](https://arxiv.org/abs/2608.02009) | arXiv v3（2026-08-28）**作者声明已接收 EMNLP 2026 Findings**；本次未查到对应官方 Anthology 条目，不能写成已由官方论文集确认，更不能写成主会。 | 已用逐 hop 的 claim–evidence 匹配决定停止，也区分问题生成 claims 与 gold claims 诊断；其[方法及限制](https://arxiv.org/html/2608.02009v3)明确 claims 在搜索前固定，T015 可检验**随观测更新的计数对象／比较候选集合和未读页风险**是否比通用 claims 覆盖更有效。 |
| [Demystifying Deep Search: A Holistic Evaluation with Hint-free Multi-Hop Questions and Factorised Metrics / WebDetective、EvidenceLoop](https://proceedings.iclr.cc/paper_files/paper/2026/hash/9a27f07ee41dd59d527062e045c16353-Abstract-Conference.html) | **ICLR 2026 主会**，官方论文集确认。 | 已分开衡量搜索充分性、知识利用和拒答，并用证据跟踪／验证改进搜索；T015 的分项指标是必要验证手段，**这种分解评价本身已有先例**，需增加视觉长文档中的操作覆盖机制证据。 |
| [DocNavRAG: Document-Structured Graph RAG with Stateful Evidence Construction for Complex Document Question Answering](https://arxiv.org/abs/2608.01565) | 一手页面确认 **2026-08-03 预印本**；本次未确认顶会接收。 | 已将文档层级／跨区域关系用于导航，维护证据状态并检索至充分；T015 不能宣称首次“结构化证据状态＋充分性驱动检索”，候选差异仍须落在**操作对应的集合闭合条件**。 |

**最需要正面对比的是 HALT。** “有支持事实”与“所需支持都覆盖”之分已经存在，动态证据状态也已有先例；更窄的待检验假设是：对 count／enumeration／argmax 等操作，当前答案即使得到若干正确引用，仍可能被未读候选中的一个新对象或更优值改变。与固定预期事实清单相比，显式维护候选集合的开放／闭合状态、按这种风险选页，是否能在相同预算下减少过早回答，同时保住可答题准确率，才是这里值得验证的差异。HALT 对固定 claims 的限制支持这一比较方向，但不能据此断言它或其他方法无法表达同类要求。[HALT 方法与限制](https://arxiv.org/html/2608.02009v3)

目前应称为**创新候选与诊断实验**：T015 通过 O0/O1 对 F0/F1、G1、C1，隔离操作提示、通用充分性、事实清单和答案整理；C1 是 HALT 启发的提示对照，**不是官方 HALT 复现**，不能据它宣称超过 HALT。共享 QA 观测和调用预算是实验控制，不是方法创新；当前仍生成全部三轮轨迹，不能把缓存命中或离线前缀选择写成在线加速。

若要形成论文贡献，后续证据需显示收益集中在遗漏对象、未检查竞争者、缺失操作数等可核验案例，而不仅是更频繁拒答；还需将“当前证据不足”与“全文不可答”分开。候选 top-30 或 9 页预算耗尽均不能证明全文集合已经闭合。当前提示没有校准的数值风险输出，也没有学习到的新控制器，因此暂不能宣称风险校准、理论保证或训练方法贡献。
