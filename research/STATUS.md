# STATUS

**T104 Project B MinerU 解析器（2026-12-20）** 在 `/DataDisk1` 独立环境上完成 MinerU2.5 对行级 46 题证据页的解析（46 页、200 dpi、47.5 分钟、62 秒/页）。用与 POTATR 相同的 Qwen3.5-9B 行/列选择 prompt，MinerU 臂 **10/46** 对 POTATR **7/46**，3 胜 0 负（`PMC10572221__table2__diff_col5` 由无值变为精确 1.878，另两题 `PMC10178809_manual_3952416b` 变体）。但预注册 gate 要求 **+5 题**且 **≤2x 页成本**；实测 **+3**、**2.4–3.5x**（POTATR 17.7–25.5 秒/页，100 dpi CPU；MinerU 62 秒/页，200 dpi GPU）。两项均未过，按计划保留 POTATR 为默认解析器，MinerU 作为高质量回退，不扩到求和/过滤集。失败分解：20 `rows=None`（10 题标注页全越界、10 题选择失败）、8 有行无值、8 错值（2 个差值为负而 gold 为正）、10 对。逐题结果 `research/results/T104/pubtables_cell_mineru.json`，配对汇总 `mineru_rowcell_summary.json`。详见 T104_report.md 的 Project B 小节与 DEVIATIONS。

**T104 MinerU 独立环境建成（2026-12-20）** 按用户指示把解析器实验放到其他数据盘：`/DataDisk1/yzx/doct/artifacts/envs/mineru`（5.6GB，Python 3.12.8，torch 2.6.0+cu124，torchvision 0.21.0，transformers 5.27.1，hub 2.8.0，mineru-vl-utils 2.1.0）。`torch.cuda.is_available()` 为 True，4090 上矩阵乘验证通过（驱动 535 以 CUDA 小版本兼容运行 cu124 轮子）。pip/HF/TMP 缓存均在 `/DataDisk1/yzx/`；仓库与结果仍在 DataDisk2。单页 smoke（`PMC10572221` p6–p7，即行级失败题 `PMC10572221__table2__diff_col5`）完整抽出 Table 2：单变量 Volume CR HR 4.031、逐步选择后多变量 2.153，4.031−2.153=1.878 与 gold 一致；POTATR 该题此前无值。详见 `research/ENV.md`、`src/t104/mineru_smoke.py`、`research/results/T104/mineru_smoke.json`。

**T104 环境与解析器边界（2026-12-19）** `mineru-vl-utils` 安装会把 torch 升到 2.6、huggingface_hub 升到 2.8，破坏 torchvision/transformers；已恢复 T061 env（torch 2.5.1+cu121 / torchvision 0.20.1 / transformers 5.3 / hub 1.3 / peft 0.22，import 验证通过）。MinerU2.5 的 transformers 后端要求 torch>=2.6、transformers>=5.10，必须建独立环境（约 8–10GB），不可原地升级 T061 env。详见 `research/ENV.md`。

**T104 学习式操作选择（2026-12-19）** 由 T090 干净跨页表生成 1,573 道合成题（1,104 训练/469 测试，277/118 文档；lookup/diff/ratio 模板），Qwen2.5-VL-3B LoRA 学习从问题 + 闭集角色/行标签中选择 `{row, role_a, role_b, op}`。留出前 52 题 **52/52（100%）**，完整 469 题评估因耗时停止。统一行级 schema（同列两行）由 PubTables-QA 金标单元格生成 2,354 训练/433 测试（82/35 文档）；3B LoRA 留出 107/120（89.2%），但零样本迁移到 46 道自然金标题仅 13/46（28.3%），低于提示计划（15/46）。合成监督在分布内有效，自然迁移受标注/格式约定限制。进一步用金标网格反查能复现答案的行列操作，仅 20/46 题可唯一匹配（16 训练/4 测试），自然行级监督数据不足，无法在本基准上做 in-domain 微调。见 `T104_next_phase_plan.md`。

**T104 论文一致性审计（2026-12-19）** 对论文初稿逐项核对提交结果：财务 24/25（dev 20/21 + held-out 4/4）、配对 VLM 14/15 对 1–2/15、金标页 2/21、schema 消融 20/21；受控表触发 552/564（+16/0）对 always 537/564（+16/15）；PubTables 序统计 23/30 对 1/28、行级 7/46 对 2/36、求和闭合 4/4（100% 精度，10% 覆盖）、过滤聚合 2/80（条件 schema 1/40）。修正了初稿引言与 §7 中残留的 7/20 与 4/4/16 旧数字。操作族层级与全部边界已一致。当前阶段证据已完整；下一阶段需版面感知解析、学习式 schema 归纳与全集统计区间。

**T104 学习式 grounding 试点（2026-12-19）** 合成 408 条训练（5 家公司）/93 条留出（3 家公司）行项 grounding 题：Qwen2.5-VL-3B LoRA 93/93（100%），Qwen3.5-9B zero-shot 也 93/93。行项 grounding 可学且便宜，但任务太易、无区分度；真正未解的是模板/操作归纳（自由形式 8/21 对约束式 24/25）与行 grounding（35%）。论文初稿 `research/paper/T104_draft.md` 已提交。见 `T104_report.md`。

**T104 论文初稿（2026-12-19）** 写入 `research/paper/T104_draft.md`：以「缺失证据的可恢复性由可验证义务决定」为科学问题，OCTA（义务模板编译 + 文档闭集 grounding + 闭合检验 + 定向补读）为方法，三条独立证据线（受控跨页表 552/564 对 always 537/564；财务编译器 24/25 对配对 VLM 1–2/15；PubTables 序统计 23/30 对配对 VLM 1/28）加操作族层级与一般语义缺失边界。所有数字经审计；求和闭合策略物化为 `pubtables_sum_policy.json`（4 答 4 对，precision 1.0，coverage 0.2）。下一步：学习式义务编译器、行结构修复、按论文骨架扩量。

**T104 操作族层级（2026-12-19）** 全 362 篇 PubTables-QA 上的操作族精度：列序统计（最大/次大/最小及其比）**23/30（76.7%，去重）**；行级单元格差/比在全候选 46 题上 **7/46（15.2%，配对 VLM 2/36=5.6%；前 20 题较易为 35%）**；整列求和 **4/20（20%，配对 VLM 0/18）**，闭合子集 4 答 4 对（100% 精度）。列 grounding 可靠，行 grounding 与网格完整性是瓶颈。财务 24/25（96%）；受控跨页表触发 552/564（+16/0）。下一步：行 grounding 的更强校验、filtered aggregate、闭集求和的覆盖恢复、论文。见 `T104_paper_claims.md`。

**T104 独立任务稳健序统计结果（2026-12-19）** 全 362 篇 PubTables-QA 上，把"最大/次大"模板推广到全部极值操作（最大−次大、最大−最小及其比值）：top-2 19/23（82.6%）+ extremes 23/30（76.7%），去重后唯一序统计集 **23/30（76.7%）**（top-2 是子集，重复值一致）；同一 VLM 在 28 题上的配对基线 **1/28（3.6%）**。这是独立自然任务上稳定的大幅优势，且操作不要求完整列。整列求和仍受闭合覆盖限制（4 答 4 对，20% 覆盖）。财务编译 24/25（96%）；受控跨页表触发 552/564（+16/0）。下一步：filtered aggregate / cell lookup 提高覆盖；缺失行检测与再获取；论文证据链。见 `T104_paper_claims.md`。

**T104 扩量结果（2026-12-19）** 已从 PMC OA 下载全部 362 篇 PubTables-QA 文档（319 新 PDF，763MB，余 43 篇在 T093）。全文档集上"最大/次大差或比"跨页列义务模板 **19/23（82.6%）**（43 篇试点 8/11=72.7%），VLM 金标页 1/20（5%）。整列求和在 20 题上：无闭合 4/20；列身份+行范围 6 答 4 对；再加按列 token/网格一致 4 答 4 对（precision 100%，coverage 20%），其余 16 弃答。跨任务证据：财务 24/25（96%）、PubTables top-2 19/23（82.6%）、受控跨页表触发 552/564（+16/0）。下一阶段：求和覆盖率（列身份/行范围/网格完整性的更强校验）、把模板扩到 filtered aggregate 与 cell lookup、论文。见 `T104_report.md` / `T104_synthesis.md`。

**T104 独立任务更正（2026-12-19）** PubTables-QA 求和闭合在 20 题上被证伪：11 答、4 对（precision 36.4%）、9 弃答；7 个网格通过"页面 token 与网格值数量一致"却选错列或行范围（58 vs 82、4,172 vs 4,338、3,286,336 vs 1,445）。12 题的 4/4 是小样本假象，已更正。稳健的独立自然结果仍是"最大/次大差或比"模板 8/11（72.7%）对 VLM 1/20（5%），因为该操作不要求完整列且列名明确。下一步：列身份（表头与问题命名严格匹配）与行范围（子集/排除）验证，然后才是完整列聚合。财务编译 24/25（96%）不变。见 `T104_report.md`。

**T104 独立自然任务的闭合结果（2026-12-19 凌晨）** PubTables-QA 本地 43 篇/462 题上：VLM 金标页 1/20（5%）。POTATR 网格 + 表头 grounding 的 "最大/次大差或比" 模板 8/11（72.7%）；整列求和逐页对齐后 4/12，加入"按列 x 范围比较页面数字 token 与网格值"的闭合检验后，回答 4 题全部正确（precision 100%），8 题弃答——把 4 个近误（与 gold 差 <1%）转为弃答。财务义务编译器 24/25（96%）。跨任务证据已具备：可验证义务 + 闭合 → 高精度；无闭合的完整列运算会产生自信错误。正在把闭合检验扩到 20 题以估计覆盖率/精度。见 `T104_report.md` 与 `T104_synthesis.md`。

**T104 独立自然任务（2026-12-19 凌晨）** PubTables-QA v3 test 本地有 43 篇 PMC 文档、462 题（共 362 篇/2086 题）。同一 Qwen3-VL-8B 在金标证据页上仅 1/20（5%）。用 POTATR 学习式表格解析 + 表头闭集 grounding + 跨页值合并：(a) "最大与次大值之差/比" 模板 8/11（72.7%，确定性数值匹配）；(b) "整列求和" 在全表列索引下 0/12，改为逐页表头对齐后 4/12，其余 4 个与 gold 相差 <1%（缺单元格/缺行）；(c) 单元格级完整性证书会弃答 4 题但不识别缺行，parser-agreement 计数受多列重复赋值干扰（mismatch 为负）。结论：在独立自然任务上，对解析噪声稳健的序统计义务有大幅优势；需要完整列的求和仍受"网格完整性"限制，下一阶段需按列 x 范围做 token 对齐的闭合检验。财务义务编译器仍为 24/25（96%）。见 `research/reports/T104_report.md` / `T104_synthesis.md`。

**T104 方法定型与证伪（2026-12-18 深夜）** 义务编译器已完全自动化：LLM 从 25 个模板中选题 21/21（别名归一后），在语句页行项闭集上 grounding 20/21，执行后开发集 20/21（95.2%）、预注册 held-out 4/4；全自动管线 held-out 4/4。关键消融：同一 VLM 给金标页仅 2/21（9.5%），但给同一页 + 精确行项标签与公式后达 20/21，说明缺失的关键是义务 schema，而非感知或检索；自由形式 LLM 编译仅 8/21。自然一般 QA 的 typed closure 优势被确认池证伪（enumerate T 开发 1.00 → 确认 0.41；holistic H 在 lookup 0.77/prec 0.85、enumerate prec 1.00 更稳），已降级为探索性负结果。稳定结论：可验证的结构/领域义务（跨页表证书、财务公式模板）可恢复缺失证据；无义务的语义缺失不可恢复。见 `T104_synthesis.md`。

**T104 关键进展（2026-12-18 夜，PARTIAL）** 研究主线收敛为「缺失证据的可恢复性取决于可验证义务，而非语义相关性」。受控跨页表格（564 篇）：结构证书触发扩读 552/564（+16/0，1,350 词），无触发 always 537/564（+16/15，25,330 词）；独立 112 篇上触发 108/112（+3/0，440 词）对 always 106/112（+3/−2，5,884 词）。自然财务比率：可复用义务模板 + 文档行项 grounding 编译器在 21 道开发题上 20/21（95.2%），4 道预注册 held-out 题 4/4，合计 24/25（96.0%），与逐题手写公式库相同且无需逐题工程；自由形式 LLM 编译仅 8/21（38.1%），VLM 端到端 top-2/top-6 为 1/15、2/15，给金标页也仅 2/21（9.5%）。一般长文档 QA 的边界仍为负：零样本定位=检索序、删除训练定位器 hit@3 19.1% 低于 next-3 43.6%、k=2 优于 k=3/6、全文 QA 27.5%。下一阶段：扩展义务模板覆盖与跨数据集确认，并把约束式编译器作为方法核心。见 `research/reports/T104_report.md` 与 `T104_synthesis.md`。

**T104 阶段进展（2026-12-18 晚，PARTIAL）** 自然文档（MMLongBench，40 dev 题）上，证据缺失的零样本/学习式定位全部失败：typed/generic 查询规划 cov@5 53.7/57.6 对 raw 55.0，均低于 ColPali 62.1 与 hybrid 63.0；contact sheet recall@5 0.36 对 ColPali 0.72；删除探针的 withhold 页命中 12/24，恰等于 next-3 ColPali，自身 BM25 搜索串仅 7/24；83 篇文档训练的 Qwen2.5-VL-3B LoRA 删除定位器 test hit@3 19.1%，低于 next-3 43.6% 与 BM25 35.1%，仅略高于随机 17.0%；map-reduce 逐页支持 31.2% 对联合 top-2 44.0%。页预算消融给出稳定现象：k=2 30.0% > k=3/6 25.0%（lookup 44.0% 对 37.5%），更多相关页反而有害。受控跨页表格侧得到清晰正结果：同一扩读/回搜算子在无触发时（always）452 篇上 13 胜 13 负、19,446 增词；结构证书触发时 13 胜 0 负、910 词；独立 112 篇上 3 胜 0 负 440 词对 always 3 胜 2 负 5,884 词。结论：缺失证据的可恢复性取决于是否存在未满足的结构义务，而非语义相关性；无差别扩读是非单调的。gpt-6-luna 凭证已从 node01 恢复。见 `research/reports/T104_report.md`。

**当前阶段（2026-12-18，T104，RUNNING）** 用户下达新长期 Goal：研究部分可观测长文档中「模型如何发现自己尚未观察到的必要证据并主动高效恢复」。保留 T091–T103 与论文初稿，不以其为主要目标。已完成 Phase 0 冻结数据诊断（无新模型调用）：V1/V2 标注 + T008 ColPali 排序 + gpt-6-luna 历史判分，837 题可答。ColPali 全证据覆盖 @1/@3/@5/@10 = 33.7/55.2/62.6/75.3%；覆盖时正确率 54.9%（n=466）对未覆盖 14.0%（n=371）。按 V2 任务类型：count 覆盖@3 40.2%、正确率 22.7%；enumerate 54.2%/38.3%；lookup 63.8%/51.2%；derive 69.0%/15.5%、compare 68.8%/35.9%（后两者即使覆盖也低，属推理受限，不作获取目标）。文本 BM25 与视觉互补：并集 @3 62.8%、@10 83.4%。金标证据空间紧凑（count 中位 span 2 页，enumerate 中位 1 页），瓶颈是定位而非通读。朴素结构线索（相邻页、页码引用、题注交叉引用）在自然文档上很弱，H2 需更强结构抽取。已预注册 `research/protocols/T104_evidence_completeness.md`，Phase 1 冻结 229 题分层样本（dev 144/confirm 85，按文档切分），对比 raw question、generic rewrite、typed obligation planner 三臂的 BM25 覆盖；planner 正在 GPU0 运行。见 `src/t104/`、`research/results/T104/`。

**长期 Goal（2026-12-18）** 用户直接下达长期科研任务：基于 T090 与真实失败案例，研究跨页文档理解中证据对应关系的**可辨识性**，目标为 CCF-A 水平成果。初始三方向为表格内部约束、主动证据获取、对称破缺与可辨识性；允许推翻并提供充分自主权。已统一为「答案/来源/对应关系的可辨识性 + 证书触发的最小证据获取」框架。

**T094 val-split 确认（2026-12-18）** 官方 val split 新建 73 篇合格队列（47 重印/26 缺头），排除全部历史 ID。精确修复 70→71（1 胜 0 负，+1.37 pp CI [0,4.11]）；test 39＋val 73 合并 105→108（3 胜 0 负，+2.68 pp CI [0,6.25]），与 train +2.88 pp 一致。证书停止合并 103（0 胜 2 负），词回退 107（3 胜 1 负），均降级。PyMuPDF lines/text 43/14，同窗原生 100，对全证据 105/修复 108。剩余失败全为行/列/数值。见 [T094 报告](reports/T094_report.md)。

**T093 新 test-split 确认（2026-12-18）** 从官方 test split 新建 39 篇合格队列（26 重印/13 缺头），排除 T083/T089/T090/T092 全部 ID；条件参考行、T090 前处理、T092 规则冻结。精确修复 35→37（2 胜 0 负，+5.13 pp，CI [0, 12.82]），4 触发、285 新词；但证书停止 34（0 胜 1 负）、词回退 36（2 胜 1 负）未复现，降级为消融。次级 T083 16 篇 15→15 无触发；合计 55 篇 50→52。剩余失败为数值候选/列映射，非列头覆盖。T094 val-split 扩大确认。见 [T093 报告](reports/T093_report.md)。

**T092 覆盖修复（2026-12-18）** 触发为行前绑定缺角色或来源页距目标≥2页；动作为上扩 24 pt 加前 1 页角色字面搜索（同列命中合并），可选词回退。452 篇精确 431→444（13 胜 0 负，+2.88 pp，CI [1.33, 4.42]），词回退 446（15 胜 0 负，+3.32 pp，CI [1.77, 5.09]），边际标题词 910/957（全证据 3.2–3.4%）；重印列头组 295→302 全对，缺列头组 136→142/144；证书错误 12→4。外部 12 篇精确 5→9、词回退 5→10（4–5 胜 0 负，小样本）。剩余 6 篇全为缺列头，已无值对源错；合并同列命中修复 4 篇框碎片。探索性，确认性待新原件。见 [T092 报告](reports/T092_report.md)。

**T100/T101/T103 更正与诊断（2026-12-18）** 保留全部列头边后，T091 的可辨识性计数更正为：0.15/行前下完整对应唯一仅 110/452，多解 324，无候选 18；严格率唯一 99.1%、多解 99.4%、无候选 0%，阈值 0.05/0.30 与无行前先验结论一致。证书风险更正为 13/443=2.93%（12 覆盖 + 1 早停排序损失）。金标边注入：仅补列头修复 13/21（重印 7/7），仅补数值 1，两者 14/21；剩余 7 为错行/列投影/表归属。IoU 0.3/0.5/0.7 下 train base/repair 为 431/446、431/446、430/445，均 15 胜 0 负。见 [T100](reports/T100_report.md)、[T101](reports/T101_report.md)、[T103](reports/T103_report.md)。

**T091 可辨识性审计（2026-12-18，计数已由 T100 更正）** 456 份续表原件的离线审计、证据消融和停止策略对照，不新增模型调用。全证据冻结绑定 431/452；证书触发停止 430/452，边际标题词 18.82 对 62.98（总词 29.9%），1 次损失。观测内歧义非瓶颈（更正后见 T100）；21 篇失败全部是覆盖缺口（`gold_pairs=0`），证书自信判错 12 篇。见 [T091 报告](reports/T091_report.md)。

**迁移（2026-12-17）** 用户直接指令把 node01（`yzx@58.198.176.189:/home/yzx/doct/mpdoc-lab`）的新工作迁到本机。已 fetch 并合并 T063–T090 的 12 个提交、按远端工作区清单同步未提交/未跟踪文件，关键文件 sha256 与远端一致；artifacts 与 Python 环境按本机剩余磁盘分优先同步，未迁入清单与核对方式见 [迁移报告](reports/2026-12-17_node01_migration.md)。

**研究主线（2026-12-03）** 跨页续表中可追溯的列头角色与数值绑定。冻结同裁片跨行重组与目标行之前最近列头的候选组合，在按模板去重的缺列头新 PDF 上验证。见 [T090 研究主线](reports/T090_report.md#研究主线)。

**T090 受限词预算验证（2026-12-04）** 冻结 9 份不同模板的缺列头原件，共同词池 31–194。固定参考行、绑定和页窗，每臂新增 16 词，普通扩裁与按角色补读严格联合 3/9 和 5/9，错引均为 4 个列头和 4 个数值框，弃答角色 5→2。六份独立新 PDF 的自动行定位 3→4/6，跨行标签 0→1/2，重复数字行号 0→0/1。论文主张聚焦受限读取下的角色级数值与四框绑定。见 [受限词预算验证](reports/T090_report.md#受限词预算的跨模板补读验证)。

**T090 上游列头补读（2026-12-04）** 固定自动行和绑定器后，已知错例严格命中 0→3/4，新模板 2→3/4。普通扩裁与按角色补读在 48 词主预算和 24 词重放中的联合命中均逐题打平。新模板额外读量每臂 36 词，新救回一例弃答，剩余错例选择了错误目标行。跨行标签单独测得锁定方案 9→10/16，四份新样本均为单行标签。见 [补读和行定位](reports/T090_report.md#上游列头补读与等预算扩裁)。

**T090 四臂真值干预（2026-12-04）** 三个已有锚点的缺头错例只补真实列头即全部命中双值四框，只补行均无变化。唯一无锚点例在参考行页固定的窗口内，只补行即可用自动列头读区严格答对。四例两项都补均通过。下一轮优先改进缺角色时的上游列头获取，并另核验跨行行定位。见 [四臂诊断](reports/T090_report.md#四臂真值干预与下一轮优先项)。

**T090 新模板验证（2026-12-03）** 三份物理缺头新原件上，T089 与冻结组合的双值、四框、联立均 0/3，PyMuPDF 两臂均 0/3，POTATR 1/3。原生四臂均命中一份重印对照。无编号 SEC 单例各臂均 0/1。定位到跨行锚点、竖排列头和裁片截断三类障碍。已核验 PubTables-QA 直接重叠，论文主张限定为角色级来源绑定、联合评价和机制证据。见 [新增验证与论文主张](reports/T090_report.md#冻结组合的新-pdf-验证)。

**当前结算（2026-12-03，T090）** 456 篇完整复放。严格正确由 363 提到 412，同裁片跨行重组与行前最近标题事后合用为 431，缺标题子组 94→136/154。四段预算保留 48.9% 标题词并得 403/456。组合组余错为 15 个标题裁片、3 个列投影、7 个数值候选。外部 12 份 BLS 原件两种模板为 0→9，事后深裁片为 12/12。同窗 PyMuPDF 找表两臂 160 和 77，跨行重组 418。OvisOCR3 因吞吐将 24 篇计划缩为平衡 8 篇，双值 5/8 对原生 7/8，六篇完整子集均为 5/6。模型服务已释放。见 [T090 报告](reports/T090_report.md)。

**当前结算（2026-12-03，T089）** 固定表头，原生行标签及表号排序在旧 24 篇上数值候选 19→24、严格正确 17→20，独立 24 篇严格 17→19。全量核验 632 个候选，456 篇合格原件全部跑完。双数值覆盖 416→449，严格正确 349→363，14 胜 0 负，收益集中在缺表头组。新增问答模型或裁判调用为零。见 [T089 报告](reports/T089_report.md)。

**当前结算（2026-12-03，T088）** 逐篇核查 T087 的 14 篇标题故障，11 篇裁片起点太低、3 篇跨行拼接漏读。24 篇旧件单改跨行 7→9，固定上扩 7→16，表段回查加跨行 7→20。24 篇独立新原件上，固定上扩加跨行、表段回查加跨行逐题相同，均由 7 提到 17，10 胜 0 负。缺标题 2→5/12，重印 5→12/12。保留固定上扩加跨行，简化组增加 45 个区域、1,136 个词。CPU 原件实验全部结清。见 [T088 报告](reports/T088_report.md)。

**当前结算（2026-12-03，T087）** 24 篇新原件上的两项实验均完成。显式绑定与自由匹配为 21／16 个精确值和来源问次，正反均对为 7／0 篇；统一角色顺序事后回放均为 11/24。几何绑定的 7 篇均有两条核验通过的标题边，候选数值双覆盖为 21 篇。回查分歧法与同停读普通法逐题持平，11 篇自然可相减原件为有向差 2/11、绝对差 6/11。绝对差共用停读条件下实读从 9 降到 3，两组均保住精确无序来源。84 次本地推理和 111 次 CPU 探针读取已结清，进程释放。见 [T087 报告](reports/T087_report.md)。

**当前结算（2026-12-03，T086）** 三种对称性机制小试结清。5 页下互补选页 165/358，对独立相关性 167；双角色定向分配在摘要上 11/19，对联合覆盖 12。28 篇续表上本页表头与首段几何传递为 15 与 21 个精确值和源框配对，额外校准逐题打平。Qwen2.5-VL-3B 同预算同段顶部／首段顶部为 12／1 个正反全对；20 篇标题交换原件与反事实双对为 0。模型共 132 次生成、自有进程退出。两项检索及加坐标校准的配方停止扩量，保留原生来源列绑定供进一步验证。见 [T086 报告](reports/T086_report.md)。

**当前结算（2026-12-02，T085）** 10 篇旧原件、16 题实跑。四道自然题用原页结构停读与带章节检查的邻页加四各为 4/4 精确计数、4/4 精确集合、8,820 个下游词。六篇续表的 12 题与邻页加二同为 8/12 精确计数、7/12 精确集合，少做一次探针、162 词。仅凭组标签缺失停读多漏 19 项。给正确几何范围消除 7 条越界行，但物理行重建和资格仍错。两类扩量门均未过，新原件及模型服务为零，停读凭证不升为方法主张。见 [T085 报告](reports/T085_report.md)。

**当前结算（2026-12-02，T084）** 题面无截止行、证据至少三页的旧样本实跑。15 篇、16 题上，V2 OvisOCR3 先拼再筛／按题连续路径／固定锚点去题意路径的精确计数为 12／8／11，精确集合为 6／3／5、精确证据页为 14／11／14。按题路径对 Ovis 精确计数 0 胜 4 负，预设门未过，新来源 0。原生分组 6 篇配对只缩小同一题注链的正文读取。两本地自有服务释放。见 [T084 报告](reports/T084_report.md)。

**当前结算（2026-12-02，T083）** 原生物理行版通过 22 篇独立确认，两种读法均为 38/44 精确计数、33/44 精确集合，前缀平均少读 36.1% 表身词。62 篇合格原件全部完成，两臂均为 109/124 与 98/124。同页窗 OvisOCR3 全量为 112/124 与 96/124，独立 22 篇为 39/44 与 35/44。定向回查同预算打平，当前对象绑定无增益。自然题 1,091 道混合重放只增加两道，未扩通用 QA。按题停读作为主要实证发现，通用方法主贡献保持开放。Qwen 及两个 Ovis 自有服务均已释放。见 [T083 报告](reports/T083_report.md)。

**当前结算（2026-12-02，T082）** 40 篇新原件验证后跑完全部 10 篇符合条件的剩余原件。使用公开检测器给框，按位置／按表号／再加表下题注回溯的精确计数为验证 22／28／36、全量 6／6／10。全量最终 10 个精确合格行集合，回溯救回的 4 篇均为 Cureus 版式。Qwen 6 次接口及 120 次正式生成全部结清，表段过滤使精确计数从 11 到 17，合格越界行从 29 到 6，预设校正门未过。自动资格恢复为 7/11 精确行集合，止于验证。自有 GPU 服务已释放。见 [T082 报告](reports/T082_report.md)。

**当前结算（2026-12-02，T081）** 36 篇关联验证中，原生表号核验保住 36/36 真续表，终止误接从 36 降到 6。独立 24 篇固定输入计数中，精确计数从 8 提高到 17，共同找到锚点的 19 篇中合格越界行从 43 降到 0。针对表下题注的反向追溯在另 14 篇中把精确计数从 10 提高到 13，其中两篇为定向补充的难例。采用表号核验作为续表计数基线，保留反向追溯的限定用法。模型对照在冷加载时取消，正式请求为零，自有 GPU 服务已释放。见 [T081 报告](reports/T081_report.md)。

**当前结算（2026-12-02，T080）** 32 份原始 PDF 全为整张跨页续表题，96 次生成全结清。纯读图直答／同清单直答／自动边界加程序计数答对 7／2／11。自动相对同清单直答 10 胜 1 负净增 9 题。在 27 题的共同有效清单上，全部已核实越界行 84→71，合格越界行 67→71，范围内漏项 78→23。5 条无效边界保留计错。GPU 2 自有服务已释放。见 [T080 报告](reports/T080_report.md)。

**当前结算（2026-12-02，T079）** 32 份新 PMC PDF、160 次配对生成均结清。直答／无提示／范围／资格／联合为 4／4／5／5／6 道正确。两个因素的平均准确率差均为 +3.125 个百分点。联合组 36 个符合资格的越界 ID 中，34 个出现在已正确识别的范围页上。离线用原页行级范围过滤现有联合组清单再重数得 27/32。下一步优先验证续表行级范围定位和过滤，自有 GPU 0 服务已释放。见 [T079 报告](reports/T079_report.md)。

**当前结算（2026-11-20，T066）** 同一 InSight-doc-8B 与回答器，每题一次裁剪。12 道正式开发题原生／歧义选区命中 10/12 对 10/12，终答 8/12 对 8/12（逐题全平）。易混淆组区域 4/6→5/6，终答 3/6→3/6。56 次生成、18 次 standing 请求与 28 标签全结清，无未知。先保留接口严格格式失败，再统一放宽纯文本接收并复用原四条接口输出。正式两组同三题仍格式失败。CPU 离线复算及源图／提交输入审计通过，两次自有 GPU owner 均已释放。见 [T066 报告](reports/T066_report.md)。

**当前执行（2026-11-20，T064，10:15快照）：** GPU2正式推理持续运行；原8B584/1091（422正常终答、162已知执行失败），作者训练8B3/1091接口题，共587/2182（26.9%）。162失败为160轮次上限+2响应token上限；无unknown、原生OOM/传输错误迹象，正常终答不等于答对。正式自00:23开跑，先base再insight；当前未启动standing判分，暂无准确率。持续状态见results/T064/controller_state.json、报告reports/T064_report.md。

**当前结算（2026-11-19，T063）：** 官方InSight-doc小规模复现完成：同作者放大Agent核心、原Qwen3-VL-8B对训练8B，2接口后12正式开发PDF为4/12→6/12，3胜1负净+2（+16.67pp；PDF配对95%区间[-16.67,+50]pp）。正式tokens569765→446768（-21.59%），生成52→48、完全重复原框19→0。三胜含两拒答/一原表数值，负例为公司电话范围关系；两基础模型轮次耗尽在训练版仍0，不贡献增分。118生成/26真实裁判/28标签全结清，1054唯一PNG/90裁剪/standing原响应/冻结源与owner独审PASS，GPU0自有进程已释放。PEAR另14400评分重标CPU验证，完整QA入口缺data不报成绩。非原论文全表复现、非9B新策略增益，未扩1091；见reports/T063_report.md。

**当前结算（2026-11-18，T062）：** 互补探索原型按预注册接口门停止。2接口/三臂6输出均有效，但两题均只有最终数量关系，26真实观察全部unknown，局部Figure→Appendix线索未进入账本，动态与固定选页相同；正式0/16、效果NOT_EVALUATED。32生成/2裁判、6标签全部结清，独立来源与raw/成本/旧基线/owner释放审计通过。局部事实累积及范围关系修订仅设计，详见reports/T062_report.md。

**当前结算（2026-11-18）：** T061全部完成：128对合成训练、两臂各64步，固定摘要底座初次QA输入的40正式不同PDF单次阅读器结果原9B26、同数据CE27、CE加映射KL27（各/40）。两训练组各3胜2负净+1（+2.5pp，PDF配对95%区间[-7.5,+12.5]pp）；KL−CE 0胜0负40平，未见额外约束增量。32对合成两视图都对32/30/30，正式终答失败5/3/4；126自然标签、318物理生成及97真实裁判全结清，无未知。967项冻结清单、原wire/standing/成本及自有进程退出独审PASS，GPU2自有进程已释放。保留小正点估计但非稳定提升、端到端确认或SOTA，不自动扩1091。文献与后续自然QA重排设计见reports/T061_report.md及results/T061。

**当前复核（2026-11-18）：** T060实际已于2026-11-12 17:51:44（Asia/Shanghai）因GPU资源等待达到总截止结束，controller状态为needs_attention。训练与推理均未启动，无自然QA或LoRA成绩；原“运行中”记录已修正。独立原型、90PDF分割、CPU选择头训练及数据准备保留，不能作为八方向有效性结论。回传结果复评仅离线读取既有输出，无新增模型/裁判请求或GPU任务；之后新启动的T061单独结算，审计见results/returned_eval_20261118。

**当前结算（2026-11-11）：** T059全部完成：2接口＋24正式开发PDF，历史DocLens A18、直接看全部原整页B19、普通单页回查C16、争议单页回查D15（各/24）；D−C 3胜4负净−1，PDF配对bootstrap 95%区间[−25,+16.67]pp，未达事前投入门。新终答失败B1/C3/D5，D中4截断、1答案数组不符合规定解析类型；130生成、12新裁判及其余缓存/预设零全结清。独立来源/wire/评分/释放审计PASS，GPU1已释放；样本历史曝光、预算与输出上限存在差异，非独立验证/SOTA。逐题复核和限制见reports/T059_report.md、results/T059。

**当前分析结算（2026-11-09）：** T058已完成：160题九方法及1091题三方法逐题对齐，DocLens112/160、与A/C2事后候选并集125，九方法134；1091三者事后并集811，均非实际组合成绩。原160全部48个DocLens错例已逐例补历史轨迹/局部来源诊断，另审T057六例；8个执行失败细分、错源/参考口径与第三方V2警报分开，原standing分不改。跨领域优先VideoHV式局部来源判别，另研究TAR/查询完整性，不宣称原创/增益或自动开跑。新增GPU/QA/裁判/训练均0，独立机械重计与报告边界审核PASS；见reports/T058_report.md及results/T058/all48_review.md。

**当前结算（2026-11-09）：** T057三臂24个不同PDF正式题及2接口全部完成，原9B/standing gpt-6-luna：A13/B9/L18，各/24；B−A 0胜4负、对原标签的95%配对区间[−33.33,−4.17]pp，未达继续扩本版投入门。822生成/50裁判请求全收、78结果/标签齐、B1缺终答，7个服务owner均释放；完整CPU复算和4处分歧来源复核PASS。mmlb-0381参考6但原PDF第10页有Quiz#7，原分数不改；开发集/训练重合未知，非SOTA。见reports/T057_report.md。

**当前结算（2026-11-08）：** T056全部完成：固定24正式PDF＋2接口，原9B/standing gpt-6-luna；A13/B13/G12/C12（各/24），C−B1胜2负净−1，CI[−16.67,+8.33]pp。唯一胜例为范围拒答，全部3处分歧双审未见数值绑定修复，未达事前投入门，停止本版关系输入配方，不训练/扩量。104结果与标签、98真实生成/49裁判全部结清，无未知；完整wire/standing/冻结源及两次启动成本独审PASS。自有GPU0/8056已释放，两次owner累计3231.588秒（含首次零QA冷盘等待）；oracle小试非SOTA，见reports/T056_report.md及results/T056/decision.json。

**前次结算（2026-11-08）：** T055跨页联合收益小试全部完成：原9B/gpt-6-luna，40训练/24留出PDF＋2接口；固定top3中选2页，R5/C6/I6/U7/V7/J4（各/24）。J−R0胜1负、J−V0胜3负，当前gain-head不扩量；不能外推总体/SOTA。462生成/220真实裁判、448标签全结清，1条漏标签记0，无未知；全部wire/standing CPU重放/train-only重拟合/首标签前V登记及留出前封存核对PASS。GPU0服务已正常释放（1299.03秒）。详见reports/T055_report.md。

**最新结算（2026-11-07）：** T053完整1091题×2臂已于12:09 CST全评结清，0未决标签。相同原9B/gpt-6-luna：fixed10 671/1091（61.50%）、ViSAR10 591/1091（54.17%）；77胜157负、净−80（−7.333pp），PDF聚类95%CI[−10.345,−4.332]pp。读页9.993→3.417（−65.80%）、输入token−62.36%，终答失败88→193；这版适配降低准确率，不作为SOTA升级。事后描述性分解：终答状态不同题净−52，两边均有效终答862题净−28；不是格式修复可追回52题的因果估计，原页漏证据归因未审。2179物理生成含2旧unknown及精确replacement、1865裁判尝试含1已恢复transport_error，均在原预算/截止内。11:51 CST生成结束并正常释放服务，端口已关闭；旧smoke门false和开发集/适配偏差保留。报告reports/T053_report.md，结果results/T053/summary.json。DocAtlas仍HOLD于建树接口失败，暂无正式QA成绩。

**最新结算补记：** T051实际332结果已完成，普通仲裁103/160、条件仲裁108/160；6胜1负、p=.125，未过预设门，源审尚未完成。旧“RUNNING”记录为过时状态，以下已修正；DocLens112/160仍为当前已跑同9B最高点估计，非等预算或外部SOTA。

**当前执行（2026-10-30）：** 同一Qwen3.5-9B、standing评估，T048/T049技术恢复并全量结清：160正式题DocLens适配B 112、原A 90、C2 92、DocPilot适配D 54；B−A 29胜7负、净+13.75pp，PDF聚类CI[+7.14,+20.48]，但B多候选采样/更高成本，非等计算消融或独立外部SOTA。原操作事故/裁判429和D原JSON事前缺口保留。T050服务0.50配置启动失败、未请求已释放；T051准备0.54单次技术重试。见[T049报告](reports/T049_report.md)。

**最新小试（2026-10-27）：** T043证据齐全条件群四臂均34/34，未观察到当前笔记方法的准确率收益；该群主要单页提取，不能推广为复杂跨页无空间。T044固定24题仅2题与强普通补读形成不同实际请求，未过源级机会门，QA未启动。两个当前配方均停止，不训练、不确认、不自动全量；原底座与standing评测不变。详见[T043](reports/T043_report.md)／[T044](reports/T044_report.md)及[决定收据](results/T043_T044/decision.json)。

**当前决策（2026-10-25）：冻结 SD + DocMemo页摘要为后续算法研究底座。** 精确对应 T029 `s1c0p0`（S1/C0/P0），661/1091（60.59%），不是旧 S1C1 工作版659。[合同与资产索引](baselines/README.md)已落盘。T035读取筛选已完成，A/B/C/D=16/15/17/16，B/C均未过效果/保护/源机制门，停止本版读取路线，不训练、不扩量。T034组合条件绑定小试已完成，确认U/I/J均22/48，J−I净0，原正确保住21/24，真实绑定修复0，停止本版扩量。T032联合预算无正收益，T033跨页对齐未过可行性门，相关历史结果保留。下面各任务中的“工作版”“新方法暂停”为其原阶段记录，保留历史含义。

**下一步建议（2026-10-25，T038）：** T037共享r/c评分器未过组件门，当前配方关闭；正式48题尚未运行，没有D−C效能结论。重新检索后，建议只投入至多一天审查“真实证据交换的选页监督”数据可行性：答案字面相同而主体/年份/范围不同的自然原页，能否提供可扩展的源认证监督。普通同监督pairwise/setwise是必需强对照，目前只定位训练信号候选，尚无独立新算法或高概率SOTA依据。数据审计、训练和确认均未启动。见[T038报告](reports/T038_report.md)；[T036设计](reports/T036_report.md)保留为历史选择。

**Current interpretation (2026-10-25): [实验结果与当前结论](reports/EXPERIMENT_REVIEW.md).**
Standing judge: **gpt-6-luna**. Historical scores below retain their labelled judges.
DONE records execution completion, not validation of a method claim; T012 needs a mapping fix
and T013's region intervention did not execute. Recount: `python3 scripts/summarize_experiments.py`.

State values: `READY` (brain released it) · `RUNNING` · `DONE` · `BLOCKED` · `HOLD` (not released yet).
The executor only changes the `state`, `gpus`, and `note` columns.
If a task has an `*_AMENDMENT_brain.md` file, it overrides the original spec where they conflict.

| id | title | depends_on | state | gpus | note |
|---|---|---|---|---|---|
| T103 | 四框 IoU 阈值敏感性（user-directed长期Goal） | T100 | DONE | 无GPU | train token 在 IoU 0.3/0.5/0.7 下 base/repair = 431/446、431/446、430/445；fresh 重跑冻结修复均为 105/108；两队列均15/3胜0负，结论不依赖0.5。见 reports/T103_report.md。 |
| T101 | 金标边注入：覆盖还是排序（user-directed长期Goal） | T100 | DONE | 无GPU | 21 train 失败：仅加金标列头修复13/21（重印7/7），仅数值1（PMC11870438），两者14/21；剩余7为错行/列投影/表归属。直接支持覆盖而非排序。见 reports/T101_report.md。 |
| T100 | 可辨识性测量更正（保留全部列头边）（user-directed长期Goal） | T091 | DONE | 无GPU | 0.15/行前：完整对应唯一110/452（旧192），多解324，无候选18；严格率唯一99.1%/多解99.4%/无候选0%。阈值0.05/0.30 与无行前先验结论一致。证书风险更正13/443=2.93%（12覆盖+1早停）。T091 old numbers superseded。见 reports/T100_report.md。 |
| T099 | 基准重叠与标注一致性审计（user-directed长期Goal） | T098 | DONE | 无GPU | train456（452有行）vs fresh112（39 test+73 val）：ID/PDF SHA/首面 SHA 零重叠；角色对421/102；期望值912/224，百分比46/11；fresh缺头39件target_headers全空。支持文档级独立与四框完整；不声称模板/出版方独立。见 reports/T099_report.md。 |
| T098 | POTATR 学习式解析器基线（fresh 112）（user-directed长期Goal） | T097 | DONE | 无GPU（CPU 614.5s） | 官方 POTATR v1.1-Pub、参考行、同页窗/绑定：严格 102/112（91.07%），双值103、四框102、parsed row 105；缺头34/39、重印68/73。同分母原生全证据105、精确修复108、PyMuPDF lines 43。POTATR 强于 PyMuPDF 但仍低于原生/修复，支持「强解析器不消除角色级跨页对应」。见 reports/T098_report.md。 |
| T097 | 自然问句覆盖审计与论文初稿（user-directed长期Goal） | T096 | DONE | 无GPU | PubTables-QA v3 2,086题/362篇：224道跨页续接、26道header carryover、仅2道（PMC10768938 T2）为角色级两值四框接口。初稿 paper/draft.md 完成，定位为「新基准/测量＋覆盖机制＋中等效应方法」；POTATR/Ovis fresh基线、行修复新split确认、值/列修复、形式化为TODO。见 reports/T097_report.md。 |
| T096 | 行覆盖修复与端到端结果（user-directed长期Goal） | T095 | DONE | 无GPU | 8 篇无自动行全部找回（精确7/词级1），7 篇页匹配、7 篇修复严格；已有104篇不变。端到端全证据97/112，行修复→列头修复 **106/112（94.64%）**，零额外破坏；条件参考行上界108。唯一未恢复 PMC10503534 为行/列映射；剩余5篇为值/列错误。行规则在8篇fresh上设计，探索性。见 reports/T096_report.md。 |
| T095 | fresh 机制检查、自动行端到端与论文大纲（user-directed长期Goal） | T094 | DONE | 无GPU | 112 篇 fresh：角色顺序等变 111/112；列头文字可交换 108 篇中 92 篇物理值交换（85.2%）。端到端：弱前端 auto-row 38→81/112（43胜0负，51触发）；完整前端 auto-row 97→99/112（2胜0负，8篇无自动行）；条件参考行 105→108。行定位是端到端主缺口。建立 paper/outline.md。见 reports/T095_report.md。 |
| T094 | val-split 扩大确认与合并 fresh 结果（user-directed长期Goal） | T093 | DONE | 无GPU | 官方 val split 新建 73 篇（47重印/26缺头），排除全部历史 ID，条件参考行、规则冻结。val 精确修复 70→71（1胜0负，+1.37pp CI[0,4.11]）；test39+val73 合并 105→108（3胜0负，+2.68pp CI[0,6.25]），与 train +2.88pp 一致。证书停止合并 103（0胜2负），词回退 107（3胜1负），均降级为消融/风险。PyMuPDF lines/text 43/14 对全证据105/修复108。见 reports/T094_report.md。 |
| T093 | 新 test-split 原件上的冻结确认（user-directed长期Goal） | T092 | DONE | 无GPU | 官方 test split 新建 39 篇合格队列（26 重印/13 缺头），条件参考行、T090 前处理、规则冻结。精确修复 35→37（2胜0负，+5.13pp，CI[0,12.82]），仅 4 触发、新增285词；证书停止 34（0胜1负），词回退 36（2胜1负）均未确认。次级 T083 16 篇 15→15 无触发。合计55篇 50→52。剩余失败为数值/列映射，非列头覆盖。见 reports/T093_report.md。 |
| T092 | 覆盖缺口的定向补读（user-directed长期Goal） | T091 | DONE | 无GPU | 触发=abstain 或来源页距目标≥2；动作=上扩24pt＋前1页角色字面搜索（同列命中合并）＋可选词回退；重绑定一次。452 篇精确 431→444（13胜0负，+2.88pp，CI[1.33,4.42]），词回退 446（15胜0负，+3.32pp，CI[1.77,5.09]）；触发21（18+3），新增标题词910/957（全证据3.2–3.4%），扫描9,354；重印组295→302全对，缺头组136→142/144；证书错误12→4。外部12篇精确5→9、词回退5→10（4–5胜0负，样本小）。剩余6全为缺头，已无值对源错；合并同列命中修复4篇框碎片。探索性/in-sample；确认性待T093新原件。见 reports/T092_report.md。 |
| T091 | 跨页证据对应的可辨识性与证书触发获取（user-directed长期Goal） | T090 | DONE | 无GPU（离线观测） | 452 篇有自动行：全证据 431/452，证书触发 430/452，边际标题词 18.82 对 62.98（总词 8,508/28,466=29.9%），1 次损失，近 oracle 17.36 词。观测内多解 251 篇但严格率 97.2%，非瓶颈；21 篇全证据失败全部 gold_pairs=0（9 无候选、12 被证书自信判错），证书覆盖 98.0%、风险 2.93%。类型/百分号约束仅消解 3/251。结论：下一步做覆盖感知证书＋定向新证据，纯观测内歧义降为边界分析。见 reports/T091_report.md。 |
| T064 | 官方InSight-doc全1091题受控复现（user-directed） | T063,T053 | RUNNING | GPU2正式推理 | 11/20 10:15：base584/1091、insight3/1091，共587/2182（26.9%）；base162执行失败（160轮次+2响应上限）、unknown0。2931 native已收到、1当时在途；无OOM/传输异常迹象。未判分，无准确率；后续自动续base再insight，见实时状态。 |
| T063 | 官方开源文档Agent与路由组件复现（user-directed） | T029,T062 | DONE | GPU0已释放 | 官方InSight-doc8B同核心对原8B，正式4/12→6/12（3胜1负，CI跨0），tokens-21.59%；118生成/26裁判/28标签结清。raw图/评分/成本/进程独审PASS；PEAR仅CPU组件，非原文全表或9B改进，不扩1091。 |
| T062 | 未确认关系驱动互补探索开发小试（user-directed） | T029,T060 | DONE | 已释放 | 按接口门停止：2接口×3臂全valid但锚点0，26实际观察均unknown、动态/固定选页相同，正式0/16、效果NOT_EVALUATED。32生成/2裁判及6标签结清，来源和独立raw/成本/基线/释放审计PASS；下一版局部关系累积仅design_only。 |
| T061 | 摘要底座固定选页上的等变一致性训练小试（user-directed） | T029,T060 | DONE | 自有进程已释放 | 40正式单次reader原9B26/CE27/CE加KL27；两训练组3胜2负净+1，KL−CE净0。合成32/30/30，128对各64步；318生成、97裁判、126自然标签结清，冻结源/wire/成本/进程退出独审PASS。开发集小正差非稳定/端到端收益，不自动扩1091；见T061_report.md。 |
| T060 | 八文献方向独立实现与统一批量执行（user-directed） | T059,文献设计 | BLOCKED | 无GPU任务启动 | 2026-11-18复核：11月12日17:51:44已资源等待超时，controller=needs_attention；训练/推理均未开始，分析亦因总截止未执行。66项CPU测试及两合成选择头准备保留，无自然QA/LoRA成绩，不判断方法成败。见T060_report.md及results/returned_eval_20261118。 |
| T059 | DocLens候选争议的来源回查受控小试（user-directed） | T057,T058 | DONE | 已释放 | 24正式 A18/B19/C16/D15，D−C 3胜4负净−1，未达预设门；B/C/D终答失败1/3/5；130生成、12新裁判全结清，来源/wire/评分/释放独审PASS，开发集非SOTA。见T059_report.md。
| T058 | 跨方法错例、互补与跨领域研究机会审计（user-directed） | T049,T051,T053,T057 | DONE | 无GPU | 160/1091互补独立重计PASS，历史B48错例全有局部来源/轨迹诊断，另审T057六例。125/134/811仅事后候选并集，真实融合103/108；原分不改。两跨领域方向及设计落盘，0新QA/裁判/训练。 |
| T057 | 作者AgenticOCR训练权重＋同9B读取受控小试（user-directed） | T049,T056 | DONE | 已释放 | 24不同PDF A13/B9/L18；B−A 0胜4负，B1缺终答，1题原文与标签冲突不改分；822生成/50裁判、78标签及7个owner已结清，CPU和分歧来源审核完成，开发集非SOTA。 |
| T056 | 视觉条件与数值对应关系机制小试（user-directed） | T034,T055 | DONE | 已释放 | A13/B13/G12/C12（各/24），C−B1胜2负净−1，唯一胜为拒答、观察绑定修复0，停止本配方不训练/扩量。104结果及标签全结清，98生成/49裁判，无未知；完整独审及3分歧双审通过，两次owner3231.588秒。oracle非已训练方法，见T056_report.md。 |
| T055 | 跨页联合收益评分开发小试（user-directed） | T053 | DONE | 已释放 | 40训练/24留出＋2接口；J4/R5/C6/I6/U7/V7（各/24），当前增益头不扩量。462生成/220真实裁判/448标签结清，1漏标签按0，无未知；全CPU核对PASS。历史曝光多页小试非SOTA，见T055_report.md。 |
| T053 | ViSAR与固定top10全1091题同阅读器比较（user-directed） | T029,T052文献 | DONE | 已释放 | 全1091×2生成/标签结清；fixed671/ViSAR591，净−80（−7.333pp），聚类CI[−10.345,−4.332]pp；终答失败88/193，平均读页9.993/3.417。开发恢复与2旧unknown保留，原预算/截止内；CPU结算核对PASS，服务已正常释放。不升级SOTA。 |
| T054 | DocAtlas全角色同9B免训练适配（user-directed） | T045,T049 | HOLD | — | 原88次建树调用（87已收/1未知），接口首题known tree failure且尚未通过工具门。保留全部实际费用/未知/失败，先CPU诊断再安排GPU。 |
| T046 | 全零BM25通道回退的固定检索强对照（user-directed） | T045 C | DONE | 2（共享客户端，无新服务） | 全166结清，49新生成/117严格payload复用、47新裁判、0未知/重试。正式C2 92/C86，8胜2负净+6，聚类CI[+.621,+7.143]pp、McNemar .109375；C2−A仅净+2/CI跨零，不换底座。常规强对照修正，非创新；10分歧源审及独立终审0错误。见T046_report.md。 |
| T051 | T050启动失败后的同payload单次技术重试（user-directed） | T047,T050 | DONE | 已释放 | 实际332生成与标签全结清；普通103/条件108，主6胜1负净+5，p=.125，未过预设门；source_review_completed=false，不训练/调提示/扩原配方。详见results/T051/summary.json、decision.json及2026-11-02结果汇总。 |
| T050 | T047到期未启动后的同payload仲裁重登记（user-directed） | T047 | BLOCKED | 已释放 | 0.50比例的服务启动失败：131072上下文需4.11 GiB KV而仅有3.98 GiB。自有进程已退出；没有冻结T050计划，也没有模型或裁判请求。完整失败保留，独立T051评估0.54比例重试，仍需显存余量与新计划核验。 |
| T049 | T048固定生成的判分技术续接（user-directed） | T048 | DONE | 无GPU | 全332结清、196新judge HTTP200，原429保留；独立双账本及原始响应重放PASS。正式B112/A90/C292/D54；B−A29胜7负+13.75pp，成本不等、开发集非外部SOTA。见T049_report.md。 |
| T048 | 操作事故后的固定模型技术恢复（user-directed） | T045 | BLOCKED | 已释放 | B/D各166生成全完成，独立原始记录审计PASS；第二新judge请求HTTP429，B/D各44正式标签结清、B0992未决，不报告完整准确率。原截止后服务自动释放，空转时间已披露；另建评分续接，不改旧文件。见T048_report.md。 |
| T045 | 固定同模型的方法竞争及源导航原型（user-directed） | T029,T044 | BLOCKED | 已释放 | INTERRUPTED_BY_OPERATOR：误调用无CLI workflow --help触发重复入口abort/STOP，原service595227/engine595646已退出。A/C/E/F全160及29源审保留；B/D完整48/72，两个RemoteProtocolError unknown不填0，原freeze/结果不改；T048独立准备技术恢复，暂无六组排名。见operator_incident_review.json/T045_report.md。 |
| T044 | 跨页实例完整性结构补读受控小试（user-directed） | T029 | DONE | — | 固定24formal+2interface完成源级机会门；formal16无边、6有边但B=C、仅2实际请求不同，选择器可归因机会P2<预设3，STOP_BEFORE_QA，不弱化普通B或改样。独审重建905页索引/270图逐像素与wire一致；0QA/裁判/GPU，无准确率结论、不自动全量。见T044_report.md。 |
| T043 | 完整支持条件下的阅读改进空间（user-directed） | T039,T029 | DONE | — | 固定34formal四臂A/O/B/C均34/34，C−B及C−A净0、真实修复候选0，探索门失败停止本配方。216生成/49裁判+2synthetic均结清，GPU2507.577秒已释放；37支持PNG分工复核目标相容，至少13题过程/引用问题另记，不替standing分。自然48仅CPU准备，未确认/训练/扩1091；基线与评测保留。见T043_report.md。 |
| T042 | SLEUTH启发的逐页线索与筛图融合小试（user-directed） | T029 | BLOCKED | - | 原48题版缓存故障技术中止，217请求/56结果/0裁判保留。独立cache0修复版16formal+2interface全54生成、204请求全HTTP200，C真实删27/75图且全部线索保留；formal A/B/C执行失败1/1/3。standing裁判第6请求APIConnectionError未知，8逻辑标签仅7结清+1未决、另46未物化；按冻结规则不自动重发，不给部分准确率或方法成败。4598项wire审计与完整性门拒绝通过，22底座资产不变。旧+新GPU11388.730秒已释放，需完整判分后才能评估收益，不扩量/训练/调提示；见T042_repair_report.md。 |
| T041 | 来源绑定可执行回答真实效能验证（user-directed） | T040 | DONE | — | 固定32题三臂全评：A18/B11/C11，C−B2胜2负净0，C−A3胜10负净−7，继续门失败停止本配方。两胜均B失败/C正确拒答，源修复未审null；102生成/78裁判全结清、0未决，22正式known0不删。记录JSON tuple/list等价恢复只续79未发、原23保留；GPU总≤2351.137秒(含人工保守上界)已释放，209保护通过，42项终审PASS。见T041_report.md。 |
| T040 | 新研究机制筛选与直接受控小试（user-directed） | T039 | DONE | — | 来源绑定可执行回答已实跑接口：A1次正常，B初次+2额外技术retry均literal数值类型不符合Decimal字符串schema；4请求全HTTP200/stop且结清，按门停止。C/dev/formal/裁判/训练0，效能NOT_EVALUATED、不能判来源假设失败；GPU384.592秒已释放，148保护资产未变。见T040_report.md。 |
| T039 | 真实证据交换监督的数据门与受控小试（user-directed） | T038 | DONE | — | 数据门66认证对/42PDF通过，但固定48题强全文检索必要门失败：C34、未知14，31认证支持集已包含，仅P3换页机会<4，按协议停止本配方。50PDF/4263页完整编码，GPU19.632分钟已释放，0QA/裁判/训练，无效能结论。完整独审/22保护资产通过；源审错误续行与额外9页零判断披露保留。见T039_report.md。 |
| T038 | T037停止后的新研究机制筛选（user-directed） | T037 | DONE | — | 建议真实证据交换监督先做≤1天数据门；目前仅训练信号候选，需同监督pairwise/setwise强控制。OptiSet/CMDR等已覆盖普通集合训练与难负例，候选答案分离/引用闭合亦有近前作。已复核历史证据，0新推理/裁判/训练/新数据审计，不恢复T037评分器。见T038_report.md。 |
| T037 | 摘要遗漏感知页集合导航外部小试（user-directed） | T036 | DONE | — | 可行性失败，当前共享r/c评分配方停止：v1三次+一次预正式v2两次均未通过摘要删除c/m门；48新PDF/题和四臂代码已备，108CPU测试通过；0摘要/实际题导航QA/判分/训练，GPU累计29.06分钟并释放。无D-C效能结论、不做v3，见T037_report.md。 |
| T036 | 新方向投资筛选与小试设计（user-directed） | T035 | DONE | - | 选择摘要遗漏感知页集合导航；1091只读清点：135候选标注全/QA不全，其中86错、61正常终答，不等于真实遗漏或可救回数。近期广义曝光排除后仅10PDF/55题，提议外部新48题四臂D−C主对照、两个工作日止损。文献新颖性边界及两备选已评估，0新QA/裁判/训练，提案未执行。见T036_report.md。 |
| T035 | 32题局部证据读取上限验证（user-directed） | T034 | DONE | - | 固定32题/32PDF四臂128全评、0未决；A/B/C/D=16/15/17/16，旧对保留14/12/14/13。B−A3胜4负净−1，C−A3胜2负净+1，D−A2胜2负净0；B/C各1题源图认证读取修复，数值/保护/机制门均未过，停止本版路线，不训练不扩量。B0071局部算法截短、0628执行混杂及源问句歧义明示。128QA/65裁判全结算，GPU1111.176秒已释放，独立终审PASS，旧661资产不改。见T035_report.md。 |
| T034 | 组合条件视觉证据绑定同预算小试（user-directed） | T033 | DONE | - | 无训练约束原型，dev8/confirm48共168全评0未决；U/I/J均22/48，J−I1胜1负净0、35PDF CI[−6.00,+6.12]pp，J−U全平。旧正确保留U/J21、I22；6题源图复核认证绑定修复0，效果/保护/机制门失败，不扩1091。正式173+旧21=194生成、裁判61成功+连接失败1=62（失败usage未知）；GPU累计3595.387秒已释放。独立统计/输入/旧基线保护终审PASS。见T034_report.md。 |
| T033 | 跨页视觉对应与对齐可行性验证（user-directed） | T032 | DONE | - | CPU清点173题/32PDF，12例/10PDF源图复核仅1明确路由观察+1条件线索，0认证QA布局，未过真实性门，STOP_BEFORE_QA。已实现同tile位置对照及独立接口，4tile/3atlas仅示意、非评测输入；12项合成/静态检查及独审通过。0新QA/裁判/训练/服务，无准确率结论，不做自动matcher/确认。见T033_report.md。 |
| T032 | 冻结SD+DocMemo摘要上的关系保持视觉预算分配小试（user-directed） | T029 | DONE | - | v3开发8/确认80题（79物理PDF），352逻辑全评、0未决；A/I/G/J=46/41/46/40，J−I−1、J−G/A−6，未过继续门、不扩1091。G点估计同A但非劣未证。340新QA+18校准+旧70=428生成，300新裁判；旧2usage未知保留。独立审计PASS，GPU累计4.9356h已释放。见T032_report.md。 |
| T031 | T030合成有效/真实NOOP根因诊断（user-directed） | T030 | DONE | - | 69逻辑/64新生成/63prefix全结清、独立审计PASS、T030未变，GPU0释放。未发现训练/加载接线bug；干预26真实自然格全部NOOP，减记录/升像素/源转录未唤起；base26有20接口失败且存在跨指标误修。换图干预跟随3/4、完整2/4，说明窄读图能力而非全面核验。短NOOP分支CE系数偏重3.06倍是待测机制；停止两记录value-only配方，保留绑定问题，不重训/扩量。见T031_report.md。 |
| T030 | 数值绑定干预训练与真实纠错小试（user-directed） | T029 | DONE | - | 两组同Qwen3.5-9B/64步训练与四格224真实+96合成全完成、0未决。confirm普通/干预patch均32/48，0胜0负、p1、PDF CI[0,0]；核心0/5、广义0/12修复，原正确24/24保留但均不改（各47合法NOOP+1共同回退）。两rewrite均31/48，救1损2；合成35/48→43/48未迁移。执行15/15 PASS、39必查原页复核全齐；不扩1091，GPU0释放。见T030_report.md。 |
| T029 | 双卡全1091题归因SDP相对SD及DocMemo的实际差异（user-directed） | T028 | DONE | - | 2026-10-23 18:43 UTC：全1091题/29条件及预定重复共31831结果全评、0未决，双GPU释放。同期SD621、仅摘要S661、work659、历史形态657、DocMemo652；work−SD净38(+3.483pp)，97.5%CI[+0.552,+6.476]、Holm.02734通过；主要收益是既有摘要生产资源包S（四背景净35–51），非短摘要单项或新增阅读算法。候选/本地9页帽未确认独立正收益；work−DocMemo仅7、区间跨0、Holm.6866，未确认稳定优势。旧36=38−2+7−7；旧20=7−2+7−(−8)。旧628/664/644不改，新方法继续暂停。 66986独立统计/3020829终审断言、12事实病例、全10流空目录恢复及最终科学审查PASS；数据/报告全交付，无新方法。 |
| T028 | SD实际改动完整因子归因，先跑36诊断病例（user-directed） | T027 | DONE | - | 完整8格与4例同seed重复共320全评、0未决；SD14→仅S25→SC26，S四背景净11–13、C0–1、local cap0。主要信号是既有摘要生产资源包替换，不能拆称短摘要/PDF文本独立贡献或分摊旧36。217生成/82新gpt-6-luna，GPU2占2212.580秒已释放；23538断言、6原文链、4996旧路径保护通过。不扩样/不试新方法/不重跑旧全量基线。见T028_report.md。 |
| T027 | 固定SDP继承模块与后续增量研究接口（user-directed） | T026 | DONE | - | 已固定SimpleDoc-local底座6类真实组件/24源绑定；历史664与未评无cap/单次工作版分开，旧36不再阻塞研究。读后事实适用性筛选仅设计3臂主M-G，未选样/未实现/未运行；342断言独审、旧源码/资源/成绩保护通过，0推理。见methods/SDP.md与T027_report.md。 |
| T026 | 核查既有对照设计、真实差异与组合效应，清理SDP工作配置（user-directed） | T025 | DONE | - | 原80题固定48/48净0，未入样1011题净36；候选实际改变25/80、原SD11题QA>9而小试全9、摘要×候选缺格、公共格5评分翻转。T010交互+2.383pp CI跨0；224分歧无额外重试。后续工作入口仅关闭cap/retry(0/1)，未跑未评；旧源/成绩保护、0生成/裁判/编码/GPU，不试新方法。见T026_report.md。 |
| T025 | 固定130赢/94输逐题轨迹分叉与优势路径核查（user-directed） | T024 | DONE | - | 全224题130赢94输原文/真实wire核查完成；互斥净差执行+17/选页+13/读+7/用−2/NA0/未知+1=36，find0不作缓存零效应结论。摘要模板271页、真实首导航暴露117题；旧2613文件不变，8448断言/534引用/251原图引用通过。0生成/裁判/GPU、固定基线不重跑、不试新方法；见T025_report.md。 |
| T024 | 缓存候选与官方在线候选配对归因（user-directed） | T023 | DONE | - | 固定原80题/本地摘要/legacy代码预算，仅换候选完整RQA；cached49/80 vs online49/80，4胜4负、0pp、p1、CI[-7.5,+7.5]pp，未确认候选优势。正式在线80/80复现旧SD；同集合55/不同25均描述，5原文分歧全复核。320生成/114新裁判支持118行+31旧raw+11执行0，0未决；15894审计+1654独立统计通过，380旧文件未变。GPU2累计2792.065秒已释放，不扩样/新方法/固定基线重跑。见T024_report.md。 |
| T023 | 既有页摘要来源配对归因小试（user-directed） | T022 | DONE | - | 80题80文档，同候选/legacy/预算仅交换摘要，完整选页→QA；local48/80 vs official47/80，7胜6负、p1.00、95%CI[-7.5,+10.0]pp，未确认优势来源，不等于无贡献。73题QA页集合改变；320生成/131新裁判+14旧raw复用+15执行0，0未决。12855断言与独立统计通过；GPU2累计2152.226秒已释放，固定18基线资产未改、不扩样/不试新方法。见T023_report.md。 |
| T022 | SDP来源核查、固定72题事实诊断及单方向公平小试（user-directed） | T021 | DONE | - | 来源55文件与公开前身匹配，上游基commit未知；72题原文复核完成（15执行/8选/8用/2读/2找/7NA/3未知/27正确）。同页同2调用事实抽取小试：dev普通4/12vs事实5/12，文档不交confirm7/24vs9/24，3胜1负p=.625、CI[-8.33,25]pp，原正确退化5vs3；未通过确认，不扩全量。144生成/41新裁判、0未决，GPU2会话514.114秒已释放，独立终审通过，固定基线未重跑/未改。见T022_report.md。 |
| T021 | 统一配置四套新基线与分阶段错误定位（user-directed） | T020 | DONE | - | 原生成/评分保留；revision_v2全3473同raw重抽完成，81恢复/31撤销，仅112变化重评、3361精确复用，无未决。全量正确SD628/SDP664/DocMemo644，DocLens共同200题133；16QA小试完成：旧length新16k4/4终答、32k2/4，续读4/6终答且2/6正确，未确认通用执行修复，不扩全量。3147明确终答复用、326路径分组待处理；GPU2已释放。交接时72题事实诊断未执行，现已在T022完成；见T021_revision_v2_report.md。 |
| T020 | SDP跨页证据补全60题开发诊断（user-directed） | T019 | DONE | - | fresh A32/60；40可答A/R/O=19/20/26，O救7损0、6真新事实；Q/G/C=33/30/36（6/5、5/7、4/0），C四修复均无新页、相对R未确认，关系/检查收益未成立。3控制器格式修复前后总分不变；677生成/330裁判，单GPU1两会话55.79–56.68min已释放；437原图重渲染/320对齐通过，不扩样。见T020_report.md。 |
| T019 | QA thinking/输出预算/抽取执行契约（user-directed） | T018 | DONE | - | 固定80题原抽取A/B/C/D=53/48/50/48；主D−C−2.50pp CI[−9.52,4.23]，D−B0 [−6.76,7.14]，未确认增益。C→D完整终答32→71，length48→3；抽取/NA信用问题已定位，同raw修正另列。346生成/373裁判/84.47min单卡服务已释放，历史及7未提交文件保留；不开发方法或解释历史优势。见T019_report.md。 |
| T018 | 统一gpt-6-luna确认legacy优势，条件性归因（user-directed） | T017 | DONE | - | legacy/官方/DocMemo=693/646/679；主差+4.31pp CI[1.82,6.84]，145/98、p=.00309。P1 parser80题+5.00pp CI[−4.76,14.93]；P2图片顺序80题−2.50pp CI[−8.75,3.53]，均未确认，按两因素停止。20+4原PDF病例；裁判2476/生成326（含4旧取消）/自建服务77.13min，最多同时1卡，已释放；旧数据及未提交工作保留。见T018_report.md。 |
| T017 | Legacy 首轮上的问题约束驱动证据补全（user-directed） | T016 | DONE | - | gpt-6-luna固定原240题：A/B/C=60.83/61.67/60.83%；C−B −0.83pp，95%CI[−2.92,1.25]，p=.6875；质量过、效果门未过，不扩1091。480真实轨迹、720完整判分、10题原PDF病例、9轨迹归档+480journal恢复及独立终审完成；自建GPU0服务/进程组/端口已释放。见T017_report.md |
| T000 | Environment inventory & migration | - | DONE | - | inventory in ENV.md; smoke-repro step voided by brain decision (rebuild baseline from scratch → T001) |
| T001 | Baseline rebuild → **reduced scope, see T001_AMENDMENT_brain.md** | - | DONE | - | models (sha256-verified), data v1+V2, embeddings 135/135, Qwen3.5-9B vLLM serving check PASS; see T001_report.md |
| T002 | Reproduce DocMemo + SimpleDoc (Qwen3.5-9B, MMLongBench) | T001 | DONE | 0 (server GPU0) | Historical gpt-5.6-luna R1/R2/R3=63.98/64.16/63.61; GPT-4.1 R1 corrected=70.21. Current gpt-6-luna legacy R2=63.43 (692/1091); R1 not rejudged. See EXPERIMENT_REVIEW.md |
| T003 | Official SimpleDoc reproduction (user-directed) | - | DONE | 0,1 | GPT-4.1 official raw 71.04→corrected 69.75 (761/1091), DocMemo corrected 70.21, legacy 74.34. Official not rejudged with gpt-6-luna; historical ranking only |
| T004 | Attribute legacy SimpleDoc+ advantage (user-directed) | - | DONE | - | Observational attribution only: retry/summary gain estimates withdrawn as causal claims. T010 does not isolate summaries; historical advantage remains unexplained |
| T005 | Contrastive page summaries vs normal short summaries (user-directed 2026-10-11) | T002 | DONE | 0 | Recount deepseek-flash: baseline 60.95 vs contrastive 59.12 (1091 each), p=0.177; no improvement detected; do not infer all summary changes ineffective |
| T006 | Evidence-sufficiency tracking pilot (user-directed 2026-10-11) | T002 | DONE | 2 | Historical deepseek-flash gain confounded by extra calls/consolidation; T014 gpt-6-luna rejudge604: 57.78 vs54.80, +2.98pp p=.127 n.s.; no stable controller gain established |
| T007 | Summary swap/remove diagnostic (user-directed 2026-10-11) | T002 | DONE | 1 | NULL RESULT: doc-summary swap/remove has no effect on QA acc (all deltas n.s.); control-vs-original agreement 89.7%; see T007_report.md |
| T008 | Reproduce MoLoRAG (user-directed 2026-10-12): base/MoLoRAG/MoLoRAG* retrieval + Qwen3.5-9B, full MMLongBench 1091; standing judge → gpt-6-luna (validated: 9/9 probes, 95.5% agreement) | - | DONE | 0,1,2 | Actual eval 1090 rows (duplicate-question merge): MoLoRAG* 39.91, base 38.35, MoLoRAG 35.60 (gpt-6-luna). QA budgets differ from legacy; GPUs freed |
| T009 | Reproduce DocLens (user-directed 2026-10-12): official code dwzhu-pku/DocLens @1d7e6e64; Qwen3.5-9B + 1091 MMLongBench + gpt-6-luna, same config as SimpleDoc+ | - | DONE | - | **PARTIAL: shard1 subset only (410/1091) per user directive 2026-10-14 — subset acc 68.05 (gpt-6-luna); nav precision 54.0/paper 55.1, recall 78.6/paper 97.3; 4 upstream bugs patched; GPUs freed**; see T009_report.md |
| T010 | SimpleDoc+ ablation retry ON/OFF × page-cap ON/OFF (user-directed 2026-10-14); attribution of existing gains, summaries fixed | - | DONE | 0,1,2 | Recount 1091: A0/A1/A2/A3=63.43/62.51/62.60/64.07. Retry/cap no stable gain detected; no causal conclusion about summary density |
| T011 | Oracle evidence pages vs +random vs +confusable distractors (user-directed 2026-10-14); "多几页是否伤害回答" | - | DONE | 0,1,2 | Recount 1091: E/ER/EC=69.11/64.07/66.82. Answerable ER -1.65 n.s., EC +5.31; NA -16.80/-28.69. E often gives NA empty input, not a realistic oracle ceiling |
| T012 | SLEUTH (arXiv 2511.22850) same-config repro + same-candidates control (user-directed 2026-10-14) | T011 | DONE | 0,1,2 | **Implementation audit: page/image ordering mismatch; method conclusions suspended.** Raw B/S0/S1=62.88/62.51/62.20 (n=1091/1091/1090); repair and rerun needed |
| T013 | Within-page region ablation: mask irrelevant / crop-zoom (user-directed 2026-10-14) | T011 | DONE | 0,1,2 | **INVALID region ablation: all 473 P1/P2 rows used full-page fallback (0 masks, 0 crops, no upscale).** Withdraw no-benefit/no-localizer conclusion; see T013_report.md |
| T014 | Rejudge T006 and isolate recorded final-answer consolidation (user-directed 2026-10-16) | T006 | DONE | - | gpt-6-luna pilot604: R2 54.80 / full57.78 / no-consolidation55.79; full−R2 +2.98pp p=.127 n.s.; consolidation NA+24/A−12 on fixed traces. 9/9 probes, zero unresolved judge errors; see T014_report.md |
| T015 | Operator-conditioned evidence coverage vs fixed/generic/claim controls (user-directed 2026-10-16) | - | DONE | - | gpt-6-luna same240 six arms F0/F1/O0/O1/G1/C1=59.17/58.33/63.75/62.50/60.83/61.25; O1−G1 +1.67pp p=.388. Performance and format-quality gates failed, no full expansion; full PDF/identity/prefix audit passed, zero unresolved judge errors, own GPU0 server stopped. See T015_report.md |
| T016 | Quick audit of complete iterations, incremental evidence and stopping (user-directed 2026-10-16) | T015 | DONE | - | R2 logs1091: 2 retrievals/1 QA, repeated pages and unused query feedback; local DocMemo also lacks a second QA at max_round3. Reused240 traces + fixed80 prefix rejudge, 96 novel judgments, no GPU. Extra reading signal but no stable operator advantage; explicit-cycle runner and optional full-summary pool added, stub integration only, real5/8-cycle quality untested. See T016_report.md |

Stage03 post gate PASS: independent28553sources/278787raw assertions, root-byte3437730b, separate post-index70cab11b and root empty-restoree776f715, peerfb762e1d; freeze/push precedes separate ordinary workers4. No aggregate analysis.

2026-10-23 17:30 UTC末期前证据门：root与独立closed-parent终审均PASS31815真实来源/310783原raw断言，10341裁判全结算。26父regular及17474已结清生成账本由seal be5e1211绑定；4个新immutable raw以原archive组件分21parts、global仅追加至9项(index12a73b9f)，builder空目录实复原4文件，root另在空目录实复原全9项(638860de)，旧parts/原raw全字节保留。root physical205MB原位保留并通过分片索引复现，仅从git跟踪排除。源/模型/预算/有效判分不改；先冻结推送，之后才0API finalprepare及实际独审，当前final目录/新API/总体效果仍未启动。
