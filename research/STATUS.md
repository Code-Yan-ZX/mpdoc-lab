# STATUS

**研究主线（2026-12-03）** 跨页续表中可追溯的列头角色与数值绑定。冻结同裁片跨行重组与目标行之前最近列头的候选组合，在按模板去重的缺列头新 PDF 上验证。见 [T090 研究主线](reports/T090_report.md#研究主线)。

**当前结算（2026-12-03，T090）** 456 篇完整复放。严格正确由 363 提到 412，同裁片跨行重组与行前最近标题事后合用为 431，缺标题子组 94→136/154。四段预算保留 48.9% 标题词并得 403/456。组合组余错为 15 个标题裁片、3 个列投影、7 个数值候选。外部 12 份 BLS 原件两种模板为 0→9，事后深裁片为 12/12。同窗 PyMuPDF 找表两臂 160 和 77，跨行重组 418。OvisOCR3 因吞吐将 24 篇计划缩为平衡 8 篇，双值 5/8 对原生 7/8，六篇完整子集均为 5/6。模型服务已释放。见 [T090 报告](reports/T090_report.md)。

**当前执行（2026-11-20，T064，10:15快照）：** GPU2正式推理持续运行；原8B584/1091（422正常终答、162已知执行失败），作者训练8B3/1091接口题，共587/2182（26.9%）。162失败为160轮次上限+2响应token上限；无unknown、原生OOM/传输错误迹象，正常终答不等于答对。正式自00:23开跑，先base再insight；当前未启动standing判分，暂无准确率。持续状态见results/T064/controller_state.json、报告reports/T064_report.md。

**当前结算（2026-11-19，T063）：** 官方InSight-doc小规模复现完成：同作者放大Agent核心、原Qwen3-VL-8B对训练8B，2接口后12正式开发PDF为4/12→6/12，3胜1负净+2（+16.67pp；PDF配对95%区间[-16.67,+50]pp）。正式tokens569765→446768（-21.59%），生成52→48、完全重复原框19→0。三胜含两拒答/一原表数值，负例为公司电话范围关系；两基础模型轮次耗尽在训练版仍0，不贡献增分。118生成/26真实裁判/28标签全结清，1054唯一PNG/90裁剪/standing原响应/冻结源与owner独审PASS，GPU0自有进程已释放。PEAR另14400评分重标CPU验证，完整QA入口缺data不报成绩。非原论文全表复现、非9B新策略增益，未扩1091；见reports/T063_report.md。

**当前结算（2026-11-18，T062）：** 互补探索原型按预注册接口门停止。2接口/三臂6输出均有效，但两题均只有最终数量关系，26真实观察全部unknown，局部Figure→Appendix线索未进入账本，动态与固定选页相同；正式0/16、效果NOT_EVALUATED。32生成/2裁判、6标签全部结清，独立来源与raw/成本/旧基线/owner释放审计通过。局部事实累积及范围关系修订仅设计，详见reports/T062_report.md。

**当前执行（2026-11-11）：** T060八方向已完成独立原型与匹配对照、90PDF盲选分割和CPU训练数据准备；统一脚本scripts/t060_launch.sh将自动完成真实smoke、64步双条件LoRA、40开发PDF推理、standing判分和报告。训练/校准与自然留出分离，旧结果不作本批选样依据；非SOTA确认。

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
| T064 | 官方InSight-doc全1091题受控复现（user-directed） | T063,T053 | RUNNING | GPU2正式推理 | 11/20 10:15：base584/1091、insight3/1091，共587/2182（26.9%）；base162执行失败（160轮次+2响应上限）、unknown0。2931 native已收到、1当时在途；无OOM/传输异常迹象。未判分，无准确率；后续自动续base再insight，见实时状态。 |
| T063 | 官方开源文档Agent与路由组件复现（user-directed） | T029,T062 | DONE | GPU0已释放 | 官方InSight-doc8B同核心对原8B，正式4/12→6/12（3胜1负，CI跨0），tokens-21.59%；118生成/26裁判/28标签结清。raw图/评分/成本/进程独审PASS；PEAR仅CPU组件，非原文全表或9B改进，不扩1091。 |
| T062 | 未确认关系驱动互补探索开发小试（user-directed） | T029,T060 | DONE | 已释放 | 按接口门停止：2接口×3臂全valid但锚点0，26实际观察均unknown、动态/固定选页相同，正式0/16、效果NOT_EVALUATED。32生成/2裁判及6标签结清，来源和独立raw/成本/基线/释放审计PASS；下一版局部关系累积仅design_only。 |
| T060 | 八文献方向独立实现与统一批量执行（user-directed） | T059,文献设计 | RUNNING | 1推理/2训练 | 已实际启动tmux:t060_batch，66 CPU测试通过、plan封存、两选择头已训；当前GPU1/2各空闲20311MiB，资源队列等待33580/36864MiB且稳定60秒后自动smoke/训练/推理/评估。40开发PDF，暂无新模型成绩；总截止2026-11-12T17:51:40.030950+08:00。 |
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
