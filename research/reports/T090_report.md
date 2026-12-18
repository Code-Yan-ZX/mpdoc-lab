# T090 续表绑定的归因、消融与公开基线

2026-12-03。T090 补做续表绑定的误差归因、组件消融、角色交换、预算重放、解析器对照和外部 PDF 迁移。沿用 T089 的自动目标行和 456 份原件。原先 24 篇确认件作为本轮开发，其余 432 篇用于冻结组件对照。全队列此前已用于 T089。每篇只有同时命中两项有序数值、两个数值源框和两个角色标题源框才计严格正确。

## 归因和可达上限

T089 严格正确 363/456，449 篇的自动选中行含两个正确数值源格。86 篇有正确数值候选而未获严格正确。按最早可观测阶段分为 54 篇标题框已被读区覆盖但未完整解析、20 篇至少一项真实标题在读区之外，12 篇两条正确链接都存在却被其他候选压过。标题框覆盖以面积 80% 为阈值，少量关键字符仍可能被裁掉。25 篇的旧预测至少选了一项落在所有标注表段框之外的标题。原表框边界也可能略窄。 [逐题归因](../results/T090/oracle_observed_details.jsonl) · [阶段汇总](../results/T090/oracle_observed_summary.json)

用参考源标题及其真实物理框补齐观测，保留同一自动数值行、目标框和原绑定器，严格结果为 **443/456**。再给目标的参考表框是 **447/456**。在两侧参考框下采用中心加左右边缘位置的列坐标方法为 **449/456**。这些受控干预表明，在本队列的可追溯标题绑定上仍有显著空间。精确参考框有时比自动框更窄，且参考标题也可能引入多个候选，因此受控干预可以伴随少数原先成功的退化。实际数值池上限 449/456 与参考观测实验单列。 [冻结真值实验](../results/T090/oracle_frozen_details.jsonl) · [列投影控制](../results/T090/geometry_oracle_summary.json)

剩余七篇数值候选失败已逐篇重读原件。五篇属于跨行的真实标签，一篇为同名行落到另一表段，一篇为相邻数字无足够横向空白被并成一个非数字串。原页 14 个目标数字都可读。此轮优先改证据在标题层的实际可用性。

## 同裁片的读器、表段和列投影比较

复放得到的 456 个旧绑定决策与 T089 逐题完全一致。表头重组保留自动选中行、数值候选、候选页和原读区，允许同一列的标题跨过邻列交错的文字行。表段归属实验选择目标行之前最近的可用标题。宽区补读另计新增区域和实际读取词数。 [回放清单](../results/T090/replay_execution.json) · [开发完整消融](../results/T090/assessment_development/summary.json)

一个既有根因例是 PMC11735256：旧绑定引用第 7 页下半区另一个表的 HR/SE，正确数值行却在该页顶部。限制读目标行之前的来源会改为第 6 页的同名角色，两个数值格保持，四框恢复为正确。该例属于此前开发组。带同编号重复标题的样本造成硬屏障掉分，所以分开考察同编号重复、可连接的表段和不同编号。 [同页错表核证](../results/T090/provenance_example.summary.json) · [表段规则](../results/T090/provenance_protocol.md)

| 配置 | 开发 24 | 冻结对照 432 | 全部 456 | 缺表头 154 | 重印表头 302 |
|---|---:|---:|---:|---:|---:|
| T089 | 19 | 344 | 363 | 94 | 269 |
| 去掉补读 | 9 | 173 | 182 | 46 | 136 |
| 同裁片跨行重组 | 22 | 390 | 412 | 121 | 291 |
| 跨行重组与列边缘投影 | 22 | 389 | 411 | 119 | 292 |
| 最多向上补两块宽区 | 20 | 366 | 386 | 95 | 291 |
| 目标行之前最近的标题 | 19 | 360 | 379 | 106 | 273 |
| 跨行重组与最近标题合用，事后探索 | 22 | 409 | 431 | 136 | 295 |

冻结 432 篇的同裁片组件净增 46，逐题 46 胜 0 负，效应 +10.65 个百分点，按文档配对重采样的 95% 区间为 [7.87, 13.43]。全 456 篇中列中心、左缘、中心与两侧辅助分别为 363、361、360。单独按最早标题取 359，限制上游但保持原几何排序为 376，基于表号的最近、硬屏障和连接分别为 377、375、375。上游最近为 16 胜 0 负，同时正确数值双源由 385 变 380，七个旧数值双源正确但旧标题错误的例子改为缺答。 [读器比较](../results/T090/assessment/summary.json) · [列投影](../results/T090/geometry_full_summary.json) · [表段归属](../results/T090/provenance_comparisons.json)

两项合用是在看到组件结果后做的探索。431/456 为同一组既有原件上的最好结果，较 T089 为 68 胜 0 负，较只重组为 19 胜 0 负。严格标题源角色由 767/912 到 866/912。剩余 25 篇分为 15 篇标题在裁片之外、3 篇标题被读到但列投影未生成正确链接、7 篇数值候选缺失。相关置信区间只描述该组复验的文档重采样波动。 [组合与逐题结果](../results/T090/followup_summary.json) · [剩余错误](../results/T090/residual_summary.json)

## 稳健性与读取成本

同裁片重组的 443 个完整候选在询问顺序交换后交换输出物理源，在裁片次序反转或匿名重编号后保持输出物理源。其余 13 个不完整结果也保持相同的空项或物理源。对另按同表段、两项字面可识别筛出的 426 篇，固定数值行和询问顺序，只交换两个真实列头的文字，426 篇都交换了物理数值格，其中 409 篇在原条件下严格正确。撤掉这两个标题观测均弃答。这个反事实实验只保留两块经观测的标题证据，同时控制了其他竞争表头。 [表示扰动](../results/T090/followup_summary.json) · [标题干预](../results/T090/title_intervention_summary.json)

| 读区策略 | 严格正确 / 456 | 标题裁片 | 标题区域原生词 |
|---|---:|---:|---:|
| T089、同区重组、两项合用 | 363 / 412 / 431 | 2,726 | 48,988 |
| 向上补最多两块宽区 | 386 | 2,852 | 51,720 |
| 只用排名前一表段并重组 | 129 | 452 | 3,094 |
| 只用排名前二表段并重组 | 332 | 904 | 9,268 |
| 只用排名前四表段并重组 | 403 | 1,668 | 23,946 |

四段策略使用旧基线 48.9% 的标题词，净增 40 篇，49 胜 9 负，属于在全量结果后增补的预算实验。标题词表示规定区域内允许读取的原生词，重组确实在同一区复读了 48,988 个词。八臂标题预测复放总计 14.5 秒 CPU 墙钟，另有 964.1 秒恢复原 T089 观测，包含冻结检测和表格重放。用已有裁片跑组合和预算探索另耗 1.05 秒。依赖整页题注元数据的变体另读了 936 页、422,950 词，用时 9.5 秒。 [读区与耗用](../results/T090/assessment/freeze.json) · [回放耗用](../results/T090/replay_execution.json) · [表号代价](../results/T090/provenance_full.summary.json)

## 解析器对照

PyMuPDF 的线段与文字找表器在 456 篇内各处理相同的 1,805 个物理页，均借用项目自动选中行的页码和标签锚点，并使用同一个列绑定器。严格正确分别为 **160/456** 和 **77/456**。同一上下文窗口内，项目旧读法为 **368/456**，跨行重组为 **418/456**。页窗限制有时也去掉了错表标题，因此这两个项目结果均比各自原范围略高。PyMuPDF 每臂读取 853,602 个原生词。 [同页窗兼容评分](../results/T090/pymupdf_matched_summary.json)

OvisOCR3 使用发布权重修订 `5b252386ba615bd464a5a26597560eaba87dae5c` 和作者的逐页解析及递归拼接脚本，用 100 DPI 全页图像。项目同窗方法用原生裁片和同一自动目标行。原定 24 篇因共享 GPU 的实测吞吐缩为原抽样中缺列头、重印列头各前 4 篇。八篇的真实目标行页和源标题页都在窗口内。

数字双值精确命中为 **OvisOCR3 5/8，项目旧法与同区重组均为 7/8**。缺标题组均为 3/4，重印组分别为 2/4、4/4 和 4/4。Ovis 有两篇请求超时导致部分解析，在八篇中保留计分。固定在六篇完整解析的子集，三组均为 5/6。Ovis 的五例正确答案均覆盖正确数值页的拼表来源页集合。官方脚本的拼表结果缺少可对照的原始单元格词框，物理四框指标只报项目原生两臂。两轮等待上限分别为 125 秒和 210 秒。这组观察验证了接口和数值对照流程，比较精度受小样本和超时影响。 [逐题试验](../results/T090/ovis_pilot_comparison_scores.jsonl) · [完整解析敏感性](../results/T090/ovis_execution.json)

八篇计分请求共 39 次、51 张输入图像、客户端收到 185,784 个 token。包含初跑后段尚未计分的病例，两轮共归档 76 次请求和 317,925 个已返回 token。自有服务退出并释放 GPU 占用。 [计分成本](../results/T090/ovis_pilot_comparison_summary.json) · [过程和释放记录](../results/T090/ovis_execution.json)

## 自然题与外部原件

MMLongBench-Doc 原始 1,091 题中，214 题的公开来源含表格，150 题同时是数值答案。更宽的自然题审计筛入 37 道比较题并复开人工标注所指的 45 个物理页。只有 4 道符合从同一物理行读两个量，其中两个为原生文字、两个为图像，四题的角色标题都在值所在页可见。另有不同物理行、不同表、派生量、分组歧义或来源难以核实。37 道候选中未核实到与当前方法同口径的跨页缺角色机会。该审计按样本和其标签页报告，不推断未筛入题的完整适用率。 [自然原问审计](../results/T090/transfer_natural_review.json)

MPDocBench 官方包提供页面图像，当前流程所用的原生词框与连续表格原始 PDF 无法从 ZIP 直接取得。另检查 24 份可下载的 ExtractBench 原 PDF，按当前编号表标题语法未获得合格匹配。 [MPDocBench 来源检查](../results/T090/transfer_mpdocbench_scope.json) · [ExtractBench 原件检查](../results/T090/transfer_extractbench_scope.json)
另取 FRASER 收录的美国劳工统计局 12 份原件，按整套自动检测、行定位、标题抽取和物理评分走完。同区重组从 **0/12 到 9/12**，标题源角色从 9/24 到 18/24，两臂同读 6,513 词。12 篇都有正确目标行和双值候选。9 份 CPI 是同一每月表格版式，全由 0 到正确，补齐的 `Unadjusted percent change` 标题框均与真值完全重合。3 份 PPI 都失败，冻结裁片底边约 93 pt，实际月份标题从 108 pt 开始。事后对照的 72 pt 深裁片确实读取到六个标题框，另接同一自动绑定器复验。两种外部版式都在续页重印标题。 [外部原件评分](../results/T090/transfer_evaluation/summary.json) · [外部逐版式诊断](../results/T090/transfer_evaluation/diagnosis.json) · [原件核验](../results/T090/transfer_bls_audit.json)

在了解 PPI 漏失原因后，增跑仅在不能给出两值时向下探一块本页目标表框的规则。最大深度为距自动表框顶部 72 pt，截止在目标行之前。三份 PPI 都触发并严格答对，外部探索组为 **12/12**，额外读取 3 个裁片、351 个词。既有 456 篇只触发一次，增加 40 词、结果持平。跨行重组与最近标题合用在外部同裁片仍为 9/12。72 pt 在 PPI 数据上选定，迁移确认应使用新的表式。 [外部自动复验](../results/T090/transfer_followup/summary.json) · [既有原件复验](../results/T090/followup_summary.json)

## 研究主线

主线定为**跨页续表中可追溯的列头角色与数值绑定**。先定位目标行，再跨页找回角色对应的列头，最后输出两个数值及其源框。角色由实际列头语义确定。列头文字交换时，数值格坐标固定，绑定随角色交换。

以同裁片跨行重组作为已验证的组件基线，将它与目标行之前最近标题的组合冻结为下一轮候选。主要验证集使用按模板去重、续页确实缺列头的新原件，同时保留重印列头的对照。主指标沿用两个数值与四个源框的严格正确率，并报告列头缺失组和读取量。错例优先核查裁片覆盖。72 pt 补读仍是 PPI 上调整的探索条件。自然题覆盖和跨方法优劣分别沿用当前审计范围与配对分母。

### 最接近的相关工作

**PubTables-QA** 已将跨页表格问答与单元格级支撑事实结合。其公开 v3 有 2,086 题，其中 26 题标记为 `cross_page_header_carryover`。全表筛查并查看原页后核实两道人写题已标注同一续行的两个数值及其前页列头框，两题均来自 PMC10768938 Table 2。本文可检验的差异是让系统为每个查询角色显式输出一条列头到值的对应关系，在物理核验的缺头模板上对两值和四框联合判分。公开数据卡及可访问的论文信息尚未核实到这一联立评分协议。 [PubTables-QA v3](https://huggingface.co/datasets/pubpub/pubtables-qa_v3) · [KDD 2026 workshop](https://respmultimodal2026.github.io/#papers) · [逐题审计](../results/T090/related_work_pubtables_qa_audit.json)

**LingDT-VL-OCR / FinDocBench** 已在无列头或重印相同列头时按列结构拼接表体，并给解析后的单元格回归物理框。其跨页拼接以整表 TEDS 评价，单元格定位以 C-IoU 评价。**OvisOCR3** 也有跨页拼表任务，本文此前用其官方脚本完成双值小试。**PubTables-v2** 的全文档任务覆盖表段连接及整表结构恢复，**POTATR** 输出逐页表、行和单元格结构及物理框。AWS Textract 的 `LINK` 接口已能保留原始几何并连接表段。 [LingDT-VL-OCR](https://arxiv.org/html/2603.11044v2) · [OvisOCR3](https://arxiv.org/abs/2610.33066) · [PubTables-v2](https://arxiv.org/abs/2512.10888) · [POTATR](https://arxiv.org/abs/2606.09788) · [AWS Textract](https://aws.amazon.com/blogs/machine-learning/postprocessing-with-amazon-textract-multi-page-table-handling/)

**DocAttriBench** 已将正文答案与来源区域联合评估，并检查来源对回答的必要性。其标注对象是文本、表、图像等版面元素。本文落实到跨页的列头词框与数值词框，要求证据在两个角色下分别对应。相应的机制证据来自固定数值及位置后的列头交换，以及不改变裁片的配对消融。 [DocAttriBench](https://aimagelab.github.io/DocAttriBench/)

**ExtractBench** 已经对结构抽取的每个数值联合检查内容和源框，公开 S3 包包含跨页表。本文的额外约束落在两个显式指定的角色，每条链接同时引用早页列头和续页数值。 [ExtractBench](https://arxiv.org/html/2607.29677)

## 冻结组合的新 PDF 验证

主队列有四份新原件，一份对应一个表格模板。三份续片物理缺两项列头，来自 Psychiatria Polska 的竖排网格和分组相关系数两种版式，以及 Cureus 的横向分组延续表。第四份是 EconStor 的重印对照。三个缺头题的实物列头都位于目标页的紧邻前页。Cureus 原件的 ID、字节散列和首页散列均未见于历史队列，但旧 456 份中有 120 份具有该出版方和生成器。题目依据实物构造，输入包括表号、行标签和字面角色。 [输入清单](../results/T090/transfer_missing/cohort_input.jsonl) · [原页核验与来源框](../results/T090/transfer_missing/cohort_reference.jsonl) · [来源与模板审计](../results/T090/transfer_missing/cohort_audit.json)

同一自动锚点产生的页窗内，原生四臂使用相同裁片。冻结组合只重读原裁片词框。PyMuPDF 1.28.2 的 `lines` 和 `text` 以及 POTATR v1.1-Pub 读完整页窗，借用相同自动行页和标签锚点，并在自己解析出的表中恢复数值行，随后接同一个几何绑定器。POTATR 使用发布权重、作者推理代码、100 DPI 图像和原生词框，按模型单元格中的词框并集评分。全部原件都进入分母。 [协议](../protocols/T090_paper_evidence.md#冻结组合的新模板验证) · [POTATR 版本与权重](../results/T090/transfer_missing/potatr/freeze.json)

| 方法 | 缺头双值 / 3 | 缺头四框 / 3 | 缺头联合 / 3 | 重印双值 / 1 | 重印四框 / 1 | 重印联合 / 1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| T089 | 0 | 0 | 0 | 1 | 1 | 1 |
| 同裁片跨行重组 | 0 | 0 | 0 | 1 | 1 | 1 |
| 行前最近列头 | 0 | 0 | 0 | 1 | 1 | 1 |
| T090 冻结组合 | 0 | 0 | 0 | 1 | 1 | 1 |
| PyMuPDF `lines` | 0 | 0 | 0 | 0 | 0 | 0 |
| PyMuPDF `text` | 0 | 0 | 0 | 0 | 0 | 0 |
| POTATR v1.1-Pub | 1 | 1 | 1 | 0 | 0 | 0 |

双值是按角色顺序精确命中两个数。四框分别检查两个列头和两个数值框的物理页与 IoU ≥ 0.5。联合要求两列同时答对数值和框。本轮冻结组合与 T089 联合比分逐题全平。POTATR 是缺头组唯一命中方法，原生四臂只命中重印对照。合并两层后冻结组合对 POTATR 一胜一负，缺头组零胜一负。 [原生和 PyMuPDF 逐题评分](../results/T090/transfer_missing/scores.jsonl) · [POTATR 逐题评分](../results/T090/transfer_missing/potatr/scores.jsonl)

| 原件 | 标注列头页 → 数值页 | 缺头失败追踪 |
| --- | --- | --- |
| PP-PLENCEL | 6 → 7 | 两个数值都在正确自动行候选中，两处竖排标题均被原裁片覆盖。按横行分组把 `Friedman test` 和 `T1 vs. T3` 拆开，未形成任一角色边。 |
| PP-RADZIWILLOWICZ | 5 → 6 | 第 11 页出现同名完整行，触发旧锚点跳过跨行匹配。第 6 页跨两行打印的目标标签未产生有效自动行，所有臂均无页窗。 |
| PMC11658854 | 3 → 4 | 两个数值在正确行，第 3 页裁片下沿 750.84 pt，两个列头的 `blocker` 从约 751.48 pt 开始。T089 把正确的一个数字连到第 5 页 Table 3 的同名列头。冻结组合排除了这条后页来源并弃答。POTATR 命中第 3 页两列头和第 4 页两数值。 |

三个有锚点原件的窗口都包含参考列头页，三例的数值候选均齐。两处缺头失败发生在裁片覆盖或列头解析，另一处在行定位。四个原生臂共享 24 个裁片、418 个可见原生词，重组另在相同区域复读 418 词。三种公开解析臂分别读取 12 整页、4,140 个原生词。原生及 PyMuPDF 实跑每原件 CPU 墙钟合计 25.51 秒，含上游定位和复放。POTATR 实跑 10.76 秒，加上游定位需另计。方法之间的读区和前处理费用分别记录。 [预测和运行收据](../results/T090/transfer_missing/prediction_receipt.json) · [费用与分层汇总](../results/T090/transfer_missing/summary.json)

另做一份 SEC 13F 续表敏感性测试。ExtractBench 发布件是实际申报表的浏览器打印 PDF，查询的 `Table 1` 指第一张表，原页无印刷编号。第一页有两个列头，第二页 `AIR PRODS & CHEM` 行为 119,682 和 412，另一物理列恰好也出现 412。冻结方法定位到第二页并取齐两个参考数值候选，但同窗裁片未覆盖两个列头。原生、PyMuPDF 和 POTATR 各臂的双值、四框、联合均为 0/1。该例作为无编号表压力测试单列。 [SEC 来源审计](../results/T090/transfer_missing/sec_unnumbered/cohort_audit.json) · [原生与 PyMuPDF 评分](../results/T090/transfer_missing/sec_unnumbered/scores.jsonl) · [POTATR 评分](../results/T090/transfer_missing/sec_unnumbered/potatr/scores.jsonl)

### 论文主张与故事线

论文主张应落在**跨页数值的角色关联需要独立验证**。每条输出由角色、数值和两处物理来源组成。即使某项数值读对，关联到后页另一张表的同名列头也会改变证据含义。纠正这种错误需要同时检查列头的物理可见性、行前来源和列位。现有 456 份旧原件支持同裁片重组改善绑定，以及在经筛选的交换干预中，列头文字控制绑定方向。新队列表明两项规则的增益受行定位和露出证据的限制。当前足以报告绑定机制与其失效范围，跨模板稳定增益需要更大独立验证。

论文叙事从 PMC11658854 的可复查错引开始。先定义两条带来源的有序关联和联合指标，再用原 456 份误差归因说明正确数值候选为何不足，接着用同裁片消融和固定数值格的列头交换隔离角色机制。最后用新原件和公开解析器展示迁移边界，把失败逐项归到行定位、证据覆盖、文本重组和绑定。PubTables-QA 的人写题为从字面角色输入扩展到自然问题提供了已公开的切入点。

关键证据仍缺三项。

1. **独立模板上的有效性。** 扩充实物缺头样本，按出版方或生成器留出，覆盖跨行行标签、旋转列头和同名错表。在锁好的样本上区分固定裁片、表头覆盖和行定位的贡献。当前三个缺头题只来自两家出版方，严格命中为零。
2. **带物理框的完整拼表对照。** 在同页窗比较先连接表段、继承列头、再按题取值的公共系统或可复现组合，并保留四个物理框。现有 POTATR 对照检验逐页结构解析和通用绑定，OvisOCR3 的旧小试只支持数值与来源页比较。
3. **自然问句与来源压力测试。** 将自然提问解析为目标行和两个角色，逐题测端到端失误。增加数值相同但源框不同、同页后表重名、行前重名和缺读区等例，单独测正确数值的错误来源率。原交换干预在固定数值格与简化标题竞争的条件下成立，完整竞争场景还需互换角色与撤掉真来源的核查。

## 四臂真值干预与下一轮优先项

在三个缺头新原件和无编号 SEC 错例上运行四臂。三个有自动锚点的样本逐例复现封存决策。参考行由原生词框重新读取，保留全部 13、2、6 个候选数值及原目标表框。参考列头仅将原文和原框补入重合的自动表段框。所有条件使用同一个行前最近绑定器，保留原有竞争列头。表中每格为「正确数值数、正确源框数」，框按相同物理页且 IoU ≥ 0.5 评分。 [干预协议](../protocols/T090_paper_evidence.md#四臂真值干预诊断) · [逐例四臂评分](../results/T090/transfer_missing/oracle_diagnostic/scores.jsonl)

| 原件 | 页窗 | 原观测 | 只补真行 | 只补真列头 | 两者都补 |
| --- | --- | --- | --- | --- | --- |
| PP-PLENCEL | 5–8 | 0/2，0/4 | 0/2，0/4 | 2/2，4/4 | 2/2，4/4 |
| PMC11658854 | 2–5 | 0/2，0/4 | 0/2，0/4 | 2/2，4/4 | 2/2，4/4 |
| SEC-13F-LOOMIS-2026Q1 | 1–3 | 0/2，0/4 | 0/2，0/4 | 2/2，4/4 | 2/2，4/4 |
| PP-RADZIWILLOWICZ，无自动锚点 | 4–7，参考行页设窗 | 0/2，0/4 | 2/2，4/4 | 0/2，0/4 | 2/2，4/4 |

前三例补真行后，数值候选及其物理框与原观测完全一致。只补真列头分别恢复 `0.005, 0.001`、`29.2, 27.3` 和 `119,682 / 412`，每个角色恰好出现一条真实且在行前的可选边。SEC 保留另一列里同为 `412` 的数值格，输出指向第 2 页正确的股份列。

PP-RADZIWILLOWICZ 的原流水线页窗为空。单独诊断从参考行在第 6 页确定共同窗口 4–7，用原检测器与裁片策略重新获取共同观测。只补行的条件保留五个原生数值候选，使用第 5 页自动读出的两处标题，得到 `0.410**`、`0.09` 和四个正确源框。第 5 页 Table 1 和第 6 页 Table 3 的同名标题仍受原表号与先后规则约束。只补列头的条件没有数值行。这个结果衡量给定诊断窗口和读区后的可达性，自动定位仍需要处理跨行标签。 [预测、候选池和实际读区](../results/T090/transfer_missing/oracle_diagnostic/predictions.jsonl)

**下一轮先改证据获取。** 三个已定位行样本只补列头就全部恢复，涵盖竖排解析、截断和读区未覆盖。优先做缺角色触发的同表上游复读，以同等读取预算的普通扩展为对照。无锚点例单独改进跨行标签召回，再以自动页窗核验。当前绑定器作为固定基线，四例均已在证据补齐后产生正确的物理关联。结果只覆盖这四个干预案例。

## 上游列头补读与等预算扩裁

固定自动行、数值池、表框、前二后一页窗及行前最近绑定规则。缺角色时先按原页文字方向重组原裁片，然后在相同的候选表段范围内比较整宽物理顺序扩裁和按缺失角色选词。两臂共享解码，新增原生词逐例等量，每例上限 48。页级原生索引文字量单独计入共享成本。开发初跑发现 SEC 的标题用词已经读全，但跨四段的标题未拼成。之后在两个臂共享的解码中允许至多四段及更宽的同列行间距，最终版用于新模板验证。 [冻结协议](../protocols/T090_paper_evidence.md#按缺失角色补读上游列头) · [初跑结果](../results/T090/upstream_reread/development_initial/scores.jsonl) · [开发回放](../results/T090/upstream_reread/development/scores.jsonl)

| 旧错例 | 原窗 | 冻结联合 | 原区方向重组联合 | 普通扩裁联合 | 按角色补读联合 | 每扩读臂新增词 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| PP-PLENCEL | 5–8 | 0 | 1 | 1 | 1 | 0 |
| PP-RADZIWILLOWICZ | 空 | 0 | 0 | 0 | 0 | 0 |
| PMC11658854 | 2–5 | 0 | 0 | 1 | 1 | 48 |
| SEC 13F 无编号续表 | 1–3 | 0 | 0 | 1 | 1 | 45 |

开发自动分母中，冻结方法为 0/4，原区方向重组为 1/4，普通扩裁与按角色补读均为 3/4。四臂列头错引和数值框错引均为零，弃答角色依次为 8、6、2、2。原裁片词量 442，方向重组臂和两个扩读臂共同索引 2,334 个整页词，其中 152 个原裁片词可复读。两个扩读臂各新增 93 词。PP-RADZIWILLOWICZ 另用参考页窗 4–7 固定真实行，已有列头足够，四臂均联合正确且新增零词。 [开发读量与比分](../results/T090/upstream_reread/development/summary.json)

### 新模板验证

新队列在预测前冻结。四份均为编号续表，两个目标列头都确实缺失。三份来自不同期刊的正式排版 PDF，一份是 Scientific Reports 官网的已接受稿，正式版将表格排在一页内。PLOS ONE 原件保留上层分组名。每臂逐题固定自动页窗和行候选，错页样本也计分。 [新原件核验](../results/T090/upstream_reread/holdout/cohort_audit.json) · [逐题评分](../results/T090/upstream_reread/holdout/scores.jsonl)

表内成绩写作「正确值数 / 正确框数」，满分 `2/4` 表示双值四框联合命中。错引分别统计被选中的错误列头框与错误数值框。弃答按角色计数。

| 新原件 | 同页窗 | 冻结、原区方向重组 | 普通扩裁、按角色补读 | 两扩读臂错引列头、数值框 | 冻结→扩读弃答 | 原裁片词／共享页索引词／每臂新增词 |
| --- | --- | --- | --- | --- | --- | --- |
| Acta Ortopédica Brasileira | 1–4 | 0/2 | 0/2 | 0、2 | 0→0 | 27／0／0 |
| Juntendo Medical Journal | 4–7 | 2/4 | 2/4 | 0、0 | 0→0 | 30／0／0 |
| PLOS ONE | 5–8 | 2/4 | 2/4 | 0、0 | 0→0 | 29／0／0 |
| Scientific Reports 已接受稿 | 11–14 | 0/0 | 2/4 | 0、0 | 2→0 | 185／697／36 |

两个扩读臂均由冻结方法的 2/4 提到 3/4，零胜零负。Scientific Reports 使用共享读区从第 12 页找回列头，绑定第 13 页的 445 和 139。在 Acta Ortopédica Brasileira，自动选中第 3 页的一行，输出 24 和 48，两个数值框都错。真正编号为 `32` 的行在第 4 页。两角色已有列头边，触发规则不启动扩读。跨模板的实跑说明扩读能补救缺头弃答，也保留了已存在的错行风险。原始观察与预测用时 23.88 秒 CPU。 [汇总](../results/T090/upstream_reread/holdout/summary.json) · [预测与读取词](../results/T090/upstream_reread/holdout/predictions.jsonl) · [冻结收据](../results/T090/upstream_reread/holdout/receipt.json)

48 词上限下，两臂在所有触发例都读完了候选词池，因此读取的词集合相同。为检验词选择，把上限减半到 24，用相同封存页窗和行重放。三个触发例中，两臂各读 24 词，PMC11658854、SEC 及 Scientific Reports 的词集合分别只重合 12、16、14 个词。开发队列两个扩读臂均 2/4，SEC 的按角色臂多恢复一条真实的角色与数值关联，但仍缺另一条。新模板两臂仍为 3/4，错引与弃答相同。这轮支持保留方向感知的重组与上游扩读，按角色选词的联合命中优势仍待证。 [24 词开发重放](../results/T090/upstream_reread/budget_24/development/scores.jsonl) · [24 词新模板重放](../results/T090/upstream_reread/budget_24/holdout/scores.jsonl)

### 跨行行标签召回

单独验证 T089 的跨行候选抑制和几何拼接容差。16 个开发与历史病例包括此前无锚点的 PP-RADZIWILLOWICZ、7 个历史数值池残差和 8 个普通行对照。评估物理行是否正确，以及候选池是否同时含两个精确数值及原框。组间共用表段检测和原排序。 [行定位协议与清单](../results/T090/upstream_reread/row_recall/cohort_receipt.json) · [逐例行定位分数](../results/T090/upstream_reread/row_recall/scores.jsonl)

| 行召回策略 | 物理行 / 16 | 双值带源框在候选池 / 16 | 错页 | 弃答 |
| --- | ---: | ---: | ---: | ---: |
| T089 | 9 | 8 | 2 | 5 |
| 保留被同名单行抑制的跨行提议 | 9 | 8 | 2 | 5 |
| 允许按字号换算的垂直重叠 | 9 | 8 | 2 | 5 |
| 两项合用 | 10 | 9 | 2 | 4 |

合用只恢复 PP-RADZIWILLOWICZ 的第 6 页目标行。该行的五个原生数值均被保留，原题注逻辑仍可能将该行的自动框挂到下方 Table 3。八例普通行的自动选择不变，七个历史残差也不变。核查历史残差后再做一次几何扩展，正行距上限增加 0.25 pt，并接受水平中心对齐。知情开发条件下物理行从 9/16 到 15/16，双值及原框候选从 8/16 到 14/16，错页从 2 到 1，八例普通对照均保留正确行。五个归因到跨行标签的旧残差全部恢复。 [锁定四臂汇总](../results/T090/upstream_reread/row_recall/summary.json) · [事后扩展结果](../results/T090/upstream_reread/row_recall/archive_extension/summary.json)

新队列四个标签均为单行。这四份上，锁定四臂和事后几何扩展均为 3/4 正确行、3/4 双值及源框在候选池、1/4 错页。和列头实验所用的 T089 自动行及表框逐例完全一致。新队列验证了单行选择的保持，独立跨行标签的召回收益仍待验证。 [新队列行比较](../results/T090/upstream_reread/row_recall/holdout/summary.json) · [事后扩展的新队列](../results/T090/upstream_reread/row_recall/holdout/archive_extension/summary.json)

## 受限词预算的跨模板补读验证

预测前核验 11 份不同模板的原 PDF，续段都没有重印所查的两个列头。两份在共同读区内没有新增候选词，按预定规则排除。封存其余 9 份，候选池为 31–194 词。每例提供参考物理行，数值候选从原件全行重抽。两臂共用 T089 检测表框、参考行前二后一页窗、原页方向解码和行前最近列头的绑定规则。普通扩裁按裁片边界附近的物理顺序读词，按角色补读用原区的局部字面线索和目标行数值列位为两个角色轮流选词。所有样本都执行一次追加读取，每臂每例恰好 16 个原裁片以外的词，包含原区已能正确绑定的三例。 [协议](../protocols/T090_budget_validation.md) · [原件、版本及去重审计](../results/T090/upstream_budget_validation/cohort_audit.json) · [预测前冻结收据](../results/T090/upstream_budget_validation/freeze.json)

成绩为正确值数／正确框数，`2/4` 表示双值四框严格联合命中。框须角色一致、物理页相符且 IoU ≥ 0.5。错引按列头框、数值框分别计数，弃答按角色计数。读量列依次为原裁片、共享方向重组、共享整页词索引、每个扩读臂新增词。方向重组用的是原裁片内词。 [四框真值](../results/T090/upstream_budget_validation/cohort_reference.jsonl) · [逐例评分](../results/T090/upstream_budget_validation/scores.jsonl)

| 新原件 | 上游列头→续行物理页 | 共同页窗 | 参考值 | 候选词 | 原区 | 普通扩裁 | 按角色 | 普通错引头／值、弃答 | 按角色错引头／值、弃答 | 读量 |
| --- | --- | --- | --- | ---: | --- | --- | --- | --- | --- | --- |
| UT Texas | 19→20 | 18–21 | 14、50 | 79 | 2/4 | 2/4 | 2/4 | 0／0、0 | 0／0、0 | 140／34／308／16 |
| UCL Acta 存档稿 | 16→17 | 15–18 | 24、19.3 | 33 | 2/4 | 2/4 | 2/4 | 0／0、0 | 0／0、0 | 59／19／244／16 |
| ISRCTN 试验补充材料 | 2→3 | 1–4 | 67、76 | 50 | 0/0 | 0/0 | **2/4** | 0／0、2 | 0／0、0 | 99／7／296／16 |
| BMC QCD（PMC3616960） | 4→5 | 3–6 | 2.71、0.59 | 100 | 0/2 | 0/2 | 0/2 | 0／2、0 | 0／2、0 | 71／35／450／16 |
| Biomolecules（PMC11048520） | 7→8 | 6–9 | 480、6 | 83 | 0/0 | 0/0 | 0/0 | 0／0、2 | 0／0、2 | 261／23／331／16 |
| ERIC ED375128 | 28→29 | 27–30 | 109、127 | 31 | 0/0 | 1/2 | **2/4** | 0／0、1 | 0／0、0 | 35／3／204／16 |
| Philadelphia Fed | 29→30 | 28–31 | 0.41、0.041 | 69 | 2/4 | 2/4 | 2/4 | 0／0、0 | 0／0、0 | 94／37／635／16 |
| Bank of Maharashtra RFP | 90→91 | 89–92 | 53、0 | 194 | 1/1 | 0/0 | 0/0 | 2／2、0 | 2／2、0 | 317／111／582／16 |
| Kilifi ADP 2026 | 86→87 | 85–88 | 2000、1100 | 59 | 2/2 | 2/2 | 2/2 | 2／0、0 | 2／0、0 | 144／31／422／16 |

原区、普通扩裁、按角色补读的双值均对分别为 4/9、4/9、6/9，四框全对和严格联合均为 3/9、3/9、5/9。按角色对普通扩裁有两胜、零负、七平。两扩读臂逐题读取集合都不同，重叠 0–15 词。错引列头为 3、4、4，错引数值框为 2、4、4，弃答角色为 7、5、2。两臂各新增 144 词，共用原裁片 1,220 词、原区方向重组 300 词和整页词索引 3,472 词。16 词是新增证据预算，整页索引与表框检测仍有共同开销。以封存的预测和标注独立复算了 27 个评分记录、逐案例页窗及两臂逐词数量。 [汇总](../results/T090/upstream_budget_validation/summary.json) · [预测及逐词收据](../results/T090/upstream_budget_validation/predictions.jsonl)

两个新增命中都能落到具体的读词选择。ISRCTN 的按角色臂从第 2 页补齐两处 `splint`，把原区中的 `Long` 和 `Short` 分别绑定到 67 和 76。普通扩裁在同一预算中读到两列的样本量和表身词，两角色均弃答。ERIC 的两臂都读回 `Subject Four`，只有按角色臂同时读到 `Subject One` 中缺的 `One`，补出 109 及其两处源框。

其余四例显示三类边界。BMC QCD 的两标题框正确，但两个数值被交换。银行同名子列的上层年度语境未受约束，两扩读臂把原区的一次正确取值变为两次错值，输出 `0、53`。Kilifi 的真列头在允许读区外，两臂都取得数值而错引两个标题框。Biomolecules 的按角色臂读到了两处真标题的部分词，两臂均在 16 词内弃答。9 例是按读区和原件条件筛出的便利样本，包含一份带原始嵌入 OCR 的档案、机构存档稿和银行草案。缺头但无候选读区的样本没有计入主结果。

### 独立自动行定位

另冻结 6 份新 PDF 和 2 个已知开发对照。主实验使用的 9 份与此处全部新样本无重合。四臂依次为 T089、保留被同名单行抑制的跨行候选、按字框高度放宽跨行框重叠、二者合用。比较的是自动物理行以及该行是否同时召回两个准确值及其原框。两个指标在六份新原件均为 `3/6、3/6、4/6、4/6`，错页均 2/6。归档错例启发的几何扩展在这六例上与合用结果相同。 [冻结行定位清单](../results/T090/upstream_budget_validation/row_recall/cohort_receipt.json) · [逐例行定位评分](../results/T090/upstream_budget_validation/row_recall/scores.jsonl) · [几何扩展复验](../results/T090/upstream_budget_validation/row_recall/archive_extension/summary.json)

| 新样本 | 目标页 | T089→合用，物理行及双值源框候选 |
| --- | ---: | --- |
| Cichon，跨行标签 | 6 | 弃答→命中。约 1.54 pt 框重叠，单放宽重叠即恢复 `3.25、0.197` |
| Dutch HLQ，跨行标签 | 9 | 错在第 6 页→仍错。旧答案完整，冻结触发条件未重查同名行 |
| DergiPark，跨页重名 `Female` | 3 | 命中→命中 |
| Keller，跨页重名 `Female` | 8 | 命中→命中 |
| Cougot，跨页重名 `Female` | 6 | 命中→命中 |
| UNHAS，跨页重复数字行号 `17` | 8 | 错在第 9 页→仍错。第 5、8 页的两个真正 `17` 均进入候选，最终选中第 9 页第 `73` 行的内部值 `17` |

有印刷表号的三例重名文本对照均正确。数字行号只有一例，第二张附录表依靠人工按出现顺序编号，原件没有印刷表号。该例同时暴露表段范围和行号列判别问题。两个开发对照单独记录，PP-RADZIWILLOWICZ 仅合用时恢复，Acta 的错页维持。

### 论文主贡献的取舍

主张放在**受限读取下的跨页列头角色与数值绑定**。论文可以先展示原表上的“两个值都对、两个头都错”，再用等预算和固定真实行比较解释何时需要按角色取词。具体贡献是用角色调度有限的上游读取，并对每条角色到值的对应同时核验原列头和原数值框。当前的证据是两个可追溯的配对增益，及相同的错引总量。PubTables-QA 已有跨页表头与单元格证据，方法比较应围绕受预算限制的证据选择和有序角色级联合命中。 [相关工作对位](#最接近的相关工作)

投稿前优先验证两件事。先在预注册、模板独立且包含候选池为零的更大原件组中画预算—联合命中曲线，加入强同预算基线并保留错引指标和共享索引成本。再用同一组原件合上自动行定位，确认固定行上的增益能传到端到端。对 BMC 和银行优先做固定真实列头的列投影与年度组归属干预，对 Kilifi 单独定位表段候选缺失；这三类现有错例限制了扩读能解决的问题。重复行号和跨行标签留作定位鲁棒性分析。

## 复现入口

已保存逐题评分 JSONL，可直接复算本文分母和命中数。重新运行预测需要 MPDoc 环境及输入清单中带散列的原 PDF。重新检测和 Ovis 解析还依赖原版检测器、结构模型和对应的 Ovis 权重。重新构建 BLS 队列需要原工作环境的 T089 历史排除清单，已冻结的 BLS 清单可直接用于复验。以下命令在项目根目录运行。`binding.write_rows` 要求输出路径尚未创建，复验时先保管现有产物或使用新的输出目录。

```bash
python -m src.t090.attribution --observations research/results/T090/observations.jsonl
python -m src.t090.assessment predict research/results/T090/observations.jsonl /tmp/t090_assessment
python -m src.t090.assessment score research/results/T090/observations.jsonl /tmp/t090_assessment
python -m src.t090.followup predict
python -m src.t090.followup score
python -m src.t090.intervention
python -m src.t090.pymupdf_baseline predict
python -m src.t090.pymupdf_baseline score
python -m src.t090.compare_ovis --pilot
```

主结果和逐题数据见 [T090 产物目录](../results/T090/)。外部预测与其打分使用分离入口 [transfer_eval.py](../../src/t090/transfer_eval.py)。逐页解析与重构、模型请求和运行环境见 [ovis.py](../../src/t090/ovis.py) 及 [运行记录](../results/T090/ovis_balanced_repeated/ovis_launch.json)。

新模板队列的预测和评分可用以下命令复现。当前 MPDoc 环境需要单独的 `timm==1.0.31` 依赖目录来加载历史 Table Transformer 权重。本轮使用独立目录，权重和配置散列见运行约定。对照 PyMuPDF 的匹配窗口实现用历史记录复算得到 T089 的 368/456 和同区重组的 418/456。历史原范围内的冻结组合逐题复算 456/456 一致。 [运行约定](../results/T090/transfer_missing/run_contract.json)

```bash
cohort=research/results/T090/transfer_missing
output=$(mktemp -d /tmp/t090-transfer-reproduce.XXXXXX)
python=/home/yzx/doct/artifacts/envs/mpdoc/bin/python
deps=/home/yzx/doct/artifacts/T090/transfer/native_runtime
potatr=/home/yzx/doct/artifacts/T090/potatr

PYTHONPATH="$deps" "$python" -m src.t090.transfer_missing predict \
    "$cohort/cohort_input.jsonl" --out "$output"
PYTHONPATH="$deps" "$python" -m src.t090.transfer_missing score \
    "$cohort/cohort_reference.jsonl" --out "$output"
PYTHONPATH="$potatr/vendor/src:$potatr/deps" OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 \
    "$python" -m src.t090.potatr_baseline predict "$output/observations.jsonl" "$output/potatr" \
    --vendor "$potatr/vendor" --weights "$potatr/POTATR-v1.1-Pub.safetensors"
PYTHONPATH="$potatr/vendor/src:$potatr/deps" "$python" -m src.t090.potatr_baseline score \
    "$cohort/cohort_reference.jsonl" "$output/potatr"
PYTHONPATH="$deps" "$python" -m src.t090.transfer_oracles --out "$output/oracle_diagnostic"
```

四臂诊断读取已封存的新模板与 SEC 产物。用同一评分口径重算 16 个逐例结果，并逐臂重放绑定决策。运行收据记载实际 CPU 耗时 3.79 秒。 [干预运行收据](../results/T090/transfer_missing/oracle_diagnostic/receipt.json)

上游补读依次用 `src.t090.upstream_reread predict dev`、`score dev`、`predict holdout` 和 `score holdout`，其中 `predict holdout` 需要 `PYTHONPATH="$deps"` 加载 T089 冻结检测权重。按 `python -m src.t090.upstream_budget_replay --words 24` 可从其主实验封存观测重放敏感性结果。入口默认保留已有输出，复跑时将备份与结果路径分开。行标签实验的 `prepare`、`predict`、`score` 命令及归档几何扩展参数见 [运行脚本](../../src/t090/upstream_row_recall.py)。

16 词主实验可用封存观测重放，原始几何筛查也可用 `screen` 命令和 `screens` 下各批的输入与参考清单复跑。下列命令沿用上面的 `python` 和 `deps` 变量，在新目录写预测和分数。行定位的归档几何扩展用另一输出目录，并在 `predict` 时追加 `--archive-extension`。

```bash
cohort=research/results/T090/upstream_budget_validation
prior=research/results/T090/upstream_reread
output=$(mktemp -d /tmp/t090-budget-reproduce.XXXXXX)
cp "$cohort"/{cohort_input.jsonl,cohort_reference.jsonl,observations.jsonl,freeze.json} "$output/"
"$python" -m src.t090.upstream_budget_validation predict --out "$output"
"$python" -m src.t090.upstream_budget_validation score --out "$output"
PYTHONPATH="$deps" "$python" -m src.t090.upstream_row_recall predict \
    --input "$cohort/row_recall/cohort_input.jsonl" --out "$output/row_recall"
"$python" -m src.t090.upstream_row_recall score \
    --input "$cohort/row_recall/cohort_reference.jsonl" --out "$output/row_recall" \
    --check-frozen "$prior/development/observations.jsonl" "$prior/holdout/observations.jsonl"
```
