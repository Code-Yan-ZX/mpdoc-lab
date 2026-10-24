# T032：判分前核实物理PDF聚类

日期：2026-10-24。v3确认生成进行中，尚无新裁判请求或正确性评分。

静态核对冻结计划中的PDF SHA256发现：开发8题为8个不同doc_id及8份不同物理PDF；确认80题为80个doc_id、79份不同物理PDF。开发与确认的物理PDF hash交集为0。

重复hash对应`mmlb-0989`（single，`SAO-StudentSupport_Guidebook-Content.pdf`）及`mmlb-0552`（NA，`StudentSupport_Guidebook.pdf`），为同一份学生手册的两个文件名。保留全部80身份、已有生成及原始问题，既不更换样本也不删除问题；该事实修正“80份独立PDF”的先前描述，不改QA输入、校准、预算或继续门。

最终总确认统计保持80题分母，document-cluster bootstrap以实际PDF SHA256为簇，共79簇；重复PDF的两题共同被抽取，分母随重采样簇大小计算。各stratum分别报告题数、doc_id数和物理PDF数。旧的题级McNemar及两主比较Holm值保留为参照，明确其题独立假设不由本样本保证；不据此声称已控制簇内相关，主要不确定性依据为物理PDF聚类区间。不新增或择优挑选统计检验。

仅修正`analysis.py`与独立`audit_completed.py`的聚类身份及相关说明。初始v3 grading freeze及这两份源码已按原SHA保存于`pre_call_versions/grading_freeze_v3_initial.json`和`pre_call_versions/pdf_cluster_audit_sources_v3/`。在首次裁判前单独更新grading freeze，加入本登记；生成plan/freeze和16个生成绑定源码不变，所有QA请求仍使用原v3计划。独立审计会核实80题/79物理PDF、开发隔离及按簇重算统计。
