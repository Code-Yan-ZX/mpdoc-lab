# T058：原160题中DocLens全部48错例的逐题诊断索引

原standing分全部保持0。每例均新读历史B轨迹；来源仅作局部观察/继承旧源审，未完成每个PDF全文认证，不推断已能因果修复。

机器表为failure_index160.jsonl；下表的简述须连同所引JSON中的原观察和unknown阅读。

| 样本 | 已有终答与状态 | 来源/轨迹最窄诊断 | 详细记录 |
|---|---|---|---|
| mmlb-0032 | 2 (valid_final_standing_incorrect) | B把“this slide/Netherlands location images”绑定成标题页地图计数；与旧源审核查的建筑照片示例不是同一个对象集合，暂不能把分歧称缺检索页。 | [historical18.json](source_failures/historical18.json) |
| mmlb-0069 | None (valid_final_standing_incorrect) | 视觉标记/图例与集合交集读取；最终裁决又选择了空交集解释。不能仅靠最终选错断言一个已完整正确候选被丢弃。 | [batch_root.json](source_failures/batch_root.json) |
| mmlb-0073 | There are no nodes that appear in all three clusters. (valid_final_standing_incorrect) | 空集合/错误前提与NA响应口径问题；不能据原0分就称模型未看清图。 | [batch_root.json](source_failures/batch_root.json) |
| mmlb-0091 | Select a focus mode (valid_final_standing_incorrect) | B对左右空间关系的描述与既有B原图源审冲突；具体图标指代及文档全局拒答仍有歧义。 | [historical18.json](source_failures/historical18.json) |
| mmlb-0121 | ['Americans and Germans Differ in Their Views of Each Other and the World', 'Sharp divides in German and American views of security issues, from use of force to defense budgeting', (valid_final_standing_incorrect) | “chapter”与包含NATO内容的overview标题边界不同；B多列overview有来源，不能称确定幻觉。 | [historical18.json](source_failures/historical18.json) |
| mmlb-0147 | 7 (valid_final_standing_incorrect) | 同一计数源页上的少数完整枚举被共识压制；B盲裁决选7并把第8项称可能幻觉。 | [historical18.json](source_failures/historical18.json) |
| mmlb-0197 | 4 (valid_final_standing_incorrect) | 裁决把有来源的第26物理页两枚QR排除在节外，混淆印刷页号与物理页号；已有完整B源审可直接引用。 | [historical18.json](source_failures/historical18.json) |
| mmlb-0208 |  (known_execution_failure) | list_prediction_rejected_by_scalar_parser；终答类型与冻结解析器不兼容：有效JSON的prediction为列表，解析器只接受非空标量；不是本次裁决截断或网络失败。 | [batch_a.json](source_failures/batch_a.json) |
| mmlb-0264 | 25 (valid_final_standing_incorrect) | 跨章节范围泄漏和未绑定计数项：裁决采信包含第38页的25项总数，未按源目录边界核查；最终差值的全部计数项尚未独立穷尽。 | [batch_a.json](source_failures/batch_a.json) |
| mmlb-0267 | 7 (valid_final_standing_incorrect) | 枚举对象口径和计数推理不稳定，B裁决在没有源图时推演平台/公交/背景列车条件来凑7；仅有观察兼容性，非隔离因果。 | [historical18.json](source_failures/historical18.json) |
| mmlb-0270 | 2 (valid_final_standing_incorrect) | B在已选中的单页图上丢弃唯一4绿/3黄候选，盲裁决借常见城市图先验与多数一致性选6/4=2。 | [historical18.json](source_failures/historical18.json) |
| mmlb-0282 | 0 (valid_final_standing_incorrect) | 颜色核查及不存在对象的0/NA口径；不是已证漏检某个紫色数值。 | [batch_root.json](source_failures/batch_root.json) |
| mmlb-0297 | ["6", "5"] (valid_final_standing_incorrect) | 局部颜色/矩形计数及无源裁决误叙述；有原参考匹配候选被舍弃的轨迹证据。 | [batch_root.json](source_failures/batch_root.json) |
| mmlb-0304 | 4 (valid_final_standing_incorrect) | 附录边界/章节范围被裁决错误缩小；不是从候选记录看不到后六个图。 | [batch_root.json](source_failures/batch_root.json) |
| mmlb-0332 |  (known_execution_failure) | adjudicator_length_malformed_json；裁决重复退化直至16384 token上限，JSON未闭合导致malformed_structured_response；候选分歧的视觉计数真值仍未本轮独立标注。 | [batch_a.json](source_failures/batch_a.json) |
| mmlb-0335 | MA (Humanities Education), MSc (Exercise & Sport Studies), MSc (Life Sciences), MSc (Mathematics for Educators) (valid_final_standing_incorrect) | 源表与旧standing标签存在名称/语义一致性疑点，不能作为已证DocLens能力失败；裁决的4项类别交集有直接来源支持。；另有第三方修订线索：wrong_answer | [batch_a.json](source_failures/batch_a.json) |
| mmlb-0380 | 82632.89 (valid_final_standing_incorrect) | 表格层级绑定错误导致subtotal重复相加，同时缺单位换算；裁决将有依据的小计读法反向说成误读。；另有第三方修订线索：wrong_answer | [batch_a.json](source_failures/batch_a.json) |
| mmlb-0381 | 7 (valid_final_standing_incorrect) | B给7与既有原图第7次测验一致；这是旧参考冲突例，不应当作B错误机制。；另有第三方修订线索：wrong_answer | [historical18.json](source_failures/historical18.json) |
| mmlb-0426 | The types of animals that appear in the PPT are cats and dogs. (valid_final_standing_incorrect) | 存在性证据被无来源的多数否定压制：少数候选指出熊，盲裁决将其当幻觉；关键熊图确实进入实际采样wire。 | [batch_a.json](source_failures/batch_a.json) |
| mmlb-0495 | 5 (valid_final_standing_incorrect) | Original source p16 has2 phones; p18 has4 including two overlapping on right. Historical candidates5 and7 explicitly enumerate2+4=6. | [historical_repeat_checks.json](source_failures/historical_repeat_checks.json) |
| mmlb-0548 | 57.3 (valid_final_standing_incorrect) | 所有B候选都试图给不存在配置的数值；裁决用“更严重消融应下降更多”的先验替代勾选行条件。 | [historical18.json](source_failures/historical18.json) |
| mmlb-0550 | 12 (valid_final_standing_incorrect) | 层级/可选结构解释和参考存在张力，裁决也忽略源文例外；不能把它当清晰检索漏页或已证答案融合可修复例。；另有第三方修订线索：wrong_answer | [batch_a.json](source_failures/batch_a.json) |
| mmlb-0561 |  (known_execution_failure) | HTTP400_image_count_limit；AnswerSampler请求560图超256图上限而HTTP400；没有返回8个答案候选，也没有进行裁决。 | [historical18.json](source_failures/historical18.json) |
| mmlb-0568 |  (known_execution_failure) | adjudicator_length_malformed_json；裁决在15百分点评算与调查年份严格性之间反复推敲，最终length截断成malformed JSON；有效候选已有，缺失在裁决终结。 | [historical18.json](source_failures/historical18.json) |
| mmlb-0623 | Not answerable (valid_final_standing_incorrect) | B多数候选给+10，裁决因未经来源核验的boy/girl前提推断选择拒答；不能从A/C2数字差异解释该B决定。 | [historical18.json](source_failures/historical18.json) |
| mmlb-0665 | No (valid_final_standing_incorrect) | 不支持的指称/前提被转换成确定否定：No与Not answerable的答案语义政策分歧，非已证橙色物体感知失败。；另有第三方修订线索：should_be_answerable | [batch_a.json](source_failures/batch_a.json) |
| mmlb-0723 | None of the stages require a cooler. (valid_final_standing_incorrect) | 把文档不支持cooler改写成确定没有cooler；存在错误前提时的拒答/否定区分。；另有第三方修订线索：incomplete_answer | [batch_a.json](source_failures/batch_a.json) |
| mmlb-0726 | Vertical steel two piece form column and Vertical Timber sheathing column (valid_final_standing_incorrect) | answer_granularity_and_scope | [batch_b.json](source_failures/batch_b.json) |
| mmlb-0752 | 7 (valid_final_standing_incorrect) | target_term_and_system_boundary | [batch_b.json](source_failures/batch_b.json) |
| mmlb-0763 | 6 (valid_final_standing_incorrect) | B把题目改成“任意预算至少一次超过随机”的策略并集，终答6；旧源审讨论的是各预算图/表的4项比较，属于比较口径切换。 | [historical18.json](source_failures/historical18.json) |
| mmlb-0780 | January (valid_final_standing_incorrect) | 8个B候选均答January，裁决明确用Chengdu图代理整个Sichuan；没有可供简单投票选择的拒答候选。 | [historical18.json](source_failures/historical18.json) |
| mmlb-0791 | Not answerable (valid_final_standing_incorrect) | map_location_legend_binding | [batch_b.json](source_failures/batch_b.json) |
| mmlb-0812 |  (known_execution_failure) | adjudicator_length_malformed_json；裁决在图表类型/计数算式上循环至length截断，malformed JSON；另有印刷/物理前10页定义歧义。 | [historical18.json](source_failures/historical18.json) |
| mmlb-0840 | Physical Albums and Digital Albums (valid_final_standing_incorrect) | question_reference_output_scope | [batch_b.json](source_failures/batch_b.json) |
| mmlb-0852 |  (known_execution_failure) | HTTP400_image_count_limit；已知图像上限工程失败，叠加文件身份异常；没有可供评估阅读能力的成功AnswerSampler输出。；另有第三方修订线索：corpus_defect | [batch_root.json](source_failures/batch_root.json) |
| mmlb-0854 | Not answerable (valid_final_standing_incorrect) | known_wrong_document_identity；另有第三方修订线索：corpus_defect | [batch_b.json](source_failures/batch_b.json) |
| mmlb-0875 |  (known_execution_failure) | HTTP400_input_context_limit；AnswerSampler输入160871 token超131072而HTTP400；没有返回采样/裁决。问题目标100–110页另被既有PDF页数77否定。 | [historical18.json](source_failures/historical18.json) |
| mmlb-0879 |  (known_execution_failure) | HTTP400_input_context_limit；AnswerSampler输入160866 token超131072而HTTP400；B未形成候选，不能归为少数8被裁决压制。 | [historical18.json](source_failures/historical18.json) |
| mmlb-0880 | 24 (valid_final_standing_incorrect) | dataset_count_unit_and_range_unresolved | [batch_b.json](source_failures/batch_b.json) |
| mmlb-0892 | Not answerable (valid_final_standing_incorrect) | 源文件身份异常；不能把没有Mi手机内容的输入归为算法未找出按钮。 | [batch_root.json](source_failures/batch_root.json) |
| mmlb-0898 | Not answerable (valid_final_standing_incorrect) | Historical sampler receives25/29, all8 candidates describe NYU photos on29 and refuse; finalNA. | [historical_repeat_checks.json](source_failures/historical_repeat_checks.json) |
| mmlb-0923 | False (valid_final_standing_incorrect) | 反驳错误前提与基准NA之间的响应/标注语义边界；没有本例读数方向错误的来源证据。；另有第三方修订线索：should_be_answerable | [batch_root.json](source_failures/batch_root.json) |
| mmlb-0940 | 6,04,32,984.00 (valid_final_standing_incorrect) | 8个B候选都绑定到一个实际上缺失的hotel/year行，盲裁决把多数相同数字当该行确认；仅候选选择无法获得拒答。 | [historical18.json](source_failures/historical18.json) |
| mmlb-0953 | 9 (valid_final_standing_incorrect) | chart_threshold_and_boundary_count | [batch_b.json](source_failures/batch_b.json) |
| mmlb-0966 | 3 (valid_final_standing_incorrect) | source_reference_language_scope_unresolved | [batch_b.json](source_failures/batch_b.json) |
| mmlb-0978 | False (valid_final_standing_incorrect) | 错误前提应反驳还是拒答的任务约定；不能称模型没有读懂three。 | [batch_root.json](source_failures/batch_root.json) |
| mmlb-1023 | 0.13 (valid_final_standing_incorrect) | unstated_financial_metric_definition_and_missing_note；另有第三方修订线索：ambiguous_question | [batch_b.json](source_failures/batch_b.json) |
| mmlb-1086 | 3971 (valid_final_standing_incorrect) | unstated_financial_metric_definition；另有第三方修订线索：ambiguous_question | [batch_b.json](source_failures/batch_b.json) |
