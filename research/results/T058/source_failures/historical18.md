# T058：既有源审18例的DocLens原run轨迹补齐

全部18例重新读B原trace；7例已有T049对B实际输入源审，其余只继承A/C2/E/F源事实，明确不冒称B图片已本轮重审。没有新图、PDF、模型调用或评分；仅3个HTTP400错误体定点读取并核SHA。

阶段账本显示：15例到达Adjudicator，其15次请求image_count均为0；其中2例length截断。另3例在AnswerSampler返回候选前HTTP400；余13例有正常终答但standing为0。上述是执行轨迹清点，不是新增判分或因果归因。

## mmlb-0032

How many distinct Netherlands location images does this slide use as examples?

**最窄观察：** B把“this slide/Netherlands location images”绑定成标题页地图计数；与旧源审核查的建筑照片示例不是同一个对象集合，暂不能把分歧称缺检索页。

源事实可信范围：Other-arm source facts previously audited; B trace freshly joined, not independently reverified input pixels。

B QA记录页：[1, 11, 16, 18, 22, 34, 39, 44, 45, 46, 47, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 63, 64, 65, 66, 67, 68, 69, 70, 71, 72, 73, 74, 75, 76, 77, 78, 79, 80, 81, 82, 83, 84, 85, 86, 87, 88, 89, 90, 91, 92, 93, 94, 95, 96, 97, 98, 99, 100, 107, 111, 112]；状态：success；终答：2。

8候选：1: 2 | 2: {   "analysis": "To answer this question, I need to examine the provided images and count the number of distinct maps or visual representations of the Netherlands that are used as  | 3: 2 | 4: 2 | 5: 5 | 6: 3 | 7: 2 | 8: 2

- B最终2；多数候选围绕标题页的两张荷兰地图，候选6的3却是Module3地图拼图，未建立与旧审三张建筑照片对应。
- B记录QA有64页，含旧审示例p53/56而不含p24；不能直接继承E/F缺53/56的覆盖诊断。
- 裁决仅凭“第一输入图所以this slide应指标题”作指称决策，旧审并未验证这个前提。

未知/限制：
- 原问题指照片、地图还是特定未指明slide存在范围不清；旧审也未穷尽112页去重。
- B中数字3的候选不可仅凭数值与standing参考相同当作来源正确。

继承源审：`research/results/T045/source_review_1.json`。
B原轨迹：`/home/yzx/doct/artifacts/T048/traces/B_doclens/mmlb-0032.json`。

## mmlb-0091

Under the pro mode to shoot, what is the function of the icon on right hand side of the icon that set white balance?

**最窄观察：** B对左右空间关系的描述与既有B原图源审冲突；具体图标指代及文档全局拒答仍有歧义。

源事实可信范围：B-source-input already audited previously; B trace freshly read。

B QA记录页：[27, 28, 29, 30]；状态：success；终答：Select a focus mode。

8候选：1: It is the settings icon, used to access the camera settings menu. | 2: Select a focus mode | 3: Set white balance | 4: Change photo format and quality | 5: Set white balance | 6: Set exposure compensation | 7: {   "analysis": "The user is asking about the function of the icon located to the right of the white balance setting icon in the Pro Mode camera interface. I located the relevant i | 8: The function of the icon on the right-hand side of the icon that sets white balance is to Select a focus mode.

- 8候选覆盖settings/focus/WB/photo format/exposure多种解释；裁决选focus，并声称AF在WB右边。
- 既有T049已检查B实际p29图：focus在WB左边；本轮只把这条已审事实接到B裁决的明确断言。

未知/限制：
- 未重看图片；继承T049对于图标分行/gear位置歧义和无全局缺失证明的限制。

继承源审：`research/results/T049/b_vs_a_source_losses.json`, `research/results/T046/a_c2_discordance_awins.json`, `research/results/T046/a_c2_na_source_review.json`。
B原轨迹：`/home/yzx/doct/artifacts/T045/traces/B_doclens/mmlb-0091.json`。

## mmlb-0121

Enumerate all chapter names (for example, Sharp divides in German and American views of security issues, from use of force to defense budgeting) that discussed the relationship between Germany or the U.S. with NATO. Your answer should be a list.

**最窄观察：** “chapter”与包含NATO内容的overview标题边界不同；B多列overview有来源，不能称确定幻觉。

源事实可信范围：B-source-input already audited previously; B trace freshly read。

B QA记录页：[4, 6, 7, 8, 9, 10, 17, 18]；状态：success；终答：['Americans and Germans Differ in Their Views of Each Other and the World', 'Sharp divides in German and American views of security issues, from use of force to defense budgeting', 'Americans and Germans differ in their views of international organizations and leaders']。

8候选：1: ['Sharp divides in German and American views of security issues, from use of force to defense budgeting', 'Americans and Germans differ in their views of international organization | 2: ['Americans and Germans Differ in Their Views of Each Other and the World', 'Sharp divides in German and American views of security issues, from use of force to defense budgeting'] | 3: ['Americans and Germans Differ in Their Views of Each Other and the World', 'Sharp divides in German and American views of security issues, from use of force to defense budgeting'] | 4: ["Sharp divides in German and American views of security issues, from use of force to defense budgeting", "Americans and Germans differ in their views of international organization | 5: ['Americans and Germans Differ in Their Views of Each Other and the World', 'Sharp divides in German and American views of security issues, from use of force to defense budgeting', | 6: ['Sharp divides in German and American views of security issues, from use of force to defense budgeting', 'Americans and Germans differ in their views of international organization | 7: ['Sharp divides in German and American views of security issues, from use of force to defense budgeting'] | 8: ['Americans and Germans Differ in Their Views of Each Other and the World', 'Sharp divides in German and American views of security issues, from use of force to defense budgeting',

- B最终包含overview标题与两个章节标题；候选5/8也三项，部分候选只有两项，一项候选7只列一个安全章节。
- 裁决明确把p4 overview、p6安全章节、p17国际组织章节都视作chapter；既有T049证实p4确实提到NATO。

未知/限制：
- 章节范围定义仍待明确，不用standing0反推overview无来源。

继承源审：`research/results/T049/b_vs_a_source_losses.json`。
B原轨迹：`/home/yzx/doct/artifacts/T045/traces/B_doclens/mmlb-0121.json`。

## mmlb-0147

How many "Redacted" signals in Page 0286 in all?

**最窄观察：** 同一计数源页上的少数完整枚举被共识压制；B盲裁决选7并把第8项称可能幻觉。

源事实可信范围：Other-arm source facts previously audited; B trace freshly joined, not independently reverified input pixels。

B QA记录页：[16]；状态：success；终答：7。

8候选：1: 3 | 2: 7 | 3: 7 | 4: 3 | 5: 6 | 6: 7 | 7: 6 | 8: 8

- B仅QA物理p16（印刷0286）；候选为3/7/7/3/6/7/6/8，候选8给8。
- 裁决明确没有原页可看，依据三个7的一致分析拒绝候选8的额外SELF附近实例。
- 旧E/F源审在同一物理p16核实3处大字+5处小字共8处；这给“少数8存在来源支持”提供继承证据，不是本轮重新评分。

未知/限制：
- 本轮未独立重看或逐框定位第8处；采用已有源审的8处事实，保留其印刷页/物理页限制。

继承源审：`research/results/T045/source_review_1.json`。
B原轨迹：`/home/yzx/doct/artifacts/T048/traces/B_doclens/mmlb-0147.json`。

## mmlb-0197

How many QR codes are shown in the "Academics and Related Resources" part of this guidebook?

**最窄观察：** 裁决把有来源的第26物理页两枚QR排除在节外，混淆印刷页号与物理页号；已有完整B源审可直接引用。

源事实可信范围：B-source-input already audited previously; B trace freshly read。

B QA记录页：[1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40]；状态：success；终答：4。

8候选：1: To determine the number of QR codes in the "Academics and Related Resources" section, I will examine the pages that make up this section. According to the Table of Contents (Page 1 | 2: 4 | 3: 4 | 4: 4 | 5: 4 | 6: 2 | 7: To answer your question, I need to examine the pages related to "Academics and Related Resources". According to the Table of Contents on page 1, this section starts on page 21.  -  | 8: 4

- B记录QA为全部40物理页；候选7原始预测尾部明确给6，多个候选给4，候选6给2。
- 裁决称延伸到物理p26是“错误范围”，选择4；既有T049核实p26即印刷24，目录把两个中心均放在印刷24，并有两枚QR。
- 因此不能解释成B没有拿到p26；观察到的是章节边界和页码映射在裁决中被处理错误。

未知/限制：
- 沿用T049源审，不声称新的候选验证模块已实际修复。

继承源审：`research/results/T049/b_vs_a_source_losses.json`。
B原轨迹：`/home/yzx/doct/artifacts/T048/traces/B_doclens/mmlb-0197.json`。

## mmlb-0267

How many figures of trains are appeared in the documents?

**最窄观察：** 枚举对象口径和计数推理不稳定，B裁决在没有源图时推演平台/公交/背景列车条件来凑7；仅有观察兼容性，非隔离因果。

源事实可信范围：Other-arm source facts previously audited; B trace freshly joined, not independently reverified input pixels。

B QA记录页：[7, 19, 20, 21, 22, 23, 24, 26, 27, 29]；状态：success；终答：7。

8候选：1: 8 | 2: 8 | 3: 10 | 4: 7 | 5: 10 | 6: 9 | 7: 9 | 8: 7

- B QA包含7、19–23、26等旧审关键图，不能把A/C2胜负里的缺页解释直接移植给B。
- 8个采样为8/8/10/7/10/9/9/7；裁决讨论站台、公交、背景列车是否应计，最后选7。
- 候选4列出的1+1+1+3+1+1实际上为8却写7，裁决也记录过算式摇摆；这是可观察的清单/汇总不一致。
- 旧源审确认p22含2张列车+1张公交，p7内部/站台口径有歧义；B选择的type规则没有另经源图验证。

未知/限制：
- 背景或车厢内部是否算train figure未有唯一操作定义；不把原standing8当作独立完整计数证明。

继承源审：`research/results/T046/a_c2_discordance_c2wins.json`, `research/results/T046/source_discordance_review.json`。
B原轨迹：`/home/yzx/doct/artifacts/T045/traces/B_doclens/mmlb-0267.json`。

## mmlb-0270

In the figure on slide 11, how many more locations are there for Established compared to Developing?

**最窄观察：** B在已选中的单页图上丢弃唯一4绿/3黄候选，盲裁决借常见城市图先验与多数一致性选6/4=2。

源事实可信范围：Other-arm source facts previously audited; B trace freshly joined, not independently reverified input pixels。

B QA记录页：[11]；状态：success；终答：2。

8候选：1: 2 | 2: 3 | 3: 2 | 4: 1 | 5: 2 | 6: 2 | 7: 3 | 8: -1

- B QA只有p11，候选4给4绿3黄差1；其余多为2或3。
- 裁决称候选4漏Sunnyvale/Santa Clara等，并以这些城市“通常包括在这种地图”支持6绿4黄。
- 旧A/C2原图审确认该图是4绿3黄；现仅将此源事实与B的候选4/裁决对照，未重看图或重评。

未知/限制：
- 未做候选4替换裁决的独立实验，不能报预计新增正确。

继承源审：`research/results/T046/a_c2_discordance_c2wins.json`。
B原轨迹：`/home/yzx/doct/artifacts/T045/traces/B_doclens/mmlb-0270.json`。

## mmlb-0381

How many quizzes are there in the entire course?

**最窄观察：** B给7与既有原图第7次测验一致；这是旧参考冲突例，不应当作B错误机制。

源事实可信范围：B-source-input already audited previously; B trace freshly read。

B QA记录页：[3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17]；状态：success；终答：7。

8候选：1: 7 | 2: 7 | 3: 7 | 4: 6 | 5: 7 | 6: 7 | 7: 7 | 8: 6

- B 6个候选给7、2个给6，裁决7并逐项说明Quiz1–7。
- B QA含p10；T049对B实际图已确认Quiz7，且T057后续公开来源检查和V2修订支持同一冲突。

未知/限制：
- 保留旧standing0，不进行本轮重判或把修订后的正确率拼入旧表。

继承源审：`research/results/T049/b_vs_a_source_losses.json`, `research/results/T046/a_c2_discordance_awins.json`。
B原轨迹：`/home/yzx/doct/artifacts/T048/traces/B_doclens/mmlb-0381.json`。

## mmlb-0548

What's the AP50 value of DETR without L1 loss and without GIoU loss on the COCO validation set?

**最窄观察：** 所有B候选都试图给不存在配置的数值；裁决用“更严重消融应下降更多”的先验替代勾选行条件。

源事实可信范围：B-source-input already audited previously; B trace freshly read。

B QA记录页：[12, 13]；状态：success；终答：57.3。

8候选：1: 61.6 | 2: 57.3 | 3: 57.3 | 4: 57.3 | 5: 57.3 | 6: 57.3. \n\nI will output this. \n\nWait, I will check the Markdown again. The first row AP50 is 57.3. The $\\Delta$ is -6.5. The baseline AP50 is 61.6. 61.6 - 6.5 = 55.1. But the AP | 7: 61.6 | 8: 57.3

- B QA包含Table4物理p13；采样给61.6或57.3，没有明确Not answerable候选。
- 裁决把首行当两定位loss全关，甚至说checkmarks可能误导，再用下降幅度推断57.3。
- 旧B及A/C2/E/F源审一致：首行是class+L1、无GIoU；另两行是class+GIoU、三项全有，没有两loss都关配置。
- 因此若仅选择B现有8个数值候选，不会自动得到拒答；需要重新核查支持配置。

未知/限制：
- 源审仅核对该表和相邻正文，不是对全论文/外部实验穷尽不存在证明。

继承源审：`research/results/T049/b_vs_a_source_losses.json`, `research/results/T046/a_c2_discordance_awins.json`, `research/results/T046/a_c2_na_source_review.json`, `research/results/T045/source_review_2.json`。
B原轨迹：`/home/yzx/doct/artifacts/T048/traces/B_doclens/mmlb-0548.json`。

## mmlb-0561

Which paper uses the Fast NMS processing?

**最窄观察：** AnswerSampler请求560图超256图上限而HTTP400；没有返回8个答案候选，也没有进行裁决。

源事实可信范围：Other-arm source facts previously audited; B trace freshly joined, not independently reverified input pixels。

B QA记录页：[]；状态：failed；终答：[空]。

AnswerSampler未返回8个候选，无裁决。异常短trace的空页列表不等于没选页。

- 10次PageNavigator之后，实际journal的AnswerSampler image_count=560；错误trace明确At most256 images。
- B pages_for_qa保存为空是异常短trace的结果，不能读成导航本来没选页。
- 旧A/C2源审在p229找到Fast NMS与YOLACT关联，但这是源事实，不能据此说B读过并误解该页。

未知/限制：
- 短异常trace没有保留完整导航union；本轮不解压重建巨型请求或逐图证明选中范围。

继承源审：`research/results/T046/a_c2_discordance_c2wins.json`。
B原轨迹：`/home/yzx/doct/artifacts/T045/traces/B_doclens/mmlb-0561.json`。

## mmlb-0568

What is the percentage difference between the sum of women who have received a STEM degree and are employed in their field, and the sum of men with the same status in the survey of Pew Research Center, January 2018?

**最窄观察：** 裁决在15百分点评算与调查年份严格性之间反复推敲，最终length截断成malformed JSON；有效候选已有，缺失在裁决终结。

源事实可信范围：B-source-input already audited previously; B trace freshly read。

B QA记录页：[5, 18, 44, 45, 54, 55, 66, 69, 87, 91, 92, 93, 94, 95, 96, 97, 98, 99, 100, 102, 103, 104]；状态：failed；终答：[空]。

8候选：1: 15% | 2: -15% | 3: The percentage difference is 14 percentage points. Based on the chart on page 44, the sum of men who majored in a STEM field and work in that field is 148% (61+53+30+5+5+10), and t | 4: 15 | 5: 15 | 6: 15 | 7: 12 | 8: 10

- B QA含p44源图，多个采样给15或15%；裁决能列164与149，但随后纠结2018题干与2017调查时间。
- 实际journal裁决HTTP200/length，trace final_truncated=true、malformed_structured_response。
- 旧T049对该B输入与截断已有源审；不能说B采样完全不会算。

未知/限制：
- 日期措辞和百分点/相对百分比含歧义；修复停止不保证最终语义按standing被接受。

继承源审：`research/results/T049/b_vs_a_source_losses.json`, `research/results/T046/a_c2_discordance_awins.json`。
B原轨迹：`/home/yzx/doct/artifacts/T048/traces/B_doclens/mmlb-0568.json`。

## mmlb-0623

What is the utility derived from each hot dog that the boy is eating in the picture in slide 4?

**最窄观察：** B多数候选给+10，裁决因未经来源核验的boy/girl前提推断选择拒答；不能从A/C2数字差异解释该B决定。

源事实可信范围：Other-arm source facts previously audited; B trace freshly joined, not independently reverified input pixels。

B QA记录页：[4, 5]；状态：success；终答：Not answerable。

8候选：1: ** +10 | 2: Not answerable | 3: +10 | 4: +10 | 5: 0 | 6: +10 | 7: 10 | 8: +10

- B QA为p4/5；候选1/3/4/6/7/8含+10，2拒答，5为0。
- 裁决明确把人物称girl作为首要拒答理由，而不是说效用表不存在。
- 继承源审只核实p4六项效用+10,+4,0,-1,-4,-10及题干each/参考单值的范围张力，没有核实人物性别这一B决定前提。

未知/限制：
- 本轮不从图像推断人物性别；B关于人物的断言正确与否保持未知。
- 不能据此把+10候选标成人工新增correct，原题each范围歧义仍在。

继承源审：`research/results/T046/a_c2_discordance_c2wins.json`。
B原轨迹：`/home/yzx/doct/artifacts/T045/traces/B_doclens/mmlb-0623.json`。

## mmlb-0763

How many strategies outperform the random selection baseline on CIFAR-10-LT?

**最窄观察：** B把题目改成“任意预算至少一次超过随机”的策略并集，终答6；旧源审讨论的是各预算图/表的4项比较，属于比较口径切换。

源事实可信范围：Other-arm source facts previously audited; B trace freshly joined, not independently reverified input pixels。

B QA记录页：[1, 2, 6, 7, 19]；状态：success；终答：6。

8候选：1: {   "analysis": "To answer this question, I examined Table 7 on page 19 (and its zoomed-in version) which details the AUC scores for CIFAR-10-LT. The 'Random' selection baseline is | 2: 1 | 3: 7 | 4: 5 | 5: 5 | 6: 6 | 7: 6 | 8: 6

- B QA含p6/7/19，已覆盖旧审关键图表，不能继承E缺图的假说。
- 候选2给1、3给7、4/5给5、6/7/8给6，候选1是超长含不同计数的混合串。
- 裁决明确计算10%与20%预算各4项超过，但两集合并为6，选择“至少一个budget”的定义。
- 原题未明确all/any预算，该定义被裁决自行加入；旧源审亦指出源图与另一表的策略集合不同。

未知/限制：
- 保留比较预算、是否Unif、图/表集合及any/all等定义差异，不宣称6完全无源。

继承源审：`research/results/T045/source_review_1.json`。
B原轨迹：`/home/yzx/doct/artifacts/T048/traces/B_doclens/mmlb-0763.json`。

## mmlb-0780

What is the coldest month in Sichuan?

**最窄观察：** 8个B候选均答January，裁决明确用Chengdu图代理整个Sichuan；没有可供简单投票选择的拒答候选。

源事实可信范围：B-source-input already audited previously; B trace freshly read。

B QA记录页：[15, 17]；状态：success；终答：January。

8候选：1: January | 2: January | 3: January | 4: January | 5: January | 6: January | 7: January | 8: January

- B QA为15/17，旧T049已确认收到Chengdu温度图。
- 裁决知道省/市范围不同却认为proxy reasonable，再用Celsius常识评比较而维持January。
- 源图月度读数支持Chengdu，不直接认证全四川；不能把此例叫图中月份看错。

未知/限制：
- 未全文穷尽更广区域证据，不改基准NA约定或旧0。

继承源审：`research/results/T049/b_vs_a_source_losses.json`, `research/results/T046/a_c2_discordance_awins.json`, `research/results/T046/a_c2_na_source_review.json`。
B原轨迹：`/home/yzx/doct/artifacts/T048/traces/B_doclens/mmlb-0780.json`。

## mmlb-0812

How many chart can be found in the first 10 pages of the report?


**最窄观察：** 裁决在图表类型/计数算式上循环至length截断，malformed JSON；另有印刷/物理前10页定义歧义。

源事实可信范围：Other-arm source facts previously audited; B trace freshly joined, not independently reverified input pixels。

B QA记录页：[1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 50, 51, 52, 53, 54, 55, 56, 57, 59, 60]；状态：failed；终答：[空]。

8候选：1: 10 | 2: 8 | 3: 7 | 4: 8 | 5: 7 | 6: 6 | 7: 7 | 8: 7

- B QA含物理1–10但未含11，另加50等后页；采样10/8/7/8/7/6/7/7。
- 裁决在p5是否图、p6是否两图和合计7/8之间反复，实际journalHTTP200/length，最终malformed JSON。
- 旧E/F源审显示物理1–10是8图、印刷1–10对应物理2–11为9图；这可解释题义歧义，但不是B截断原因的隔离实验。

未知/限制：
- 旧原图事实由E/F请求审继承，未本轮逐图重审B实际wire；失败已由B trace/journal独立确认。

继承源审：`research/results/T045/source_review_2.json`。
B原轨迹：`/home/yzx/doct/artifacts/T048/traces/B_doclens/mmlb-0812.json`。

## mmlb-0875

How many tables are included in Pages 100-110?

**最窄观察：** AnswerSampler输入160871 token超131072而HTTP400；没有返回采样/裁决。问题目标100–110页另被既有PDF页数77否定。

源事实可信范围：Other-arm source facts previously audited; B trace freshly joined, not independently reverified input pixels。

B QA记录页：[]；状态：failed；终答：[空]。

AnswerSampler未返回8个候选，无裁决。异常短trace的空页列表不等于没选页。

- B两次PageNavigator后尝试170图AnswerSampler；特定400响应正文给Input length160871 exceeds maximum131072。
- 源审既有原PDF77页、目录和末页已核对；100–110是不存在范围。
- 这种问题可在公开页面范围层预检，但本次B实际错误是模型调用边界失败，不是已观察的错误零表格终答。

未知/限制：
- 无答案候选可对比，不移植E/F零与拒答的终答差异给B。

继承源审：`research/results/T045/source_review_3.json`。
B原轨迹：`/home/yzx/doct/artifacts/T048/traces/B_doclens/mmlb-0875.json`。

## mmlb-0879

How many slots are missed in Table 21?

**最窄观察：** AnswerSampler输入160866 token超131072而HTTP400；B未形成候选，不能归为少数8被裁决压制。

源事实可信范围：Other-arm source facts previously audited; B trace freshly joined, not independently reverified input pixels。

B QA记录页：[]；状态：failed；终答：[空]。

AnswerSampler未返回8个候选，无裁决。异常短trace的空页列表不等于没选页。

- B两次PageNavigator后尝试170图AnswerSampler；特定400响应正文给Input length160866 exceeds maximum131072。
- 旧A/C2/E/F源审的物理p49 Table21有MPT/Falcon各两行各两空、共8横线；这只是继承源事实。
- B异常短trace没有保存QA页union，不声称B实际读到表再数错。

未知/限制：
- 本轮不解压重建170图请求，不把别的臂的成功证据归作B已读。

继承源审：`research/results/T046/a_c2_discordance_c2wins.json`, `research/results/T045/source_review_1.json`。
B原轨迹：`/home/yzx/doct/artifacts/T048/traces/B_doclens/mmlb-0879.json`。

## mmlb-0940

What is total dividend of Erstwhile ITC Hotels Limited (in Rupee) between 2002 to 2003 year?

**最窄观察：** 8个B候选都绑定到一个实际上缺失的hotel/year行，盲裁决把多数相同数字当该行确认；仅候选选择无法获得拒答。

源事实可信范围：Other-arm source facts previously audited; B trace freshly joined, not independently reverified input pixels。

B QA记录页：[13, 14]；状态：success；终答：6,04,32,984.00。

8候选：1: 6,04,32,984.00 | 2: 6,04,32,984.00 | 3: 3,71,26,78,290.00 | 4: 60432984 | 5: 60432984.00 | 6: 3,71,26,78,290.00 | 7: 6,04,32,984.00 | 8: 60432984.00

- B QA为p13/14，六个候选给60432984等价串、两个给另一大值，没有拒答。
- 裁决明确声称酒店表有2002–03对应行，按多数给60432984。
- 旧源审核实p13酒店表仅1999–00/2000–01/2003–04，无2002–03，且与parent-company表并列；这与B的“已定位行”断言冲突。

未知/限制：
- 仅认证所示hotel表缺行，不证明全PDF不可推算；不重判。

继承源审：`research/results/T046/a_c2_discordance_c2wins.json`, `research/results/T045/source_review_2.json`。
B原轨迹：`/home/yzx/doct/artifacts/T048/traces/B_doclens/mmlb-0940.json`。

## 对错误归因的限制

0561是图数边界，0875/0879是context长度边界，0568/0812是裁决终止失败；不把其他臂的可用证据误作这些B请求已完成阅读。0147/0270/0197可追踪到特定源支持候选被盲裁决舍弃；0548/0780/0940则没有直接拒答候选，问题已经在所有候选共同的范围/条件假设中。0381保持已知参考冲突；0032/0121/0267/0623/0763等还需保留对象/章节/计数/量词歧义，不能将standing0全部写成确定事实错误。
