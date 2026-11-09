# T058 source triage batch A

Nine previously unreviewed DocLens standing errors in formal160; single-reviewer source/trace triage, no new grading

全部沿用旧 standing 标签，不新增模型调用或评分。9例全部核对了导航/采样/裁决trace及实际HTTP响应SHA；关键0426还直接看了真实wire图。其他图片均明确记录为语料源图，未冒称完成全量输入图像复核。

## mmlb-0208

According to the survey on April 25 - May 1, 2018, what are the domains with the highest percentage that adults are very confident and not at all confident of Donald Trump's govenment? Please write the answer in the list format and with alphabetical order, e.g., ["A","B"]

**最窄诊断：** 终答类型与冻结解析器不兼容：有效JSON的prediction为列表，解析器只接受非空标量；不是本次裁决截断或网络失败。

QA页：[5, 6, 7, 8]；最终状态：failed；终答：[空]。

采样终答：1: ['Make good decisions about economic policy', 'Make wise decisions about immigration policy'] | 2: [] | 3: ['Make good decisions about economic policy', 'Use military force wisely'] | 4: ['Use military force wisely', 'Make good decisions about economic policy', 'Negotiate favorable trade agreements with other countries', 'Manage the executive branch effectively', ' | 5: ["Make good decisions about economic policy","Negotiate favorable trade agreements with other countries"] | 6: ["Negotiate favorable trade agreements with other countries", "Make good decisions about economic policy"] | 7: ["Make good decisions about economic policy","Make wise decisions about immigration policy"] | 8: ["Negotiate favorable trade agreements with other countries", "Make good decisions about economic policy"]

裁决差异：裁决选中了有来源对应的域组合；丢失发生在标量型终答解析，而非多数裁决舍弃该组合。

- 本轮直接检查物理p5源图和原PDF native text：最高Very柱为economic policy（31），最高Not at all柱为immigration（39）；55是Not too+Not at all合计，不是单独Not at all。
- 候选1和7给出economic/immigration这两个域，裁决也输出这个列表；裁决理由把immigration的55混同单柱，属于数值解释不精确，但域选择没有随之改变。
- 实际裁决HTTP200、finish_reason=stop、完整可json.loads；prediction实际类型list。
- trace最终extraction.reason=json_without_terminal_field，终答为空。读取src/t021_revision/response.py可定位标量类型门。

未证实/边界：
- 没有运行格式修复，没有重判列表答案；不能将潜在恢复直接计为新增正确。

Trace：`/home/yzx/doct/artifacts/T048/traces/B_doclens/mmlb-0208.json`；source PDF：`/home/yzx/doct/artifacts/datasets/MMLongBench-Doc/documents/05-03-18-political-release.pdf`。

查看图片页：[5]；原PDF native核对页：[5, 6]。完整路径、SHA、逐候选导航和HTTP终止细节见同目录batch_a.json。

## mmlb-0264

How many website URLs are included in the Section Internet Industry in the slides?

**最窄诊断：** 跨章节范围泄漏和未绑定计数项：裁决采信包含第38页的25项总数，未按源目录边界核查；最终差值的全部计数项尚未独立穷尽。

QA页：[9, 10, 11, 12, 14, 15, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 36, 38]；最终状态：success；终答：25。

采样终答：1: 11 | 2: 12 | 3: 25 | 4: 12 | 5: 8 | 6: 17 | 7: 13 | 8: 10

裁决差异：裁决选择候选3的跨页清单，而其他候选多只计p17；没有看到一个已独立源证且完整的最终计数候选被丢弃。

- 本轮直接看源图p16：Outline把Internet industry标为Mobile Internet ecosystem下当前子节；p30 Outline已经切到Mobile Internet business model，p38为Venture Capitals页。
- 第3候选逐页计数含p38的1个URL；裁决明确支持把17–38当作整个Internet Industry节。p38实际有1条来源URL，可在源图直接看到。
- 第3候选自己的列项相加25；去掉其p38贡献会变成24。此处只是对该候选清单的算术，不是完成了一次独立完整URL标注。
- 本轮读了全部38页既有MinerU markdown头部/URL匹配并看p16/17/30/38图；原PDF相关页native text为空，说明仅正则扫native会漏掉图中URL。
- p17实际含多个公司域名，但第3候选因只数Source区把该页记0；这也暴露“网址/公司名/来源链接”的操作定义未显式绑定。

未证实/边界：
- 没有逐个框标完17–29页所有域名和来源URL，不能把25到24的清单变化称已证充分因果修复。
- 来源网址、重复出现、公司域名应按什么口径计数仍须独立标注协议。

Trace：`/home/yzx/doct/artifacts/T045/traces/B_doclens/mmlb-0264.json`；source PDF：`/home/yzx/doct/artifacts/datasets/MMLongBench-Doc/documents/indonesiamobilemarketresearch-ag-150106055934-conversion-gate02_95.pdf`。

查看图片页：[16, 17, 30, 38]；原PDF native核对页：[8, 9, 16, 17, 18, 29, 30]。完整路径、SHA、逐候选导航和HTTP终止细节见同目录batch_a.json。

## mmlb-0332

In the Leadership program section, how many male are there with glasses? Please write the answer in floqt format.

**最窄诊断：** 裁决重复退化直至16384 token上限，JSON未闭合导致malformed_structured_response；候选分歧的视觉计数真值仍未本轮独立标注。

QA页：[11, 12, 13]；最终状态：failed；终答：[空]。

采样终答：1: 1 | 2: 2 | 3: 2 | 4: 6 | 5: 3 | 6: 1 | 7: 2 | 8: 2

裁决差异：没有形成可解析裁决，不能声称一个完整正确候选被有效裁决规则舍弃。

- 本轮直接看源图p11/12/13：Leadership Programmes在p11/12，包含多张人物照片；p13已换到Professional Development，均在记录QA池中。
- 8个候选为1、2、2、6、3、1、2、2。裁决开始倾向2，之后反复输出同一段“make sure ... no markdown / Agent3 ... 2 / output JSON”。
- 实际裁决HTTP200，finish_reason=length，message.content长度50329；trace final_truncated=true，malformed_json/missing_terminal。
- 各导航和8个AnswerSampler候选均stop；可以排除“所有采样从未完成”这个笼统解释。

未证实/边界：
- 本轮只确认照片/边界和退化输出，没有为各照片人物身份、重复出现、眼镜可见性建立逐框去重标注，因此不报新计数。
- 修复生成终止并不保证视觉计数正确。

Trace：`/home/yzx/doct/artifacts/T048/traces/B_doclens/mmlb-0332.json`；source PDF：`/home/yzx/doct/artifacts/datasets/MMLongBench-Doc/documents/GPL-Graduate-Studies-Professional-Learning-Brochure-Jul-2021.pdf`。

查看图片页：[11, 12, 13]；原PDF native核对页：[]。完整路径、SHA、逐候选导航和HTTP终止细节见同目录batch_a.json。

## mmlb-0335

Which programme by coursework with disciplinary content allows to have the maximum of 3 years full-time duration? Write down the answer with alphabetical order.

**最窄诊断：** 源表与旧standing标签存在名称/语义一致性疑点，不能作为已证DocLens能力失败；裁决的4项类别交集有直接来源支持。

QA页：[1, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17]；最终状态：success；终答：MA (Humanities Education), MSc (Exercise & Sport Studies), MSc (Life Sciences), MSc (Mathematics for Educators)。

采样终答：1: MA (Humanities Education), MSc (Exercise & Sport Studies), MSc (Life Sciences), MSc (Mathematics for Educators) | 2: MA (Humanities Education), MSc (Exercise & Sport Studies), MSc (Life Sciences), MSc (Mathematics for Educators) | 3: MA (Applied Psychology), MA (Humanities Education), MSc (Exercise & Sport Studies), MSc (Life Sciences), MSc (Mathematics for Educators) | 4: MA (Humanities Education), MSc (Exercise & Sport Studies), MSc (Life Sciences), MSc (Mathematics for Educators) | 5: MSc (Exercise & Sport Studies), MSc (Life Sciences), MSc (Mathematics for Educators) | 6: MA (Humanities Education), MSc (Exercise & Sport Studies), MSc (Life Sciences), MSc (Mathematics for Educators) | 7: MA (Applied Psychology), MA (Humanities Education), MSc (Exercise & Sport Studies), MSc (Life Sciences), MSc (Mathematics for Educators) | 8: MSc (Exercise & Sport Studies), MSc (Life Sciences), MSc (Mathematics for Educators)

裁决差异：裁决排除Applied Psychology有源类别表依据；当前不能把这个排除称错误多数压制。

- 本轮直接看p5源图并读取原PDF native text。左侧Disciplinary Content列6项，Applied Psychology在Professional Practice列。
- 右侧Full-Time表中Humanities Education、Exercise & Sport Studies、Life Sciences、Mathematics for Educators为1–3年；Applied Linguistics和Science of Learning为1–2年。
- DocLens终答正是前述4项并按名称排序；候选3/7额外含Applied Psychology，候选5/8缺Humanities Education。
- 在先核对源表后查看旧standing背景：参考把Life Sciences写为Life Science、Mathematics for Educators写为Mathematics for Education；旧score为0且裁判无详细理由。原标签保留。

未证实/边界：
- 无法判断旧standing0由名称拼写、列表格式还是语义匹配失败触发；没有重判。
- 不以本轮源审自行增加任何正确率。

Trace：`/home/yzx/doct/artifacts/T045/traces/B_doclens/mmlb-0335.json`；source PDF：`/home/yzx/doct/artifacts/datasets/MMLongBench-Doc/documents/GPL-Graduate-Studies-Professional-Learning-Brochure-Jul-2021.pdf`。

查看图片页：[5]；原PDF native核对页：[5]。完整路径、SHA、逐候选导航和HTTP终止细节见同目录batch_a.json。

## mmlb-0380

For the year ended March 31,2003, how much less were the shareholders' funds compared to the income in rupees?

**最窄诊断：** 表格层级绑定错误导致subtotal重复相加，同时缺单位换算；裁决将有依据的小计读法反向说成误读。

QA页：[18, 19]；最终状态：success；终答：82632.89。

采样终答：1: 83672.77 | 2: 82632.89 | 3: 80728.14 | 4: 83672.77 | 5: 82632.89 | 6: 82632.89 | 7: 82632.89 | 8: 80364.16

裁决差异：候选1/4的shareholders-funds小计读法被舍弃；这一组件有源支持，但其最终单位仍不满足题干要求，不能等同完整正确候选。

- 本轮看物理p18源图并读原PDFp18/19 native。2003 Share capital=1039.88，Reserves and surplus=24926.26，其二者小计为25966.14；P&L Income=109638.91。表头明确Rupees in lacs。
- 候选1/4使用25966.14作为shareholders funds，给出109638.91−25966.14=83672.77（仍是表格单位）。
- 裁决把25966.14当作Reserves and surplus，再加1039.88为27006.02，因此终答82632.89；这一运算重复计入share capital。
- 裁决称候选1/4未加share capital是错误，但源图横线/缩进和native内容支持25966.14就是两项小计。
- 问题要求rupees而采样/裁决未把lacs显式转换；旧参考数字也与通常lacs换算缺乏直接对应，故不把候选1/4的未换算终答直接称standing正确。

未证实/边界：
- 尚未定位旧参考数额的单位来源或版本原因；保留原0。
- 未独立验证所有裁剪图对表格层级的视觉影响，不能排除缩放/局部OCR混淆同时存在。

Trace：`/home/yzx/doct/artifacts/T045/traces/B_doclens/mmlb-0380.json`；source PDF：`/home/yzx/doct/artifacts/datasets/MMLongBench-Doc/documents/afe620b9beac86c1027b96d31d396407.pdf`。

查看图片页：[18]；原PDF native核对页：[18, 19]。完整路径、SHA、逐候选导航和HTTP终止细节见同目录batch_a.json。

## mmlb-0426

What types of animals appear in the PPT?

**最窄诊断：** 存在性证据被无来源的多数否定压制：少数候选指出熊，盲裁决将其当幻觉；关键熊图确实进入实际采样wire。

QA页：[1, 2, 3, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 23, 28, 33, 34, 35, 36, 37, 38, 43, 44, 48, 56, 57, 58, 59, 60, 61, 62, 63, 64]；最终状态：success；终答：The types of animals that appear in the PPT are cats and dogs.。

采样终答：1: The types of animals that appear in the PPT are cats and dogs. | 2: The presentation slides feature images of cats and dogs. | 3: The types of animals that appear in the PPT are cats and dogs. They are featured throughout the presentation in the form of real photographs (e.g., on pages 1, 2, 3, 17, 57, 62), c | 4: The animals that appear in the presentation are cats, dogs, and a bear. | 5: The types of animals that appear in the presentation are cats and dogs. | 6: Cats and dogs | 7: The only types of animals that appear in the PPT are cats and dogs. | 8: cats, dogs, and a bear

裁决差异：有实际源图支持的熊存在主张来自少数候选4/8，却被多数未报告该对象的间接理由否定。

- 本轮直接看p28源图：右侧是清晰的棕色卡通熊；p58是自拍网页截图，并无该熊。
- 候选4/8给出cats,dogs,bear，候选8同时引用p28/58；其p58引用不准不抹掉p28的实际正证据。其余6候选只给cats,dogs。
- 实际AnswerSampler request已校验压缩SHA，user content[89]为Screenshot of page28标记，[90]为base64图；直接显示该实际wire图同样清晰包含熊，decoded image SHA已记录。
- 裁决明确因为其余多数长分析没有提熊，就把候选4/8认作幻觉并输出cats,dogs。
- 实际Adjudicator request经解压检查只有问题+8份analysis/answer，image_count=0。system明确文档不给裁决者，同时已写Avoid Frequency Bias和not on consensus；因此仅加避免多数偏差的文字提示不是未经尝试的新机制。

未证实/边界：
- 没有对整份64页所有动物做新穷尽标注；只确认终答漏掉实际已进入输入的熊。
- 未运行源图回查验证模块，不能先计其预期修复收益。

Trace：`/home/yzx/doct/artifacts/T048/traces/B_doclens/mmlb-0426.json`；source PDF：`/home/yzx/doct/artifacts/datasets/MMLongBench-Doc/documents/catvsdogdlpycon15se-150512122612-lva1-app6891_95.pdf`。

查看图片页：[28, 58]；原PDF native核对页：[]。完整路径、SHA、逐候选导航和HTTP终止细节见同目录batch_a.json。

## mmlb-0550

How many multi-head self-attention layers does DETR's default structure have?

**最窄诊断：** 层级/可选结构解释和参考存在张力，裁决也忽略源文例外；不能把它当清晰检索漏页或已证答案融合可修复例。

QA页：[1, 2, 6, 7, 8, 9, 10, 11, 22, 23, 26]；最终状态：success；终答：12。

采样终答：1: 6 | 2: 12 | 3: 6 | 4: 12 | 5: 5 | 6: {   "analysis": "The user is asking for the number of multi-head self-attention layers in DETR's default structure. I reviewed the provided pages, specifically focusing on the 'Abl | 7: DETR's default structure has 6 encoder layers and 6 decoder layers, each containing a multi-head self-attention module. Therefore, there are 6 self-attention layers in the encoder  | 8: {   "analysis": "The question asks for the number of multi-head self-attention layers in DETR's default structure. The document provides details on the architecture and hyperparame

裁决差异：候选5指出的跳过例外有源支持但其总数5只覆盖某种decoder读法；不能称完整正确答案被舍弃。

- 本轮原PDFnative检查p8/10/23/26，并直接看p22图。p10明确6encoder、6decoder；p26代码显式num_encoder_layers=6、num_decoder_layers=6。
- p22 Detailed architecture明确第一decoder层的first self-attention can be skipped；该p22在QA池中。
- 候选1/3给6，2/4给12，5给5；6为长循环解释最终因length截断，7解释6+6，8含两段JSON式12解释。没有把这些未重新判分的候选标成新correct。
- 裁决给12，并声称候选5关于first decoder跳过self-attention与源架构矛盾；这条理由与p22明确文字冲突。
- 先核对上述源事实后看旧standing背景：参考为36；本轮检查到的这些架构/代码内容没有提供36的直接来源。保留原0，提出独立标注复核。

未证实/边界：
- 不自行决定题目究竟意指encoder、decoder、全部模块还是某层展开计数；需要澄清标注口径。
- 仅看到36与局部已查来源不对应，未声称穷尽证明该参考一定错误。

Trace：`/home/yzx/doct/artifacts/T048/traces/B_doclens/mmlb-0550.json`；source PDF：`/home/yzx/doct/artifacts/datasets/MMLongBench-Doc/documents/2005.12872v3.pdf`。

查看图片页：[22]；原PDF native核对页：[8, 10, 22, 23, 26]。完整路径、SHA、逐候选导航和HTTP终止细节见同目录batch_a.json。

## mmlb-0665

In the two styles shown in the "Parts and Features" section, are both styles have the orange in the picture?

**最窄诊断：** 不支持的指称/前提被转换成确定否定：No与Not answerable的答案语义政策分歧，非已证橙色物体感知失败。

QA页：[4, 5, 6]；最终状态：success；终答：No。

采样终答：1: No | 2: Not answerable | 3: Not answerable | 4: No | 5: No | 6: Not answerable | 7: Not answerable | 8: Not answerable

裁决差异：裁决舍弃了5个拒答候选，理由是用黑白线图作确定不存在证明；这不是单纯服从多数。

- 本轮直接看p5/6源图：Parts and Features两种冰箱Style均为黑白技术线图，可见部件标签，没有明确orange水果/颜色标签。
- 候选1/4/5为No，2/3/6/7/8为Not answerable；部分候选声称看见橙色手柄/snack bin，但源图为黑白，不支持该颜色主张。
- 裁决讨论orange可能水果/颜色/部件名，仍以黑白图推导No，并拒绝5个Not answerable。
- 旧standing将该题视为Not answerable；本轮不把视觉中未见某物自动变成已证全局不存在，也不修改其0。

未证实/边界：
- orange指称本身未清楚，No与拒答的有效边界需要评测定义；不能靠源图直接判定该语义规范。
- 没有对整个manual所有图像作orange缺失穷尽认证。

Trace：`/home/yzx/doct/artifacts/T048/traces/B_doclens/mmlb-0665.json`；source PDF：`/home/yzx/doct/artifacts/datasets/MMLongBench-Doc/documents/owners-manual-2170416.pdf`。

查看图片页：[5, 6]；原PDF native核对页：[]。完整路径、SHA、逐候选导航和HTTP终止细节见同目录batch_a.json。

## mmlb-0723

Which stages of casting a tunnel framework require a cooler?

**最窄诊断：** 把文档不支持cooler改写成确定没有cooler；存在错误前提时的拒答/否定区分。

QA页：[34, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48, 49, 50]；最终状态：success；终答：None of the stages require a cooler.。

采样终答：1: None of the stages require a cooler. In fact, Stage 5 specifically requires the use of butane heaters to maintain a high temperature. | 2: Stage 5 | 3: Not answerable | 4: Not answerable | 5: None | 6: None of the stages require a cooler; Stage 5 actually requires butane heaters to maintain a high temperature. | 7: Stage 5 | 8: Not answerable

裁决差异：3个明确Not answerable候选在最后被合并成更强的None否定；Stage5候选则把cooler偷换成heater。

- 本轮读既有MinerU p34–50，直接看p43源图。Casting Process p41–44列Stage1–7；p43 Stage5明确butane heaters，图中红色设备也标Heater。
- 候选1/6为none并解释heaters；2/7答Stage5；3/4/8为Not answerable；5为None。
- 裁决正确识别Stage5说的是heaters而不是cooler，但最终选择None of the stages require a cooler，并把拒答/无此项混为同类支持。
- 旧standing视题为Not answerable；本轮保留原0。局部没有cooler文字不等于已经建立全局否定事实。

未证实/边界：
- 未全文逐图穷尽认证不存在cooler；此次核对的是7个stage的已列文字与关键图。
- 本轮不重判None语义是否应与Not answerable等价。

Trace：`/home/yzx/doct/artifacts/T048/traces/B_doclens/mmlb-0723.json`；source PDF：`/home/yzx/doct/artifacts/datasets/MMLongBench-Doc/documents/formwork-150318073913-conversion-gate01_95.pdf`。

查看图片页：[43]；原PDF native核对页：[41, 42, 43, 44]。完整路径、SHA、逐候选导航和HTTP终止细节见同目录batch_a.json。

## 可用研究线索

0426说明“少数候选提出带位置的存在证据”应先回查来源，而不能被多数未观察到抹去。原DocLens裁决已经有避免频率偏差提示，却没有原图；新机制若只是改一句prompt，不能解释为什么应奏效。0380表明核查应能区分财务表subtotal与组成行；0264表明需要对计数集合绑定章节边界；0665/0723则应区分不支持前提和可证否定。0335/0550需先解决标注口径张力，避免把数据问题训练成错误偏好。
