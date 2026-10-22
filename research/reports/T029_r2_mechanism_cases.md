# T029_r2：冻结首12例事实链回看

这12例同时保留了收益、损失、无终答和证据不足的路径。可直接核到原页证据变化的例子是1056的具体债务行、0832的正式Unit1标题页、1007的具体兼容页（0832正确标题在SD生成摘要中已出现，因此并非新事实首次以文字进入）；另外多例的目标事实早已进入，差异发生在对象绑定、条件解释、页序或终答完成性。0903有评分差异尚不能由事实解释，1007的兼容句不证明排他性，0881的SD得分1伴随组件计数错误相消。它们都保留原分，不补写成方法成功。

选例严格沿冻结plan顺序：可答题中，replica1的work `s1c1p0` 与SD `s0c0p0` 或 `docmemo_native` 至少一个原有0/1分歧，取首12。此前缺分不能跳过，未按收益大小、正负方向或新表现配平。该条件选择的12例不能估计1091题总体模块收益；总体效应由全量配对分析决定。

这里work是冻结主端点S1C1P0；历史式有帽端点另为S1C1P1，二者不混称。阅读所选PDF页图像、Q0 QA模板及控制器继承SD，并非SDP新增阅读方法。S是摘要资源整包，N是DocMemo导航上下文整包，不能从单个处理水平继续声称其内部某一项已独立归因。

表中分数顺序为work / SD / DocMemo。新gpt-6-luna判分、冻结T021同题同答案精确复用、执行失败记0分别留源。中断旧T029段及其928标签完全排除；没有新模型调用、人工改分或重评。

| 序 | case | work / SD / DM | 事实链类型 |
|---:|---|:---:|---|
| 1 | mmlb-1056 | 1 / 0 / 1 | 导航带入具体债务科目 |
| 2 | mmlb-0579 | 0 / 1 / 0 | 事实已有，末页身份与终结失败 |
| 3 | mmlb-0859 | 0 / 1 / 0 | 同图阈值对象被读错 |
| 4 | mmlb-0903 | 0 / 0 / 1 | 同页步骤重组；部分分差未解释 |
| 5 | mmlb-0120 | 0 / 1 / 0 | 同图国家/年龄/数字错绑定 |
| 6 | mmlb-0832 | 1 / 0 / 0 | 直接标题源与作业名冲突 |
| 7 | mmlb-0960 | 1 / 1 / 0 | 同因果链的问题指向改变 |
| 8 | mmlb-0704 | 0 / 0 / 1 | 同caption角色使用与上下文帽 |
| 9 | mmlb-1007 | 1 / 0 / 1 | 具体兼容事实进入；排他性不足 |
| 10 | mmlb-0270 | 1 / 1 / 0 | 同图相邻标记被合并 |
| 11 | mmlb-0066 | 0 / 1 / 1 | 事实已有，要求显式元比较而拒答 |
| 12 | mmlb-0881 | 0 / 1 / 0 | 导航错绑页码；正确页上的计数与终结仍失败 |

每例完整29臂的导航、QA原文、输入页、物理wire与原分来源见 `fact_reviews.jsonl`；下面只列关键分叉。页码一律为PDF物理页，印刷页另注明。图形关系来自原页图实际查看及区域记录，不以抽取到图标题或GT页号交集替代。

## 1. mmlb-1056（1 / 0 / 1）：导航带入具体债务科目

SD把总长期义务20301/45718当长期债务；work读40的7694/24743并结合利息848得0.052。 S在两C固定下0→1；C单独不变，P未触发；DM亦1。 S0本已有848，S1包改变选页及来源支持，不能归为短度或独创QA。

实际QA页：work `[38, 40, 56]`；SD `[18, 34, 37, 38, 58]`；DM `[29, 40, 56, 57, 68]`。

- PDF 40 / E2：`Long-term debt ⏎ 7,694 ⏎ 24,743`。来源 `/home/yzx/doct/artifacts/T029_r2/mechanism_packets/mmlb-1056/PDF_text/0040.txt`，SHA-256 `3f59902ad6f9dbcea78100b26b1c8f6bf3990ba5230a8b9e780a48f1ddf35d45`。
- s1c1p0 / E7：`On Page 40, the line item "Long-term debt" shows $7,694 million for 2016 and $24,743 million for 2017.`。来源 `/home/yzx/doct/artifacts/T029_r2/wire/t029p-9a19885890c6489bba4b528cdec1ee4a.response.json.gz`，SHA-256 `ea85cb7f4148cbd6e9f96cfcbf7db7bd61240eb36fb212380788035e1c7421df`。
- work终答 [终答节选]：`Amazon's FY2017 Interest Expense to Average Long-Term Debt Ratio is **0.052**. ⏎  ⏎ **Explanation:** ⏎ 1.  **Interest Expense (FY2017):** According to the Consolidated Statements of Operations on Page 38, the Interest Expense `；实际response SHA-256 `ea85cb7f4148cbd6e9f96cfcbf7db7bd61240eb36fb212380788035e1c7421df`，原分 `1`。
- SD终答 [终答节选]：`Amazon's FY2017 Interest Expense to Average Long-Term Debt Ratio is **0.026**. ⏎  ⏎ **Calculation Details:** ⏎ *   **Interest Expense (FY2017):** According to the Consolidated Statements of Operations on Page 38, the interest `；实际response SHA-256 `cb9b8ba45418abed92aab590dfc2d98ac4ad8bd34154e215f7085a180f1b4a23`，原分 `0`。
- DM终答 [终答节选]：`0.052 ⏎  ⏎ To calculate the FY2017 Interest Expense to Average Long-Term Debt Ratio, we use the following data found in the document: ⏎  ⏎ 1.  **Interest Expense (FY2017):** According to the "Interest Income and Expense" section`；实际response SHA-256 `10ec25710dc041fb8bf50411fb87e44241a9014659db1a0166161658d915a3ad`，原分 `1`。

PDF SHA-256 `f8af08ff6c4147351ec3a6e5e2c74e104678ce68fb0d6d476b1e43f685c09a3f`；packet SHA-256 `a7c56755ac2ff74948a875052e05f5ec0de3595602907eb24ba4d9f228c9d37e`；review SHA-256 `641753b101bf56727aecb7aa2c1046f9acfd85973e8a94a2dfe2e4ca468c2245`。

## 2. mmlb-0579（0 / 1 / 0）：事实已有，末页身份与终结失败

三主臂均读物理20/印16；work/DM把断句当仍有续页而query_update无终答，SD依摘要推断答no。 N1 Q0同5页按O排序可失败0→terminal1；Q/T/A又可反向。 SD既有1不证明其末页推理完整；22个0是execution_failure_zero，非22次judge判错。

实际QA页：work `[20, 19, 18, 5]`；SD `[1, 2, 3, 5, 10, 15, 20]`；DM `[11, 12, 13, 14, 20]`。

- PDF 20 / pdf_20_1：`overcertification, but it is ensuring that those children that are eli-`。来源 `/home/yzx/doct/artifacts/T029_r2/mechanism_packets/mmlb-0579/PDF_text/0020.txt`，SHA-256 `95f790646f3a6b12df4df5b4ff6c24026b661809c2328d58673e24a4f51b377d`。
- 原页图 20：原PDF物理20为最后页，印刷页16；可见Boehner/Yates/Kildee/Bost听证对话，末行eli-截断，无可见签名块。物理页/印刷页映射与可见对象按本r2实际PNG核验，不新判终答。 图像 `/home/yzx/doct/artifacts/pagecache/dpi150/e639029d16094ea71d964e2fb953952b/page_0020.png`，SHA-256 `2435c8eeb6e2ad8779c96f8a9a37bdeba9b6ba22f55acb4b6fdeaceeb9d97548`。完整区域/计数范围见review；辅助高分辨裁剪若有，标明并非reader输入。
- work没有合法terminal，执行状态 `failed`，原协议失败记0；完整raw/finish_reason保留于packet及review，不能拿scratchpad代终答。
- SD终答：`no`；实际response SHA-256 `87208643d813ec4feb34e17e281b609efa63a20c3468c243f468a09444669594`，原分 `1`。
- DM没有合法terminal，执行状态 `failed`，原协议失败记0；完整raw/finish_reason保留于packet及review，不能拿scratchpad代终答。

PDF SHA-256 `773e1fc44166300d1473853e48b2b0c3f16164e3e125b52db8c616a34fdf8ea7`；packet SHA-256 `8c3e207dcb18a6f84c97b4b60b7a256d4c52f0f0ad9038656da5382ac19cc54d`；review SHA-256 `802484cbb21819a23c249ff85f3023b052746c2e9ac6daddb33ce4b789d94449`。

## 3. mmlb-0859（0 / 1 / 0）：同图阈值对象被读错

同图10已输入；Accenture条末在250线右侧，SD计入数5，work/DM排除数4。 S/C及O条件性正反方向；TIA A0完整终答先4后5自修正得1，A1数4得0。 第8页只是厂商分类无金额；T/I实际别名，不能当独立收益或重复实验。

实际QA页：work `[10, 11, 8]`；SD `[10, 11, 8, 1, 5]`；DM `[6, 7, 10, 11, 12, 51]`。

- 原页图 10：原图标题Vendors With Big Data Revenues Over $100M；横轴0/250/500/750/1000。Accenture与Fujitsu条末位于250垂线右侧，CSC在左。图无逐厂精确数标，因此只核对象/阈值关系，不把raw近似260/275写成PDF精确收入。原PDF_text为空，视觉观察不伪称为文字可检索引文。 图像 `/home/yzx/doct/artifacts/pagecache/dpi150/bigdatatrends-120723191058-phpapp02_95/page_0010.png`，SHA-256 `bc92b8070ce39f6637f2883616244bae9c7700043dd3c2c1d06b0f5746ce5965`。完整区域/计数范围见review；辅助高分辨裁剪若有，标明并非reader输入。
- work终答 [终答节选]：`There are 4 all vendors with big data revenues over $250M. This is determined by examining the bar chart on Page 10, "Vendors With Big Data Revenues Over $100M," where the horizontal axis marks revenue thresholds. The ve`；实际response SHA-256 `36f233e46a480b9088ff38e73668c723d8c586c8085c47567538087a7ced0c26`，原分 `0`。
- SD终答 [终答节选]：`Based on the chart on page 10, titled "Vendors With Big Data Revenues Over $100M", there are **5** all vendors with Big Data revenues over $250M. ⏎  ⏎ By observing the horizontal bars relative to the $250M mark on the x-axis`；实际response SHA-256 `72949b917305b28c092f3821af3ad11563a770a4d8e5cd7ea5a95476490b7a06`，原分 `1`。
- DM终答 [终答节选]：`Based on the chart on page 10, titled "Vendors With Big Data Revenues Over $100M", there are **4** vendors with big data revenues over $250M. ⏎  ⏎ The vendors identified are: ⏎ 1.  **IBM** (approx. $950M) ⏎ 2.  **Intel** (approx`；实际response SHA-256 `2cd40b511e1aa075f8912bcda5ef490928853fd8750fad5df319fdb4972d0cba`，原分 `0`。

PDF SHA-256 `8cbcce574c75ffb1e78905910616493ad88242e98047aa93ec648a798a64ece3`；packet SHA-256 `6c841b05647b6b663d0049f4c4b921111a9fccbdcdfd464ec406235533b9a6cc`；review SHA-256 `7764466fb9a408b72655001540658f9f64304c6fe731128f3dffa4702c6e9270`。

## 4. mmlb-0903（0 / 0 / 1）：同页步骤重组；部分分差未解释

51/52原圈号1–4；主work/SD终答重组3步、DM保留4步。 S0帽16→9为0→1；N1 Q/T/A有分差，但Q0控制终答也含完整4步却既有0。 该Q0与若干得1终答之间评分语义原因未建立，不能都写成QA修复事实。

实际QA页：work `[51, 52, 61, 62, 63]`；SD `[2, 32, 38, 39, 41, 42, 45, 51, 52, 57, 59, 61, 62, 68, 69, 105]`；DM `[51, 52, 53, 61, 62, 63]`。

- PDF 52 / E3：`Wake the computer up if the computer is in standby (sleep) or hibernation mode. ⏎ 2`。来源 `/home/yzx/doct/artifacts/T029_r2/mechanism_packets/mmlb-0903/PDF_text/0052.txt`，SHA-256 `82e0e825239f909d54bc5f56964d3957bf48537d82675fddc81e3138c3e0728a`。
- c0n1o1q0 / E13：`4.  **Select Output Device:** Click the speaker icon in the upper right corner of the screen and select **[WH-1000XM4]** as the output device.`。来源 `/home/yzx/doct/artifacts/T029_r2/wire/t029p-6a09ca81665449c8b5f03be36b202b16.response.json.gz`，SHA-256 `e576cd66456b8c70c2a98e4694f74b8946db801bb67f948d03a8bb277dbe8ed5`。
- qa_t0i0a1 / E14：`2.  **Verify Status:** Check that the indicator (blue) repeatedly flashes twice in a row. You will hear the voice guidance say, "Bluetooth pairing."`。来源 `/home/yzx/doct/artifacts/T029_r2/wire/t029p-a2b2fb5ca96040428602f50423b530b6.response.json.gz`，SHA-256 `d1540daec74342e7ca89a6c709dd3eefbc66f58eae25db79546115c79fc01870`。
- 原页图 52：原页图左侧连续圆圈2 Wake、3 Register、4 speaker output，圈3内部又有1./2.子步骤，不能混作主步骤数。已用view_image人工核原像。 图像 `/home/yzx/doct/artifacts/pagecache/dpi150/stereo_headset/page_0052.png`，SHA-256 `e35fcf8af4bb8721e5b1db04ef3fb2cbb86980790bf188e60aeeabc9b59c6523`。完整区域/计数范围见review；辅助高分辨裁剪若有，标明并非reader输入。
- work终答 [终答节选]：`To pair and connect the Sony WH-1000XM4 headset with a Mac computer, follow these steps based on the provided manual: ⏎  ⏎ **Prerequisites:** ⏎ *   Ensure your Mac is running macOS version 10.10 or later. ⏎ *   Verify your compu`；实际response SHA-256 `ef194e9292640fe7bc5027735ff34b75ace83ff93b4c727aab501e2312db670f`，原分 `0`。
- SD终答 [终答节选]：`To pair and connect the Sony WH-1000XM4 headset with a Mac, follow these steps: ⏎  ⏎ **Prerequisites:** ⏎ *   Ensure your Mac is running macOS version 10.10 or later. ⏎ *   Verify that your Mac has Bluetooth support for music pl`；实际response SHA-256 `5daac5dfbb71f5fcde2e5d1f44401f368e33a8162a103765903271802770add1`，原分 `0`。
- DM终答 [终答节选]：`To pair and connect the Sony WH-1000XM4 headset with a Mac, follow these steps depending on whether you are pairing for the first time or connecting to a previously paired device. ⏎  ⏎ **Prerequisites (for both):** ⏎ *   Ensur`；实际response SHA-256 `15664a8689b9980d949d3f0e7fe51bc121db208d458b0a480e76fe5ea936b2fd`，原分 `1`。

PDF SHA-256 `d17cde8229847cb53926e578d70410cf46f9dbfb8a0d62cf675e18c3625507e3`；packet SHA-256 `67e9cd188fadf3a97e5cad75ccea56502d6c3c0718bea5c301bd5dbd9b10c82c`；review SHA-256 `3c493664c07e6beb0f1c8a8afcce54e7a14902a68047eefb9915a4aad2a026c7`。

## 5. mmlb-0120（0 / 1 / 0）：同图国家/年龄/数字错绑定

同第5图，30–49应U.S.72/Germany35；work用72/71算差1、DM用71/35算差36，两者score0；SD算差37且score1。 S两条实际QA只改generated summary，S1损1→0；O与Q方向相反，TIA T1A1损。 71是U.S.50–64值；无新图或目标数首次进入，不将S效应独立归短度。

实际QA页：work `[5]`；SD `[5]`；DM `[4, 5]`。

- 原页图 5：原图两行分别U.S./Germany；30–49灰点为U.S.72、Germany35；U.S.50–64绿色点71、U.S.65+橙点73，德国50–64为28。正文PDF_text只给18–29/65+示例，没有图上72/35数字，因此目标数与71跨行/跨年龄绑定以原页图核验，不伪称在提取文本可检索。 图像 `/home/yzx/doct/artifacts/pagecache/dpi150/PG_2020.03.09_US-Germany_FINAL/page_0005.png`，SHA-256 `be2c4d92e5646ec6fa601d7eaaa7580baa47aeb10dea78a1109a92e8a1f38c92`。完整区域/计数范围见review；辅助高分辨裁剪若有，标明并非reader输入。
- work终答：`Based on the chart on page 5, among people aged 30-49, 72% of Americans and 71% of Germans have a positive view of the bilateral relationship. The difference between these percentage values is 1%.`；实际response SHA-256 `686599c93abd806778c5b077050a7c0ee2beb744aec058bc8069b87ff2925ac0`，原分 `0`。
- SD终答：`Based on the chart on Page 5, among people aged 30-49, 72% of Americans and 35% of Germans have a positive view of the bilateral relationship. The difference between these percentage values is 37%.`；实际response SHA-256 `9d528295f6e6d2ca3f51d8d4eff2cb23f481e976fe42becff8b2baeb90acbf56`，原分 `1`。
- DM终答 [终答节选]：`Based on the chart on page 5 titled "In both nations, young people have the most positive view of U.S.-Germany relationship," the percentage of people who would describe relations as "good" for the 30-49 age group is: ⏎  ⏎ *`；实际response SHA-256 `a15ddaffea3c8ef352650c9a52e9fade43e636b22ee605825969e653a77433ff`，原分 `0`。

PDF SHA-256 `538faebdf5ff106946523de5cf66c2a55dfd5f5cf1fa77558bf8bfad88ba4a86`；packet SHA-256 `8db4d00e75cdb8c48ad3f3a9ddca88e3e4e7d960924fe1d78ee5a1f7d60ec709`；review SHA-256 `f6addb13e2001799c5b8a1626a9ec9a9ded58bc14fa10e5404896963549788e1`。

## 6. mmlb-0832（1 / 0 / 0）：直接标题源与作业名冲突

2为Unit1正式标题，3为Unit2，15是作业表；work读2正确，SD和DM用作业名代Unit1。 S0→S1为0→1；固定S1 N0→N1为1→0，N1漏2且static摘要覆盖。 SD query summary已有正确标题却未采纳；N整体包未单拆结构/13提示/覆盖。

实际QA页：work `[1, 2, 3, 4, 15, 16]`；SD `[1, 3, 4, 15, 17]`；DM `[3, 5, 15, 16]`。

- PDF 2 / E1：`SEMESTER 1: QUARTER 1  ⏎   ⏎ UNIT 1: Understanding Economic Systems and Business  ⏎   ⏎ `。来源 `/home/yzx/doct/artifacts/T029_r2/mechanism_packets/mmlb-0832/PDF_text/0002.txt`，SHA-256 `36957a63e7afcda3361efdbb56542675f9253b557f1a3bb37fc8fa419ca03823`。
- work终答 [终答节选]：`Based on the provided document pages, the names of the units for Semester 1, Quarter 1 are: ⏎  ⏎ *   **Unit 1:** Understanding Economic Systems and Business ⏎ *   **Unit 2:** Making Ethical Decisions and Managing a Socially Re`；实际response SHA-256 `f8f5bb29073c195d8ee8dc929a58f92eefe35309a8221bb327b306570a0a25b4`，原分 `1`。
- SD终答 [终答节选]：`Based on the provided document pages, specifically the "Summary of All Key Assignments" table on page 15 and the unit details on page 3, the names of the units for Semester 1, Quarter 1 are: ⏎  ⏎ *   **Unit 1:** Predicting Y`；实际response SHA-256 `96d0fa34e900e73ef1292d8e15f63f298cb6e0718f604e9596990a2d2f0a20d9`，原分 `0`。
- DM终答 [终答节选]：`Based on the provided document pages, specifically Page 15 and Page 3, the names of the units for Semester 1, Quarter 1 are: ⏎  ⏎ *   **Unit 1:** Predicting Your Success: TED TALK, GRIT: The Power of Passion and Perseverance`；实际response SHA-256 `848f7285a1f181fe71cbce9253b0f9c17a1f21ad9c9c2f11f1f600efbe66924d`，原分 `0`。

PDF SHA-256 `f2eb17a3ad57b7cf547da596a67f71b00c00d4c7e93d03a5ad9ec2d16c5618dd`；packet SHA-256 `d7f27d9c4a06f6a5b3134ed9f937b5d0f8a1b1950bc5f06c6b53098143d49cb3`；review SHA-256 `b37a8f29dc84100397e7b9f3c3571f7a7bdd12d10b293557ec7a8df3af0e317b`。

## 7. mmlb-0960（1 / 1 / 0）：同因果链的问题指向改变

20/21的CFC→臭氧→UV→burn链三主臂均见；work/SD yes，DM将cause限定为direct cause而答no。该限定未在原问提出，其产生来源未确定。 N/O/Q会将已有间接链的yes改no；TIA只有A实际变化，无新事实。 这是原问与模型改述的行为核对，不能证明格式词Directly导致限定，也非新健康因果判断；部分短答来源为冻结T021 exact复用。

实际QA页：work `[21, 20]`；SD `[20, 21]`；DM `[20, 21]`。

- 原页图 21：原页标题P1h: UV Radiation on Earth and Atmosphere，左侧框明示CFCs使臭氧变薄及臭氧过滤进入地球辐射/辐射摄入增加；右下为UV rays and their effect on skin图。PDF_text为空；以下为人工核图可见文字，非程序从空文本取得。 图像 `/home/yzx/doct/artifacts/pagecache/dpi150/b3m5kaeqm2w8n4bwcesw-140602121350-phpapp02_95/page_0021.png`，SHA-256 `645a7189cd0eb21b9e05a4aefbe6488d38051b4a58a1381b147c38ac52aa0bf3`。完整区域/计数范围见review；辅助高分辨裁剪若有，标明并非reader输入。
- work终答：`yes`；实际response SHA-256 `20ad50dceebef63030d1daa3255f86772e7c3ea42489c7dca1e36a39c130cddd`，原分 `1`。
- SD终答 [终答节选]：`yes ⏎  ⏎ The document supports that CFCs cause skin burns through an indirect causal chain. Page 21 explains that CFCs cause the ozone layer to thin, which reduces the filtering of harmful UV radiation. Page 20 then details `；实际response SHA-256 `c83b131aaf304281b546347315ffc4cde94dff4801e37301a3270dacd6c49c28`，原分 `1`。
- DM终答 [终答节选]：`No, CFCs do not directly cause skin burns. However, they indirectly contribute to conditions that can lead to skin burns. According to the document, CFCs (Chlorofluorocarbons) cause the ozone layer to thin. The ozone lay`；实际response SHA-256 `cc556e74af4365fcdce3c3f9142a8ba88bbf13d6add717db40b06cf622f9614f`，原分 `0`。

PDF SHA-256 `43be9592854c7da10bf011335faec017b726ff2e23bb4ccae7e8fe88d7801f22`；packet SHA-256 `3ce608a77cd8ad6dd0342aba96e5036cb94bd428ec5173210a72696eb8037215`；review SHA-256 `49817d82b02ca24c90112d560ba4c6d8aa8d7a0930c375290a1c6358a13bd21a`。

## 8. mmlb-0704（0 / 0 / 1）：同caption角色使用与上下文帽

caption1各主臂均见；work优先回答背景联邦案Hanson，DM按主案caption答PIC。 S1 10→9页仅删除15为0→1；N/O/Q交互；TIA T1A0一个共享length无终答失败。 不能将Q包/排序某一页独立归因；保留同caption已进入及模型完成性问题。

实际QA页：work `[1, 2, 3, 5, 6, 7, 10, 11, 14, 15]`；SD `[1, 5, 6, 7, 8, 10, 14, 15]`；DM `[1, 2, 5, 6, 10, 11, 13, 14, 15]`。

- s0c0p0 / E3：`Based on the provided summaries, the defendant of this case is Diane Hanson`。来源 `/home/yzx/doct/artifacts/T029_r2/wire/t029p-a5f7dddbb4df43cdbfc5127de0243e59.response.json.gz`，SHA-256 `56447371b1f860fd010d2462e89a282256589682aca860af946d9057fee1fdc4`。
- s0c0p0 / E5：`The document summary confirms that the defendant is Diane Hanson.`。来源 `/home/yzx/doct/artifacts/T029_r2/wire/t029p-812ba2e8d28e46adabb39e9bcc10d55d.response.json.gz`，SHA-256 `1ca3ab821aeb1b69e72ed279f09bad701910ad4c3f4ce36050eda21557457df9`。
- work终答 [终答节选]：`Based on the provided document, the identity of the "defendant" depends on which legal proceeding is being referenced, as the document discusses two separate cases involving Diane Hanson: ⏎  ⏎ 1.  **In the Federal Lawsuit:**`；实际response SHA-256 `a27c285651c00537ea2a93eeeadefbbf5e20ebd9fd9c6f3612d130afdb2afb2e`，原分 `0`。
- SD终答 [终答节选]：`The defendant of this case is Diane Hanson. This is explicitly stated in the case title on the first page of the document: "Re: Diane HANSON v. DELAWARE STATE PUBLIC INTEGRITY COMMISSION." The document details an appeal `；实际response SHA-256 `1ca3ab821aeb1b69e72ed279f09bad701910ad4c3f4ce36050eda21557457df9`，原分 `0`。
- DM终答 [终答节选]：`The defendant of this case is the **Delaware State Public Integrity Commission** (often referred to as the "PIC"). ⏎  ⏎ This is identified in the case caption on Page 1, which reads: ⏎ "Re: Diane HANSON v. DELAWARE STATE PUBLI`；实际response SHA-256 `9d07d4e7aa20513aad1eb59cb368f0d33194fbe78bb6660899fc06b8a423cfce`，原分 `1`。

PDF SHA-256 `c6cca153a7681b0af2b51f06f2528affe5b4198e3a3990a64cb0f62eb928f860`；packet SHA-256 `1e5b72699ae96f05c401e20e48d21a9d38d3f37a0a45130581b9a16812780db6`；review SHA-256 `f06bdd3104a9d21505f3ce814dd3f7ba1d467fc29ec9137cb572f9c7c387d5bf`。

## 9. mmlb-1007（1 / 0 / 1）：具体兼容事实进入；排他性不足

SD缺28；work/DM读One40 stand兼容OnePOD Wearable及Apple Watch句，既有yes1。 候选两C都含28，实际导航决定进入；N1 O改变九页子集，非纯排序。 原兼容句没有only，终答排他性靠目录关联/缺省推断，得1不补足此事实缺口。

实际QA页：work `[11, 28, 29, 30, 50, 51]`；SD `[6, 7, 11, 45, 46, 47, 50, 51]`；DM `[26, 28, 29, 30, 31, 32, 33, 50, 51]`。

- PDF 28 / pdf_28_1：`Compatible with One55, One60, One65 and One40 standard and split-level stands`。来源 `/home/yzx/doct/artifacts/T029_r2/mechanism_packets/mmlb-1007/PDF_text/0028.txt`，SHA-256 `4ce41b56570650542a42ae1c465a3ec46ce87d90b4d48a2f2a34028c9ee84e0d`。
- 原页图 28：OnePOD Wearable/Apple Watch Solutions，图示Apple Watch；兼容句列One55/60/65/40 standard and split-level stands，底部Watch Series3/4/5/6/SE/7。此图绑定新实际PNG。兼容关系可见，未写One40所有可能用途的only排他断言。 图像 `/home/yzx/doct/artifacts/pagecache/dpi150/2021-Apple-Catalog/page_0028.png`，SHA-256 `40c4ac43eae77184806f7d1e24cb25208186bee0c5f7cbd4872ed71b9c528382`。完整区域/计数范围见review；辅助高分辨裁剪若有，标明并非reader输入。
- work终答：`Yes`；实际response SHA-256 `72564b17cd46b44f72040cd6bf74204717e1caf719a0c82ba2bd21e306487e58`，原分 `1`。
- SD终答 [终答节选]：`No. According to the document summary, the One40 is part of the broader OnePOD ecosystem, which lists compatibility with iPhones and iPads in other sections. The summary explicitly states that the document suggests the O`；实际response SHA-256 `32217324e1192ab4a0b90060b2c7ed877c89a8874b29b0aec631e623cc107596`，原分 `0`。
- DM终答：`yes`；实际response SHA-256 `39bd07b3df4a615b4d6d8744dc2ab08fc3bc094b77425e5368bef0238b7d85d6`，原分 `1`。

PDF SHA-256 `6ec3f43d9efb3df34e3ee3f0f72c2a3497892bdaf960fc0e6ce6a507bbc08425`；packet SHA-256 `32ed2367fbc79e68edd5087236f68b0cfb4be431de77589ed7b6e47a68ce9587`；review SHA-256 `f3f14842ed625c5067eac69f68bdbeb508d5e0e63a2410b1fa38f137ad3be014`。

## 10. mmlb-0270（1 / 1 / 0）：同图相邻标记被合并

同slide11，绿4黄3；work/SD分出MenloPark/PaloAlto贴邻两黄，DM合为一处读黄2。 同3页O换序可1→0；TIA A只修绿5→4但黄仍2、分仍0。 图例点、红ZONE节点/小站点另类，不能混计；额外页不提供新program总数。

实际QA页：work `[11, 12, 13]`；SD `[11]`；DM `[2, 11, 13]`。

- 原页图 11：原slide City policies to reduce trips，左下图例绿色Established、黄色Developing。地图地点标记是绿色4个（SF顶、SanMateo一处、MountainView/Sunnyvale两处）；黄色3个（MenloPark/PaloAlto贴邻两个及SanJoseDiridon一个）。图例自身两个色点、右侧红ZONE1–6节点、沿线路白心红边小站点均非同类program地点符号。以下为人工核图对象定位，不新增终答评分。PDF_text为空。 图像 `/home/yzx/doct/artifacts/pagecache/dpi150/caltraincapacitymountainview1-150701205750-lva1-app6891_95/page_0011.png`，SHA-256 `7781667e307b778bf2afbac5759ffa39999b9c57370bc2b401436b5e15dbd08e`。完整区域/计数范围见review；辅助高分辨裁剪若有，标明并非reader输入。
- work终答 [终答节选]：`There is 1 more location for Established compared to Developing. ⏎  ⏎ Based on the figure on slide 11 ("City policies to reduce trips"), we can count the locations indicated by the legend: ⏎ - **Established** (Green circles): `；实际response SHA-256 `f04c65067ff878c8199435a8cf9587f869e275aa66a5d8f46c026a2d8b5f8b58`，原分 `1`。
- SD终答 [终答节选]：`There is 1 more location for Established compared to Developing. ⏎  ⏎ Based on the map on slide 11: ⏎ - **Established** (represented by green circles) has 4 locations. ⏎ - **Developing** (represented by yellow circles) has 3 loc`；实际response SHA-256 `fe774642280822c2a708bb6530f4ce4ec88f8ec0055ceb3b6f0a6c4a49ac16ae`，原分 `1`。
- DM终答 [终答节选]：`There are 2 more locations for Established compared to Developing. ⏎  ⏎ Based on the figure on slide 11 ("City policies to reduce trips"), the map displays the following counts according to the legend: ⏎ *   **Established** (G`；实际response SHA-256 `e97bc64cbf34b8261c97d8e777c4a08a3246e914e88c6dcc215768ff7dfe6ab5`，原分 `0`。

PDF SHA-256 `ebe07324dff37acdb4f322bcea916736ce911a4b9e0678099a4e4a0ce2e0f418`；packet SHA-256 `9fb8604b4e4a0e5c039899372c4744b5cb3eae00e73529b6e3a1822a9634d603`；review SHA-256 `5684f332db53835dfc794a22638be2461e87153d61c959beeb14e39b85963c00`。

## 11. mmlb-0066（0 / 1 / 1）：事实已有，要求显式元比较而拒答

原12是A.1/A.2，13是更长A.3；work已见A.3但要求显式词数比较而not_answerable，SD/DM答A.3。 S1页数13→帽9保留3/13为0→1；14桥臂与TIA全1。 辅助计词163/195/508有明确抽取口径，非官方词数；DM把A.3误引12，实际13。

实际QA页：work `[3, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24]`；SD `[13, 15]`；DM `[3, 4, 12, 13, 14]`。

- s1c1p0 / E4：`they do not explicitly state which specific step consumes the most words or computational resources.`。来源 `/home/yzx/doct/artifacts/T029_r2/wire/t029p-1fadb7ba030f405aa053765c1446852a.response.json.gz`，SHA-256 `77a05d5ba761ea38553fe708655518ae53cffa87f18c83ae3723eb2048ded72a`。
- s1c0p1 / E7：`Based on the provided document, the step that takes the most words to describe is **Evolutionary Question Generation**.`。来源 `/home/yzx/doct/artifacts/T029_r2/wire/t029p-2a13a6151b654c0bafb6758a468dab03.response.json.gz`，SHA-256 `7b137aa756b51a5f0781bedb7abb9b92141c25ff6fa1f63dac11abfc098b3887`。
- PDF 13 / E12：`A.3 ⏎ Evolutionary Question Generation ⏎ We employ an “evolutionary question generation” ⏎ approach inspired by WizardLM (Xu et al., 2023) ⏎ and DKGen (Qian et al., 2023), where we gradually ⏎ increase the set of knowledge required by injecting ⏎ knowledge through iterations. In each iteration, ⏎ LLMs extend the  [截取，完整引文见JSON]`。来源 `/home/yzx/doct/artifacts/T029_r2/mechanism_packets/mmlb-0066/PDF_text/0013.txt`，SHA-256 `104904dcf8688d971a83b6ac09c3581b0b6a30f4ca52402395ac6bab13c8da9c`。
- 原页图 12：右栏：A.1 Person Selection标题至A.2 Name Disambiguation标题前；其下A.2文字延伸至右栏底并续到下一物理页左上。左栏为参考文献，不当作A.1/A.2正文。 图像 `/home/yzx/doct/artifacts/pagecache/dpi150/2310.05634v2/page_0012.png`，SHA-256 `7c5100a1f730d527f3ea68474842242bc20d46bf54a092356b31014829c99dea`。完整区域/计数范围见review；辅助高分辨裁剪若有，标明并非reader输入。
- work终答 [终答节选]：`The document does not contain the information needed to answer this question. While it details the dataset construction steps (Person Selection, Name Disambiguation, and Evolutionary Question Generation), it does not pro`；实际response SHA-256 `a78e9dcec9cd5a75a1fdb330fb1240c7dbde6ada5b3ba7ef1b2d7f758081168e`，原分 `0`。
- SD终答 [终答节选]：`Based on the document summary and the content of the provided pages, the step that takes the most words to describe is **"Evolutionary Question Generation"**. ⏎  ⏎ The document summary explicitly identifies this step as the `；实际response SHA-256 `c1b55c82e85b8d9d0083cb35021dbe433521ade7ab29323f9dc9255f88d1a674`，原分 `1`。
- DM终答 [终答节选]：`Based on the detailed description of the dataset construction pipeline found in Appendix A (Page 12), the step that takes the most words to describe is **Evolutionary Question Generation**. ⏎  ⏎ While the document outlines t`；实际response SHA-256 `8c7e1aabc964b798a5e6e52f1b0e96ecc3d6e69e9e8d9633c3fa37c87d181ed8`，原分 `1`。

PDF SHA-256 `7cb9c5f18f753325319d7cacf5d5a53d39ce1cf368c28fc85455388955cf0dfe`；packet SHA-256 `016d659ca6e3b1fb19365d07547ce375f6b93de45d941e51487cf80e6bb75226`；review SHA-256 `b8e271eb83b165a2be23d2579b8d4f302a3e75cffd7d0d021022e430863fb4b8`。

## 12. mmlb-0881（0 / 1 / 0）：导航错绑页码；正确页上的计数与终结仍失败

S1 N0将Figure9说明错绑页6而非16，work只给query_update；DM回到16却length无终答。原内容左2/右17差15，SD虽终答15，raw却右15/左0，结果抵消。 S0读16既有1；S1读6为0；N1恢复16，Q0错数11，Q1预算内无terminal，TIA亦未救回分数。 头像与对话内容emoji分开计数；原150dpi与500dpi局部查看分别留hash/区域。SD得1不代表逐项视觉计数忠实，不人工改分。

实际QA页：work `[6]`；SD `[16]`；DM `[16]`。

- s1c1p0 / E7：`Based on the provided summaries, Page 6 is the only page that explicitly mentions Figure 9.`。来源 `/home/yzx/doct/artifacts/T029_r2/wire/t029p-922ead4fdada43a9ae1971046d995950.response.json.gz`，SHA-256 `d588bd3d4cf2fde9059db409a9e1b2f02fd484b1fadcc8ac6f4b0a58c4e7b7d6`。
- s1c1p0 / E10：`the visual evidence on Page 6 clearly shows Figure 5, not Figure 9.`。来源 `/home/yzx/doct/artifacts/T029_r2/wire/t029p-9c23b7cd5d8c4e2fa3c71d2b80fde1e2.response.json.gz`，SHA-256 `9b7fe09557736eacc64f40965f856103bf29e501f66f466d8fa8a957bbc5e29b`。
- s0c0p0 / E15：`**Left Subfigure:** Contains 0 emojis.`。来源 `/home/yzx/doct/artifacts/T029_r2/wire/t029p-3ddfd585fe814e5389f08ee3d066e0cb.response.json.gz`，SHA-256 `f4e54bf1af8a4d68b4b86ddb5b5d2fcd67e50cf8c6f826c95cfb390121ee577e`。
- s0c0p0 / E16：`**Right Subfigure:** Contains 15 emojis distributed across four responses:`。来源 `/home/yzx/doct/artifacts/T029_r2/wire/t029p-3ddfd585fe814e5389f08ee3d066e0cb.response.json.gz`，SHA-256 `f4e54bf1af8a4d68b4b86ddb5b5d2fcd67e50cf8c6f826c95cfb390121ee577e`。
- c0n1o1q0 / E17：`The right subfigure in Figure 9 contains 13 emojis, while the left subfigure contains 2 emojis.`。来源 `/home/yzx/doct/artifacts/T029_r2/wire/t029p-c1292757d42c4ee5a0413603d7d25d4d.response.json.gz`，SHA-256 `1679abedf9623ed68c331e6989cab3ffa4df71da338888900d42cbde489537a6`。
- 原页图 16：Count emoji glyph groups inside reply bubbles; exclude black human/blue robot circular role avatars and all text. A national flag is one visible emoji glyph group. 图像 `/home/yzx/doct/artifacts/pagecache/dpi150/2307.09288v2/page_0016.png`，SHA-256 `6d18c81fc7d8fee785789d3ecfa226c7c1f5aeb193028d9dd0a12f75ee04749a`。完整区域/计数范围见review；辅助高分辨裁剪若有，标明并非reader输入。
- work没有合法terminal，执行状态 `failed`，原协议失败记0；完整raw/finish_reason保留于packet及review，不能拿scratchpad代终答。
- SD终答 [终答节选]：`The right subfigure has 15 more emojis than the left subfigure. ⏎  ⏎ **Analysis:** ⏎ *   **Left Subfigure:** Contains 0 emojis. The model responses consist only of text or a single image icon (laptop). ⏎ *   **Right Subfigure:**`；实际response SHA-256 `f4e54bf1af8a4d68b4b86ddb5b5d2fcd67e50cf8c6f826c95cfb390121ee577e`，原分 `1`。
- DM没有合法terminal，执行状态 `failed`，原协议失败记0；完整raw/finish_reason保留于packet及review，不能拿scratchpad代终答。

PDF SHA-256 `1df284ce95f783002074bfe8f21d47c646b396ceb1736ea3ec0ea212fc070d91`；packet SHA-256 `35019215a8ef4566f4e32d0d8893d011293ef034fd8485fea20de053638a8c5d`；review SHA-256 `b2a2a319fdb1d4ae90177e05a086f47363131af22fd14d781c0a72c1ccca0343`。

## 证据与解释边界

九页帽在0704、0066以及0903的特定固定背景下有0→1局部对照；这些例子反驳“绝对无效”，但不能据此宣布总体正收益。这些对照固定caption/目标页、改变其余上下文；被删页的具体内容、上下文数量与生成行为各自如何产生分差，未被继续独立拆分。

0832的N1漏正式标题源并覆盖生成摘要，是清楚的损失链；N内含结构、13页提示和静态summary三项，现有N处理不能独立估算三项各自效应。O有纯顺序例（0120、0270等），也有超九页后改变子集的1007，不能统一写成“排序”。

0903中C0N1O1Q0已完整写出正确四步骤却原分0，若干变体原分1；这里只能记录分差及原文，尚无证据把全部分差归为理解修复。1007只证明兼容而非only；0881得分正确与组件计数忠实也必须分开。0579、0704、0881的无terminal路径属于执行完成性，不能把逻辑别名数当独立模型失败次数。

本回看不为任一模块命名创新，不从这12例给总体胜负比。全量因子估计需与这些实际机制相互约束；若模块在某题根本没有改变实际wire，就只能说该题未触发，不能推广为模块全局无用。

## 可复算绑定

plan SHA-256 `e9b142ffb2c89238b942d4f3aafb55e4ada36ab560c4959f5a0a3b99a8ac7644`；freeze SHA-256 `ac7dc1f397c887d4b13d53425772ef2901d6befd534bfd75e0556bd61a0fbfe5`；selection SHA-256 `0679c84c728047b20cd43bbb9e94fa5daf9efc9dea008efa474295301211191e`。

锁定时judgments精确append前缀SHA-256 `a3854c0eca6bcda991bbbaf90dea0142d589d2cfffe0958bd9da0f841148d454`，1595行 / 3413491字节。逐行rolling SHA重构命中；至第12例前32个可答题三主臂齐分；重算首12、方向和records完全相同，未重写selection。

独立事实审计passed：301条literal引文、119个原PDF页重抽取、12×29=348个固定分源与12×56=672条因子相邻边绑定；原页图hash/实际QA来源及0881三张辅助clip按原顺序精确RGB重放。该审计核字节/页码/引用/原分来源；人工观察不是终答重评，也不冒称全1091页重渲染。

分源数量：`{"T021_v2_exact_same_case_answer": 29, "execution_failure_zero": 38, "new_judge": 281}`。实际QA失败的0与normal terminal得0在完整review中分列。

完整reviews `/home/yzx/doct/mpdoc-lab/research/results/T029_r2/fact_reviews.jsonl`，SHA-256 `e95de9d6939ca6b84398a6f5b737d803c38fbaf347ba3b53d424432a279142e6`；事实审计 `/home/yzx/doct/mpdoc-lab/research/results/T029_r2/mechanism_fact_audit.json`，SHA-256 `e6f7f87ca335ba63c396ae124b3e6fa7ee37d76fbad943e2a5a69ea6fc626843`。

全量模型生成、裁判和终审仍由根任务执行；本报告没有额外API调用，也没有改动冻结输入、旧基线或既有分数。
