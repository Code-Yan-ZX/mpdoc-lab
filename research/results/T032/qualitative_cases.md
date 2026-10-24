**T032固定四例：仅作输入事实观察，不作新判分或因果归因。**

选择严格沿用case_analysis：J−I按sample_id排序的前两个wins、前两个losses。下列0分若来自执行失败，单独注明。完整page/bbox/路径及像素尺寸见[JSON](/home/yzx/doct/mpdoc-lab/research/results/T032/qualitative_cases.json)。

1. **0117，win：J=1，I执行失败计0。** I输出至16384上限且无有效terminal；J正常拒答。J增加[p13温度计分组图](/home/yzx/doct/artifacts/T032/prepared_v3/mmlb-0117/J/007_page13_crop_p13_r000.png)，I增加[p22政治倾向趋势图](/home/yzx/doct/artifacts/T032/prepared_v3/mmlb-0117/I/019_page22_crop_p22_r000.png)。两臂均无完整非平凡detail组，不能把胜例归因为关系保留成功。

2. **0296，win：原裁判J=1、I=0，两臂正常。** I有[p5结构图detail](/home/yzx/doct/artifacts/T032/prepared_v3/mmlb-0296/I/003_page5_crop_p5_r000.png)及p8结果表detail，J只有相同原页overview、另加标题/正文。结构图I为384×222，J overview对应约157×91；该胜例不能支持“J让关键图表更清楚”。

3. **0152，loss：原裁判J=0、I=1，两臂正常。** J缺少p9图/标题完整组及p10 Venn图和题注detail，增加题干正文与表格行名。可是[p10原页](/home/yzx/doct/artifacts/T032/prepared_v3/mmlb-0152/A/02_page10.png)仍在共享overview，Venn区域约285×271，比I额外detail256×244还大；I题注则明显放大。可观察预算取舍，不能据此断言J漏看图而漏计。

4. **0240，loss：I原裁判1；J终答解析失败计0。** [p17源表](/home/yzx/doct/artifacts/T032/prepared_v3/mmlb-0240/A/03_page17.png)的城市列头/1890行在[I detail](/home/yzx/doct/artifacts/T032/prepared_v3/mmlb-0240/I/015_page17_crop_p17_r003.png)为798×96，J只在overview保留约275×33；J另增加封面署名和正文。选区差异可见，但J的直接计零原因是mismatched_analysis_close，不能据此认定人口表缺少detail导致失败。

四例不覆盖第三个loss，不能完整解释净−1；所有正确性沿用gpt-6-luna既有结果，执行失败按原协议计0。缺少detail不等于缺少原页，观察也不证明因果。本次无新增模型/裁判调用、无重跑、无调参。
