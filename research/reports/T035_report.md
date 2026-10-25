# T035 Report — 32题局部证据读取上限验证

- Status: DONE；128条生成及128条固定判分全部结清，停止本读取路线，不训练、不扩量。
- 日期：2026-10-25（Asia/Shanghai）；绝对截止2026-10-26 10:12:29 UTC。
- 生成/评分源码冻结提交：`c9aa2115`；计划SHA256：`c48a7d97de760070303b0d2eccd7ad7921643290619de3d668d81a7979c6b752`。
- 自有GPU0、独立8035；实际服务1111.176秒（18.52分钟，0.30866 GPU小时），已正常释放；整个任务在一天内完成，无训练。

## SUMMARY

用户授权的一次32题上限筛选，16旧错/16旧对、32份不同物理PDF，目的是决定是否值得进一步研究证据读取训练。所有题、四臂输入、源码、预算和门槛均在首次模型请求前冻结。原固定底座仍为SD + DocMemo页摘要、T029 `s1c0p0/r1`、661/1091。

完整固定判分A/B/C/D为16/15/17/16（各32题），B−A净−1、C−A净+1、D−A净0。16旧对分别保留14/12/14/13。B/C各仅认证同一题0141的真实读取修复，均未过事前效果、保护与机制门。按用户指令停止本路线，不训练、不扩1091、不在这批错题上追加调参。

这是有源定位特权的内部投资筛选，不能作全量准确率或SOTA结论。最终复核还发现B0071局部图截短算法，须保留这一干预缺陷；本轮没有验证一个普适、完美的oracle上限。

## 对照与输入

| 臂 | 冻结干预 | 性质 |
|---|---|---|
| A | 原底座实际QA原PNG及页序，统一最终提示同期直接回答 | 本轮控制，不继承旧正确数 |
| B | 全部QA页低清概览 + 按关系完整目标设计并事前核对的局部裁图（0071事后发现截短） | 特权视觉呈现诊断 |
| C | 与A完全相同原图 + 核实过的局部原始文字/表结构转录 | 特权可转录证据诊断 |
| D | 与B完全相同概览 + 固定问题/布局/原生文字选区得到的局部图和源文 | 无训练、0额外模型调用的自动原型 |

同Qwen3.5-9B、每题同seed、统一最终提示、temperature0.1、top_p0.001、native thinking关闭；每臂一次QA、8192输出上限。每题视觉共同上限严格等于A原QA图像总token，辅助文字共同上限24000字符。相同上限不等于实际输入/输出token或算力逐项相等；实际量单列。

B/D共享概览字节、原QA页序和渲染分配器；概览目标为每原图约35%视觉token，剩余预算等分给最多4个局部视图。局部图从同源PDF300DPI裁切并等比降采样，逐图以准确processor grid计量，不强行拉伸或填满剩余额度。四臂预定视觉token合计A/C各206047、B166944、D175141。

D只读问题、实际QA页、PDF和旧布局缓存：组框/成员框并集加2%页边距，IDF查询覆盖+.25 TF-IDF余弦+.10视觉组先验，IoU>.85去重，固定前4区。附文只取源PDF文字，未使用GT、证据页、oracle注释、旧答案/分数或另一次VLM取证。这不是LoC、InterTab等近期方法的正式复现。

## 样本、源注释与限制

合格143题/45PDF，固定seed20261025排序和四层轮询，旧错single8/multi8、旧对single8/multi8，每PDF最多一题。排除全部T034所在PDF、T030/T031开发PDF、T032开发8PDF及身份异常整PDF。有正常旧终答、有GT证据且标注页都在原QA页、至多8 QA页及布局缓存是入选条件。GT答案不参与选题。

这是一份历史分数富集的内部诊断，旧全量及其他历史暴露仍存在；它不是新数据泛化或全1091准确率样本。没有NA题；页标注齐全不保证全部语义证据完备。3题题干涉及全文范围，保留所有原QA页概览仍不能证明未供页中不存在其它对象。

32题oracle均实际查看源图，并由另一代理交叉审阅，未读取GT答案或旧预测。裁区按完整目标对象及相关干扰行列审核，结果期复核发现0071未满足局部完整性（见ANOMALIES）；转录不写派生计数、排序、计算或问句答案。原图已印的数值/说明可逐字保留。照片、曲线、地图、箭头等非文本内容不由代理改写成答案；C仍保留原图，它仅检验文字可表达证据上限。源类别事前固定为16题text_or_table、14题text_and_visual_geometry、2题photographic_objects。

0653源文与题目预设的博士项目范围冲突、0476菜单功能与steps措辞、0889最佳方法的比较范围均私下记录，不换题、不改GT。结果应保留这些边界，不能用已知歧义事后移除不利样本。

## 预检与执行完整性

[独立预检](/home/yzx/doct/mpdoc-lab/research/results/T035/preflight_review.json)在0次生成/评分时PASS：32/32 source交叉审阅哈希、108张A原图与历史QA wire逐字节一致；A/C字节与B/D概览一致；182张局部图独立300DPI重渲染逐像素相同且无拉伸；398张唯一PNG实际processor grid均在预算；128个请求private canary及32个D重选canary不受GT/oracle/历史分数变更影响。17份源码和114份资源冻结一致。38项CPU机制/公平性/恢复/门槛测试通过。

技术smoke为固定首题四臂，正常输出直接计入正式分母，不另选优。全部128条生成完成、GPU服务释放后才开始standing gpt-6-luna统一判分；原evaluator、512输出、temperature0、include NA、SDK重试0、HTTP最长600秒及绝对截止保持。精确同题同预测可共享裁判，未知usage/标签不补0，有效标签不重判。

## RESULTS

数据源为[analysis.json](/home/yzx/doct/mpdoc-lab/research/results/T035/analysis.json)、[逐题配对表](/home/yzx/doct/mpdoc-lab/research/results/T035/paired.csv)及128条`judgments.jsonl`；复算命令见“可复算交付”。主要对照B−A；C−A、D−A分别为文字诊断和自动原型对照，不挑最高oracle作为确认结果。

| 臂 | 全32题正确 | 16旧错本轮正确 | 16旧对保留 | 旧对相对A新增损失 | 旧错相对同期A救回 | 源图认证读取修复 |
|---|---:|---:|---:|---:|---:|---:|
| A 原图 | 16 | 2 | 14 | 0 | — | — |
| B 人工定位局部图 | 15 | 3 | 12 | 3 | 2（2PDF） | 1（0141） |
| C 源转录 | 17 | 3 | 14 | 0 | 3（3PDF） | 1（0141） |
| D 自动证据 | 16 | 3 | 13 | 1 | 2（2PDF） | 1（0106） |

| 配对 | 胜/负/平 | 净正确数 | 差值 | 物理PDF簇95%区间 |
|---|---:|---:|---:|---:|
| B−A（主） | 3/4/25 | −1 | −3.125pp | [−18.75,+12.50]pp |
| C−A | 3/2/27 | +1 | +3.125pp | [−9.375,+15.625]pp |
| D−A | 2/2/28 | 0 | 0pp | [−12.50,+12.50]pp |

32份不同物理PDF，bootstrap10000次/seed20261025；题级exact McNemar参考p均1.0。区间与检验仅作此小份、历史分数富集样本的描述，不估计总体收益。A本轮也丢了2道旧对，说明历史正确并非本轮保证；C旧对保护与同期A相同，但仍超过预登记历史损失上限，不能事后放宽。

[全部16个差分的源图/trace复核](/home/yzx/doct/mpdoc-lab/research/results/T035/source_review.json)覆盖11题，代理只作机制归因，不替代standing裁判或独立人工评估：

- 0141：A答复漏列/漏计p14的Radley Horton–Columbia University一行，B/C均保留该行并补回完整三人枚举，两次执行正常；B/C各认证1项、同1PDF。
- 0628：C/D输出2得分，但A循环到8192长度上限而无终答，属于执行完成恢复，不能认证干净的读取修复。原0分保留，没有重试。
- 0476：B把steps解释为USB菜单功能，0653的C按coursework范围排除PhD，均受事前记录的题意/源文冲突影响，不认证读取修复。
- 0889：A虽获分但trace错认图例；B/C/D采用panel(c)的confidence-loss比较，与三图六方法的总体比较范围不同。总分翻转不能直接当作视觉读取变差；不改分。
- 0435：C把`%matplotlib inline`也计作import，属于语义分类/计数回退。D0106则把完整照片中的高脚杯从5改为7，原图支持，认证一次视觉枚举修复；不能由此隔离像素、选区与其余呈现因素。
- 0194：D的4个detail均落在p23的old gate area文本，未选p4门楼照片；p4概览仍在，trace也看到了照片，最终因为身份未明而输出0。0744与0071的B损失分别涉及完整证据下的关系倒置和截短局部图，不能统一归为“看不清”。

B/C的数值门分别失败；来源机制门各1修复/1PDF，也低于4修复/3PDF。C的+1总分中包含一次A执行失败恢复和一次范围冲突；历史旧对损失2道，与同期A为同两题，相对A新增损失0道。C−A的两负0889/0435均在旧错分层。双方正常终答的31题上C−A净0，全32题的净+1恰来自0628终答完成恢复；D在同31题净−1。C没有过预登记门，不能成为训练依据。D未实现B的2个原始救回，C的3个原始救回中仅共享0628这个执行混杂项；它的真实照片修复没有形成净增。最终决策为`stop_this_direction_change_direction`。

### 实际成本与结算

| 臂 | 物理QA | 输入token | 输出token | 合计token |
|---|---:|---:|---:|---:|
| A | 32 | 221792 | 12381 | 234173 |
| B | 32 | 186217 | 4710 | 190927 |
| C | 32 | 238199 | 3608 | 241807 |
| D | 32 | 234731 | 3960 | 238691 |
| 总计 | 128 | 880939 | 24659 | 905598 |

没有旧尝试或QA重发；127条正常终答，1条A0628执行失败按固定规则计0。65次物理裁判全部成功，用量输入8935/输出1646/合计10581token；同题相同预测共享裁判，执行失败不调用裁判，128个逻辑标签有效、0未决、0未知usage。自有GPU0共1次会话，1111.1759895379655秒，服务/进程/8035均释放；生成128≤128正式/144累计、裁判65≤160、GPU≤4h和一天截止全部守约。CPU注释/复核时间未单独精确计量，不宣称端到端加速或实际算力相等。

预设门槛：B/C各自在16旧错中相对同期仍错的A至少救回4题、跨至少3PDF；16旧对相对历史损失至多1、相对A新增损失至多1；全32题对A净增>0、完整预算守约；原图机制复核至少4项真实读取修复，非格式、答案泄漏或改问题范围。任一数值通过但来源未核实只标待审，不能宣称可训练。通过仅获讨论后续独立研究资格，两组未过即停止本读取路线。

## DEVIATIONS

初次恢复原QA wire时修正紧凑JSON哈希验证接口；选择算法函数AST及32身份不变，发生在0次模型/裁判调用。原源码与收据保存在`data_pre_materialize_interface_fix.py`和`data_materialize_interface_fix.json`。oracle交叉审阅在首次调用前修正了0628原PDF文本错置的panel分组、0653/0766局部框边缘和0089源词遗漏；没有按模型结果改输入。

## ANOMALIES

0889的PDF渲染提示一个MuPDF color-space警告，原始QA图、实际B/D局部图由两位代理目视核对，相关三panel、曲线颜色、图例和colorbar保持；未对该题特殊替换渲染算法，不能据此宣称该PDF全部资源无渲染问题。结果期发现以下局限，均保持原输入、分母和标签，不修复重跑：

- B0071的p19局部图bbox为y=0..0.25，Algorithm2只到`total_tokens ← 0`，后续循环、return/end未进detail。完整源页仍在概览，但这道题的detail没有达到设计要求，属于冻结前完整性审核漏检。B据此称Tree Traversal为16行、另一算法13行；不能将该损失解释为完整理想oracle的失败。精确像素重渲染预检只能验证按框渲染正确，不能替代框内语义完整性。
- A0628唯一length8192、无完整终答，零分保留，C/D对应收益从真实读取机制认证中排除；其它127终答正常。
- B/D受300DPI原生局部尺寸约束，部分多页题未用满视觉cap。C不能把照片/几何全部转成文字；3道全文范围题不能由供页保证全文穷尽。这些限制阻止将负结果外推为“所有高质量读取方法均无潜力”。

## 可复算交付

[预登记](/home/yzx/doct/mpdoc-lab/research/protocols/T035_reading_upper_bound.md) · [代码说明](/home/yzx/doct/mpdoc-lab/src/t035/README.md) · [选择](/home/yzx/doct/mpdoc-lab/research/results/T035/selection.json) · [输入与预算](/home/yzx/doct/mpdoc-lab/research/results/T035/input_fairness.json)。大图、压缩HTTP wire、trace和服务log位于`/home/yzx/doct/artifacts/T035`；小型逐样本结果保存在仓库。旧159项科学资产逐字节保护，未覆盖旧661分或T034负结果。独立终审重算配对统计、门槛、实际请求/图像/共同预算及成本，全部PASS；源机制复核前后固定标签及数值统计不变。首次分析和初审保存在`audit_scripts/*before_source_review.json`，冻结科学源码没有变更。

[独立终审](/home/yzx/doct/mpdoc-lab/research/results/T035/independent_review.json) · [停止与结算](/home/yzx/doct/mpdoc-lab/research/results/T035/completion.json) · [交付清单](/home/yzx/doct/mpdoc-lab/research/results/T035/artifact_manifest.json)

```bash
/home/yzx/doct/artifacts/envs/mpdoc/bin/python -m src.t035.analysis --mechanism-review research/results/T035/source_review.json --overwrite
/home/yzx/doct/artifacts/envs/mpdoc/bin/python research/results/T035/audit_scripts/independent_final.py --overwrite
/home/yzx/doct/artifacts/envs/mpdoc/bin/python -m src.t035.runner check
/home/yzx/doct/artifacts/envs/mpdoc/bin/python -m src.t035.grade check
/home/yzx/doct/artifacts/envs/mpdoc/bin/python -m src.t035.runtime status
```

## OWN ANALYSIS

本轮已足以作投资决策：B/C都没有达到事前最低真实修复量及保护要求，自动D也没有净收益。现有证据不支持投入训练、扩量或继续修少数错题，按用户授权关闭本版读取路线，将后续研究转向其它机制。0071的局部完整性缺陷必须披露，但即便不据其损失推断，现有B真实修复仅1题、C数值与机制门也失败；不以这个缺陷为理由追加一轮修题。

这个结论是有预算边界的停止决策，不是证明读取问题不存在，也不是找到新SOTA。下一方向需要重新提出独立机制和低成本否证门，不能沿用此32题选例调方法；本轮没有启动下一项实验。

## QUESTIONS

无，按用户授权完成固定计划。
