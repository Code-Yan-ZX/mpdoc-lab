# T040 — 来源绑定的可执行回答：真实计算题三臂小试

本协议沿用户2026-10-26授权“那再想想新的 idea 吧，换个更有希望的方向。可以直接进行实验”
制定，首次T040模型调用前提交。研究从选页转到给定相同页面后的回答生成，直接测自然QA。
T039的P=3停止结论保留。不给任何新方向高概率SOTA承诺。

## 研究假设与边界

假设：把回答写成只能引用实际原文数字的受限程序，并机械检查可证明的量纲与执行，
能否超越同源、同调用上限的普通程序推理。主比较C−B，A为直接回答参考。
原文中有一个数不证明它属于正确实体、年份、行列或口径；本实现不声称机器证明语义
适用性。来源单位缺失时记unknown，不能用模型自报单位冒充已核验来源。

与T034已有的操作数/单位/引文/条件抽取不同之处只在精确native span绑定和确定性受限
执行；T035的原文提示也不是新贡献。PoT、GBFR等已有很近前作，因此本轮仅验证机制包
是否值得继续，不能把“生成代码”“有出处”称为新算法。纯算术不是已认证主瓶颈。
T029题面狭义计算命中96题/47文档ID；已知旧错误多数涉及错行、分母、条件与范围，
不能把旧错误数当可修复数。本轮不按旧预测或正确率挑题。

## 固定样本与页面

使用既有MMLongBench原1091题，均已参与历史开发；不称独立确认，不读T037封存标签。
只按原题面用re.I匹配下式，保留所有语义噪声，不手工补删题型：

```
\b(?:difference|how (?:much|many) (?:more|less|fewer)|increase(?:d)? by|decrease(?:d)? by|ratio|sum of|combined (?:total|number)|average|percentage (?:point|change)|growth rate)\b
```

匹配96题。按sha256(('T040-v1'+physical_pdf_sha256+question).encode('utf8'))升序，
平分按原sample_id；优先每个物理PDF一题。前4个不同PDF为dev，后2个为interface，
后32个为formal。若物理去重后不足38PDF，必须在打开所选标签前披露；各split必须PDF
互斥，不根据GT、题目难易、证据或源可用性替题。题面筛选和顺序先封存，再适配完整GT。

每题页面复用T029 r1/s1c0p0已冻结pages_for_qa，按历史顺序取前8个不同且合法的物理页，
展示按物理页升序。页数截断全部披露。这不是T029复现，不和历史661作新成绩比较。
无合法旧页时仅用全PDF native BM25(top8, k1=1.5,b=.75,T039固定分词)回退；不用GT页
或答案选页。无法准备保留原分母并报告准备失败，不补挑旧错题。

三臂得到相同150dpi RGB原页、同一份native span/数字token索引与相同物理顺序；
不接收GT、旧预测、评分、研究组名或源审证书。数字ID、raw、精确位置、规范Decimal值
和可机械核验的原文单位/scale公开给所有臂。索引不修改PDF原文，不推断未显示数字。
原图中的数若无法在native索引绑定，C不能伪造来源；允许明确拒答或接受执行失败。

公共源文字上限49152 tokens，视觉上限65536，最多8图。用本地固定tokenizer与processor
实测，加上提示和8192输出后总计不得超过131072。若公共串行化超限，按页轮转的完整
span块固定截断，所有臂同样截断并保存清单，不按相关性/答案挑片段，不替题。

## 三臂与执行

- A：相同原图与native索引直接回答，正常终答用唯一非空answer/not_answerable标签。
- B：普通PoT，输出相同受限JSON AST，但操作数可以是字面Decimal；可自报单位，
  可使用公开数字ID库存中的任何信息。执行器不信任模型自报的final_answer。
- C：来源绑定PoT，AST数值叶只能引用公开数字token ID；禁止自由数值常量。
  百分比等算子的常量属于确定算子定义。来源已核验单位与scale可参与机械类型检查，
  unknown不冒充证明。与B使用同一算术、格式化和量纲语义。

共同算子为有限的return/add/sub/mul/div/sum/mean/min/max/ratio_percent/percent_change/count。
允许return(x)，不强迫把直接读取误分题改成多步运算。Decimal长度、指数、AST深度和
节点数有固定上限。不得eval或执行任意Python，不访问网络/文件，不因执行失败追加模型
调用。显式not_answerable交原裁判；不合法程序与传输/格式失败按执行失败另列0，不能
算真实修复。具体语法、百分比及单位转换在首次调用前由program.py/tests与提示SHA锁定。

三臂均Qwen3.5-9B、served name docmemo-model，temperature=.1、top_p=.001，
seed=40001，enable_thinking=false，每题每臂一次调用、max_tokens=8192。
调用上限与输入上限匹配，实际tokens和延迟单列；不称实际FLOPs精确相等。

## 运行、接口与资源

stage开始时间在study_start.json一次记录，绝对截止开始后8小时（含准备、查新、判分
和复核；本轮先前查新另外披露起点无法精确恢复的成本）。最多一张GPU，默认GPU1，
本研究加载、空闲、推断合计占用不超过14400秒，预留60秒退出。新端口8041，新目录、
新账本，不复用或重置T039成本；不停止别人进程。启动前查显存，运行保留4096MiB。
服务参数max_model_len131072, utilization.55,max_num_seqs1,max_num_batched_tokens2048,
image8,mm_processor_cache_gb.25,enforce_eager。本地模型/处理器/源码/协议/输入SHA预先冻结。

先运行2个interface题三臂共6logical。仅已知、durable结清的纯技术失败可额外重试
至多2次，interface物理最多8。未知HTTP状态禁止重发。6个正常格式及6个有效站立裁判
输出后才dev；接口准确率不得用于调提示、算子或选样。

dev4题/12调用用于记录真实格式/执行/时长；不按准确率选版本，不调提示。
之后正式固定32题/96调用，均每个physical payload只尝试一次，并发1，300秒或剩余资源
上限。全研究生成硬上限116（8interface+12dev+96formal）。开始POST前持久化journal，
原始wire先存后解析，未知请求状态禁止重发。预算或接口无法完成时报告incomplete，
不以删题或重跑改善结果。reader和program源码在第一次调用后保持冻结。

## 判分与一次性继续门

沿未修改evaluation/evaluate_responses.py，显式--model gpt-6-luna --add_notanswerable，
max_tokens512,temperature0,SDK max_retries0。完整native GT保留；字符串不改，支持的
数字或非空平面列表整段JSON序列化，不取容易组件，原生0不作falsey丢弃。
最多114物理裁判调用（6interface+12dev+96formal），相同物理结果+完整GT才可复用。
原始wire/finish_reason先存。无效JSON、length、网络错误或evaluator吞异常的0都不是
有效错误标签，缺失判分则停止效能结论。代理只审来源和执行，不能替代QA裁判。

主统计固定32正式题，报告A/B/C正确数、C−B及C−A的胜/负/净差和正常完成率。
继续必须同时满足：C−B净增至少3题、损失B原正确至多1题；C不少于A且损失A原正确
至多1题；至少3道A/B/C均正常、原B错C对的自然题经双人原页复核，确认存在操作数
复制/可证明的单位转换/执行错误修复。仅B接口失败而C成功不算机制修复；C正确但源
绑定语义不明或GT争议保留unknown。主数值门失败可立即停止，不为了凑机制改程序。

通过只允许READER_EXECUTION_PILOT_PASS，仍是已开发题内部小试；后续必须独立文档
确认并比较同源普通SQL/PoT等强前作。没过则关闭这版配方，不增加v2，不宣传SOTA。
原始题/GT/源文字/图片/请求响应均留artifacts/T040，仓库只保存代码、匿名逐题结果、
哈希和聚合。最终记录全部调用/成本、偏离、旧基线及T039资产保护和独立复核。
