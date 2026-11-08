# T057 — 继承作者AgenticOCR训练权重的本地受控比较

2026-11-08，用户授权：“去做一下”。先落实上轮建议的首选，不同时启动InSight-doc或DocAtlas。
本轮检验作者已训练视觉提取器在固定9B回答器上的实用价值，不预先宣称新模块、原论文复现或SOTA。

## 固定问题与页池

使用T054现成去标签公开投影，对应T045既有6接口/160正式开发题。
排序键SHA256('T057/cohort/v1:' + sample_id)，接口取不同PDF前2；正式排除全部6接口对应PDF，
取不同PDF前24。全部MMLongBench已历史曝光，不称独立确认。
不按旧预测、正确率、题型、答案或evidence_pages选择；缺资源保留队列并报告技术问题，不换题。
准备时首个schema探测误打印过T045首条接口input的旧标签字段，披露此暴露；随后使用现成公开投影，
固定ID排序和页池均不使用该字段。truth机械投影到private目录，只有独立CPU判分读取。

A/B共享原T053全PDF原始ColQwen MaxSim fixed_ranked_pages的前5页，少于5取全；
核对doc/question/PDF SHA，不使用标注证据页，不增加邻页。150dpi原图保留供真实裁图。
这只隔离同页池下证据提取的作用，不覆盖作者Qwen3-VL reranker/top30/邻页扩展的完整系统。

## 三臂与方法来源

| 臂 | 方法 | 解释范围 |
|---|---|---|
| A | 固定top5原页＋完整既有MinerU页文字，原9B一次读取 | 同页池强读取对照，旧解析生产成本未知 |
| B | 同top5，经作者训练后4B AgenticOCR＋真实MinerU2.5动态工具，原9B一次读取 | 主要比较B−A，额外模型/识别成本单列 |
| L | 已审查DocLens完整导航/元素定位/8答案采样/裁决，原9B | 同期强方法对照，页池和计算量不同，不能当等预算因果消融 |

AgenticOCR官方只读克隆：`/home/yzx/doct/artifacts/AgenticOCR-T057`，
commit `15703444c9eadfd24ca268d57a04af7d179ec7e9`。
作者模型`zr-wang/AgenticOCR-4B` revision `0f747ab80ac39fb0caed02247ee609877cf949a8`；
真实OCR模型`OpenDataLab/MinerU2.5-2509-1.2B` revision `1aa090b41282e64fadd79c10572221f91ec21924`。
模型文件对官方LFS SHA/完整配置验证；不能用原始9B模拟训练后提取器，也不能用旧页OCR代替动态裁图识别。

B保留官方SYSTEM_PROMPT、图像压缩/坐标回映、10轮工具循环、temperature1及模型原chat template，
4B输出上限8192。合法空列表保留原至少三次语义尝试；无隐藏HTTP重试，未知结果立即停止。
工具保留crop/rotate、region的layout＋逐元素recognition，以及text/table/equation的content_extract。
最终Evidence+OCR沿用官方分组/裁片生成：有证据页的低分辨率原页、512²上限裁片、
最终bbox的真实OCR（原15%白边）和模型comments；不按真值挑region或补源认证内容。
丢弃空证据页、格式/轮数失败、重试和所有真实调用均保留；不因其不利而静默回退全页。
作者模板里的默认MinerU路径/URL显式绑定自有服务，禁止隐藏外部调用。

A/B使用相同问题与终答提示、原始9B BF16，temperature0.1/top_p0.001/repetition1.05/
thinking=false/n1/max_output4096，固定同题seed；终答沿用既有extract_final。
L保留既有DocLens适配的8/8、temperature0.7、max_output16384与工具/提示，
只替换持久化传输、服务地址、固定seed，HTTP/预算异常穿透上游重试。
额外提取模型、上下文内容和token数不同，绝不写成等token/等计算收益。

## 资源、技术门与持久化

默认只用GPU0，不停止任何他人进程；服务启动前和权重验证后核对实际余量。
第一阶段同卡4B（64k/32图/单序列/显存0.36）＋MinerU（16k/2序列/0.16），总0.52及至少4GiB余量。
关闭并核实前两服务释放后，第二阶段加载同原9B：131072上下文、256图、8序列、batch2048、
显存0.54、cache0、eager；该容量配置继承T051已跑设置，较T056的64k/32图不同。
仅在内存实际可行时启动；不为抢卡移动他人进程。权重prefetch加载，有限owner自动退出。
服务及Python/client版本差异、包括官方MinerU no-repeat处理器的兼容性均记录，不静默删掉算法参数。

先2接口的真实提取全链路：须终止为可解析证据列表或合法空列表，且整体至少有一次真实MinerU工具调用；
不看答案正确率选版本。接口失败保留本版并停止正式提取，不按效果修提示。
通过后完成全部24正式提取，再关闭4B/MinerU并启动9B；先接口A/B/L，至少5/6合法终答才进正式读取。
正式全部完成后再判分，接口分数不作进入正式的门槛。

首次请求前冻结问题/页/源码/模型身份/配置和预算；模型生成的后续工具请求、裁片及reader输入逐步存SHA，
不能提前冒称所有未来payload均已存在。首个QA前冻结算法和源输入，随后每阶段输入另封存。
每个物理HTTP先journal start并保存gzip请求，后保存完整响应、end、usage、phase/role、图片及时间；
HTTP未知或未结start不填0、不盲重发。合法空输出的已登记语义采样与传输重试分开统计。
后台执行、逐题落盘；全研究从准备起8小时，首服务起各阶段最多4小时且不超过研究绝对截止。
每题提取/工具合计最多1000物理HTTP，全生成上限16000，standing judge上限200。
硬预算停止保留未运行状态，不给其余题写0；单题已知方法/格式/容量失败保留并按原规则处理。

## 判分、解释与下一阶段

未修改`evaluation/evaluate_responses.py`，standing gpt-6-luna、512输出、temperature0、
显式add_notanswerable=True；同题同答案可精确复用。研究代理不作为准确率裁判。
报告24题固定分母、按PDF配对区间、全部胜负、执行失败/未知、真实模型候选/调用/token/图像暴露、
MinerU内部物理请求、源准备及服务墙钟。旧OCR准备成本与代理tokens未知则明确未知，不计0。

先完成基线比较，再做全部B−A分歧源复核。B−A净增至少2题仅作为进一步投入信号，非显著性或SOTA标准。
若未见收益，不将作者整体方法或视觉提取学习判为无效；列明同9B/固定top5/版本等适配限制。
本轮没有训练新模块；表格上下文改进须先有可重复源证据，再独立冻结普通扩框、完整表格、
同监督普通微调等强对照和外部PDF隔离数据，不能在本24题上调到涨分。
