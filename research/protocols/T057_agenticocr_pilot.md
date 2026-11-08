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
原页给回答器时A/B使用同一官方最大像素面积1024²/BICUBIC/PNG编码；
准备阶段另存的最长边1024缩图仅供检查，不拿较小缩图削弱A。原150dpi像素保留供工具裁图。
准备文件名为pN.png，官方RAG的page_N正则不会识别，均落到同一排序后备值；
因此A/B均保留MaxSim检索顺序，不声称按物理页号重排。实际物理页号另存并逐请求核对。

## 三臂与方法来源

| 臂 | 方法 | 解释范围 |
|---|---|---|
| A | 固定top5原页＋完整原生PDF文字及既有MinerU页文字，原9B一次读取 | 同页池强读取对照，旧解析生产成本未知 |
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
第一阶段同卡4B（64k/32图/单序列/显存0.42）＋MinerU（16k/2序列/0.14），总0.56及至少4GiB余量。
关闭并核实前两服务释放后，第二阶段加载同原9B：131072上下文、256图、8序列、batch2048、
显存0.54、cache0、eager；该容量配置继承T051已跑设置，较T056的64k/32图不同。
仅在内存实际可行时启动；不为抢卡移动他人进程。权重prefetch加载，有限owner自动退出。
服务及Python/client版本差异、包括官方MinerU no-repeat处理器的兼容性均记录，不静默删掉算法参数。

先2接口的真实提取全链路：须终止为可解析证据列表或合法空列表，且整体至少有一次真实MinerU工具调用；
接口的无JSON/解析耗尽默认空列表须单独记录且不得通过技术门；正式仍保留作者原解析回退，不把它称确认无证据。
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
具体地，单题提取阶段收到的已知HTTP400/容量或1000调用帽失败终止该题B方法，
保留已完成页、未运行页及全部账本，B最终记已知执行失败0，不伪造空证据或无成本回退；A/L继续。
结果中unrun_pages是兼容字段，表示尚未完成的页；另列attempted_failed_pages与never_started_pages区分实际派发。
全局预算、429/5xx、传输未知、usage未知均停止整体，不把未知或其余未运行题转成0。
这项无HTTP故障重发政策与作者默认重试不同，须在结果中单列，不外推作者原系统成败。

## 判分、解释与下一阶段

未修改`evaluation/evaluate_responses.py`，standing gpt-6-luna、512输出、temperature0、
显式add_notanswerable=True；同题同答案可精确复用。研究代理不作为准确率裁判。
报告24题固定分母、按PDF配对区间、全部胜负、执行失败/未知、真实模型候选/调用/token/图像暴露、
MinerU内部物理请求、源准备及服务墙钟。旧OCR准备成本与代理tokens未知则明确未知，不计0。

先完成基线比较，再做全部B−A分歧源复核。B−A净增至少2题仅作为进一步投入信号，非显著性或SOTA标准。
若未见收益，不将作者整体方法或视觉提取学习判为无效；列明同9B/固定top5/版本等适配限制。
本轮没有训练新模块；表格上下文改进须先有可重复源证据，再独立冻结普通扩框、完整表格、
同监督普通微调等强对照和外部PDF隔离数据，不能在本24题上调到涨分。

首QA前资源核算补记：4B为36层/8KV头/head128的dense模型，64k BF16纯KV约9GiB，
加实测8.266GiB权重后原0.36预算几乎无视觉/框架余量；CPU核算后改为0.42，MinerU改0.14。
保留64k方法容量，总预算0.56按当前GPU余量仍满足4GiB保护；该核算不是GPU启动成功的保证。
截至补记时0GPU模型启动、0生成/裁判，不改变算法、样本、输入或输出上限。

## 2026-11-08 首轮零问题启动恢复

首轮两个API/引擎已启动，MinerU在FlashInfer sampling JIT中因继承的
CUDA_HOME=/usr/local/cuda:/usr/local/cuda错误列表找不到nvcc，未到ready。
4B已装载权重但被总控及时停止；两服务released=true，13个登记子进程均退出，
0接口/正式请求、0预测、0裁判；本次环境故障不记方法失败或准确率0。
原plan、源快照、日志、owner与启动费用全部保留在startup_attempts/attempt0及对应ART目录，
archive.json记录原路径到存档路径的逐字节SHA映射。

登记一次明确的环境恢复，先在实验自有workspace执行真实sampling JIT编译/加载预检，
CUDA_VISIBLE_DEVICES为空、显式sm89；通过才可第二次服务启动。
child仅指定完整CUDA12.9工具链（当前torch为cu130，二者非完全同版，实际编译验证仍必要），
FlashInfer workspace在T057自有目录，保留原FlashInfer sampler和作者no-repeat处理器，
不删除或修改共享缓存、系统CUDA链接或他人环境。
服务源码只增加显式child环境与原阶段绝对截止约束；分析新增首轮失败启动成本并集核算。
问题、页、权重、模型/采样参数、.42/.14显存和调用预算保持不变。
保留原8h研究绝对期限，并将X/MinerU阶段截止固定为首轮首owner起4h，恢复不重置该期限；
恢复的单次启动等待仍最多3600s，并受原阶段与研究截止共同限制。
新plan只更新已披露环境/成本实现的源码SHA和恢复记录，首个科学请求前另行独审与推送。

## 2026-11-08 第二轮零问题profile恢复

环境恢复轮越过原sampling JIT故障，MinerU在KV分配前报告available=-8.4GiB并停止。
两服务released=true，10个登记子进程退出；仍0科学/裁判请求，无方法得分。
该轮plan5899047b及53份原件/source snapshot、费用保存在startup_attempts/attempt1。
源码核查表明当前vLLM使用整卡free-memory变化统计本服务non-KV成本，且假设其它进程占用不变；
同时加载的4B可污染该统计，但日志不足以定量分解-8.4GiB的全部来源。
另外未指定video上限时默认999，原MinerU实际预热1个14336-token video；本工作全部为PDF静态页图。

登记本次一次受限profile恢复：先MinerU完成profile/ready，再启动4B并等ready，之后原提取/阅读流程不变。
三个服务均显式video:0；原image上限32/1/256、图像处理像素、图像真实payload、完整MM image profiling、
context长度、权重、temperature、.42/.14/.54及调用预算全部保持。
不通过跳过MM profiling或降低图像分辨率取得启动成功，也不事前保证单独启动必定可行。
原环境修复及已通过编译模块继续使用，两次启动失败均单列成本并参与同卡墙钟并集。
原研究03:32:50及提取阶段00:20:36绝对截止不重置；此时仍无科学请求，首调用前重新冻结与独审。
