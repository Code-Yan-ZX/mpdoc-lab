# T024：缓存候选与官方在线候选的配对归因小试

2026-10-22 用户授权：固定摘要、选页/QA实现及预算，只换缓存候选与官方在线候选，完整选页→QA，原gpt-6-luna评；固定基线不重跑，本轮不试新方法。

样本沿用T023在评分前按元数据冻结的80题/80文档，成员、顺序与single35/multi25/NA20完全保留，不根据任何旧分数或候选差异重新挑题。两份已知PDF身份异常仍在原排除名单。固定摘要为原DocMemo预处理生成的本地页摘要；所有字符串、空值、标签不改。

处理仅为原问题的候选来源：cached使用现有GPU/bfloat16产生的ColQwen top30缓存；online使用官方SimpleDoc固定checkout的custom_generate_reply真实重新编码原问题、MaxSim评分与排序，采用T021官方SD基线已声明的CPU/float32适配及4线程（不是上游默认CUDA/bfloat16的逐字复刻）。不读取T021历史在线候选充当fresh检索。通过在原函数LLM调用前捕获候选，online阶段没有生成模型或裁判调用；保留候选rank、逐页score、源文件/embedding哈希及真实时间。

采取两阶段冻结：先固定80输入和在线检索源码/模型配置/页embedding资源，再真实执行80次在线候选生成；随后固定两套候选清单及全部下游源码，才开始真实选页和QA。每份新在线候选仅准备一次，随后作为实验输入交给共同legacy流程，不把预先记录到文件后的读取时间冒充原在线检索时间。历史缓存预处理成本未知，单列新的CPU检索、加载、查询编码、评分和缓存lookup测量。大权重按stat inventory绑定且明确不声称新增字节级校验；80文档的页embedding内容哈希绑定。

两arm都是同一legacy SDP有效前缀（max_iter2，检索→QA），同Qwen3.5-9B、上下文131072、每请求输出16384、thinking关闭、同原提示与检索0.6/QA0.1采样、9页QA上限、150dpi、原method retry3上限、无SDK隐藏重试或响应缓存，实际wire种子均20261022+dataset_index。两arm都fresh执行，即使候选集合相同也保留配对；不得把两次fresh的随机输出差异解释成候选集合差异。排序元信息不同但集合相同会被原formatter数字页码排序消除，实际选页prompt应逐字一致。模型选中的QA页和生成document_summary允许作为自然中介变化。

预算固定80配对、至多960物理生成请求（2arm×80×2stage×3attempt）、至多160新裁判请求、最多同时1张GPU2、服务累计不超过3小时、在线CPU候选准备不超过2小时。smoke为前2个冻结样本加首个候选集合不同样本（若前2已含则不加），最多3配对，仅按候选元信息选择，未看QA/裁判。通过实际wire/候选接线核验后再resume完整80，smoke计入80。每次真实请求start/end账本，未知结果禁止静默重试，失败原样留分母，完成即释放自建GPU服务。

使用未改evaluation/evaluate_responses.py，仅对统一T021-v2终答调用gpt-6-luna，明确--model gpt-6-luna --add_notanswerable，temperature0/max512；严格同case/GT/终答和原裁判配置可复用T021-v2或T023有效raw。执行失败单列0而不伪造raw，未知判分保留边界。

主指标为全部80配对cached−online准确率差、精确双侧McNemar及按文档bootstrap20000（seed20261024）的95%区间。按same/different候选集合、same/different实际QA页、可答/NA/页数分层仅描述，不改主样本、不挑最高子组作确认。按冻结顺序检查前6个可答正确性分歧原PDF相关页、两候选、原摘要、导航、QA；不人工改判，不把标注页覆盖当作必要事实恢复。固定T021全量优势的解释比例不由80题小试直接计算；若区间跨0，保留未确认，不写“缓存无贡献”。任何增益最多支持此固定摘要/legacy/CPU在线定义下的资源来源效果，不等同于缓存机制创新或单独精度因素的效果。

全部新结果单存research/results/T024，保留T021固定18文件及T023已有资产哈希，不改旧生成/评分、不扩样、不尝试新方法。大wire/原PDF证据包留/home/yzx/doct/artifacts/T024，不提交数据集或私钥。
