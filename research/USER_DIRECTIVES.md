# User Directives (given directly to executor, not via task files)

## 2026-10-22：逐题比较固定130赢与94输的已有轨迹

用户原文：

> 那就按这个来，把130题本地赢和94题本地输的已有轨迹逐题对比，定位第一次分叉，统计主要收益和损失对应哪一步。这次先把优势来源查清楚，固定基线不重跑，先别继续试新方法。

执行：开展T025，固定T021-v2全224终态分歧及原gpt-6-luna标签，逐题对齐两侧trace、实际HTTP请求响应、摘要/候选/选页和原PDF事实。分别记录最早可观察分叉与胜负对应的事实/执行瓶颈，统计阶段赢/输/净差，包含执行失败、NA和来源未知；不将关联分解自动命名为组件因果贡献。所有新生成/裁判/GPU预算为0，旧任务专属资产hash保护，不重跑基线、不试新方法。协议见[T025](protocols/T025_discordant_trace_attribution.md)。结果：224题全部完成，130赢/94输成员、顺序及旧gpt-6-luna成绩不变；互斥路径净差为终答完成+17、选页+13、读事实+7、用事实−2、真NA范围0、unknown+1，合计36。23题解释边界保留，find0不证明缓存无作用；已核实官方SD复现摘要资源271页模板/12空，真实首导航117题暴露，并有0029/0943/0946等具体原文路径。8448主审断言、534逐字引用、251原图引用及独立长轨迹补审通过，2613旧文件全不变；0新增生成/裁判/GPU，未重跑基线、未试新方法。见[T025报告](reports/T025_report.md)与[逐题表](results/T025/case_paths.csv)。

## 2026-10-22：继续核查候选缓存来源，只交换候选进行配对验证

用户原文：

> 那继续查候选页缓存是不是优势来源。固定摘要、选页和QA代码及预算，只换缓存候选和官方在线检索候选，做小规模配对验证，用gpt-6-luna评。固定基线不重跑，先别试新方法。

执行：开展T024，沿用T023评分前冻结的80题/80文档及原顺序（single35/multi25/NA20），固定本地既有页摘要、legacy选页→QA前缀和原16k/9页/原采样/retry3/实际seed。先冻结官方在线CPUfloat32检索代码与输入，再真实重新生成候选，最后冻结两套候选并运行两个fresh控制条件；候选源是唯一干预。候选排序与LLM实际数字页顺序分开核查，短文档/同集合不删题。原gpt-6-luna裁判，旧T021/T023结果只读保护，在线检索实际CPU成本单列；不重跑全量固定基线、不生成摘要、不扩样或试新方法。协议见[T024](protocols/T024_candidate_source.md)。结果：80题完整配对完成，cached/online均49/80，4胜4负、差0pp、95%CI[−7.5,+7.5]pp、p1；未确认候选资源优势，不等于零贡献。正式docmemo环境新在线80/80复现T021首候选，55题同集合/25不同集合，实际同输入仍有终态波动。全部5个可答分歧原文复核；320生成、114新裁判支持118行、31旧raw复用、11执行失败0，全结清。15894审计/1654独立统计通过，380旧保护文件未变；GPU2累计2792.065秒已释放。初始错误环境80次CPU预检已归档排除并计成本，正式80次另列，实际160次281.680秒。未扩样、未试新方法、未重跑固定基线，见[T024报告](reports/T024_report.md)。

## 2026-10-22：先确认本地优势来源，只做既有摘要交换归因小试

用户原文：

> 什么意思 我们的本地的优势来自哪个方法呢 我写论文总要确定吧
>
> 那就先把优势来源查清楚。按你说的做摘要交换小试，候选页、代码和预算都固定，只换摘要，完整走选页和QA，用gpt-6-luna评。固定基线不重跑，先别继续尝试新方法。

执行：开展T023。对同一legacy有效检索→QA前缀固定候选与预算，原样交换已存在的DocMemo/官方SD页摘要；预冻80题80文档、single35/multi25/NA20，不依旧成绩选题。明确真实wire配对seed、16384输出上限、原retry3、9页上限；QA选页作为自然中介。gpt-6-luna原裁判，保护T021-v2和所有旧基线，不重跑全量、不生成摘要或尝试新方法。协议见[T023](protocols/T023_summary_source.md)。结果：T023全部完成，80题两arm均真实选页→QA；本地48/80、官方47/80，7胜6负、p1.00、95%CI[−7.5,+10.0]pp，未确认摘要资源带来稳定准确率优势；73题选页集合变化，不能当作全量3.30pp解释比例。原文六例复核完成，不人工改分。320生成/131新裁判、14旧raw复用、15执行失败0，全部结清；12855断言/独立统计通过，640wire恰等账本。GPU2累计2152.226秒已释放，固定18基线哈希未变；不扩样、不继续新方法。见[T023报告](reports/T023_report.md)。

## 2026-10-22：接续来源核查、72题诊断和创新方向小试

用户原文：

> 接续交接文档，先核查SDP的实际来源与实现差异，再完成已有72题诊断，选择一个创新方向做公平的小规模验证。固定基线不重跑。

执行：开展T022；固定T021-v2所有生成、评分和冻结资产，仅追加SDP来源证据、原72题原文/轨迹诊断，以及诊断后冻结的一个方向的开发与确认对照。遵守同证据/同预算、gpt-6-luna原裁判、保留NA及原正确题和实际成本；不重跑固定基线，不自动扩全量。协议见[ T022 ](protocols/T022_provenance_diagnostic_pilot.md)。

结果：T022完成来源与资源审计（55冻结文件对应用户公开旧项目，官方基版本未知、另一plus入口未执行）；完成原72题事实复核，成员/顺序/旧分数保留。候选原页先取事实对同页普通补读，12开发A4/B5，24个未见文档确认A7/B9、3胜1负、p=.625，未过预注册确认门，不扩1091；原正确9题退化A5/B3，新事实4开发例均A/B共享，不称独立机制/新颖性已成立。144生成、41实际新裁判、72判分全决，GPU2/8047会话514.114秒已释放，独立核验通过。PDF异常涉及旧19题、72内1题，旧资源/成绩不动，小试预先排除。报告见[T022_report.md](reports/T022_report.md)。

**Current judge policy (reaffirmed 2026-10-16): `gpt-6-luna`.** Older judge instructions
below are historical. Current reconciled findings: [experiment review](reports/EXPERIMENT_REVIEW.md).

| date | instruction (verbatim/paraphrase) | what was done |
|---|---|---|
| 2026-10-18 | 原文见 [T018_user.md](directives/T018_user.md)：确认legacy在统一gpt-6-luna下的优势，仅通过预定门后做最多两因素配对验证，本轮不开发新方法；裁判≤2600/实际生成≤400/单GPU≤6h/主动≤12h。 | T018完成：统一1091原身份/原提示，legacy对官方+4.31pp、文档聚类95%CI[1.82,6.84]，145/98、p=.00309；对DocMemo+1.28pp未确认。1条未决判分作0/1边界不改主门。20原PDF病例/320冻结输入核验完成；他人GPU占用下卸载吞吐不足，按预设预算预估取消4个未返smoke，正式归因未运行，不宣称因素无效。裁判2167、生成5（1容量+4取消）、自建GPU0服务15.28min已释放；旧数据/未提交文件保留，报告T018_report.md。 |
| 2026-10-17 | “请读取 GOAL_NEXT.md，创建.goal 并按文件要求自主执行到完成。” | T017完成真实smoke、边界与原240题A/B/C：gpt-6-luna 146/148/146正确；C−B −0.83pp，CI[−2.92,1.25]，p=.6875，质量门过但效果门未过，按预案不扩1091。真实legacy首轮保留；共有舍入修复只CPU重解析、无新增模型调用，全部版本保留。10题原PDF归因、720判分身份、1769原图、9轨迹归档+480journal恢复及独立终审通过，GPU服务已释放。报告T017_report.md；代码/结果按规范commit和push，实际远端发布证据见T017/completion_requirements.json。 |
| 2026-10-17 | “现在cli环境，我不太好复制这么长的 你写入到一个文件里面吧 ，我后面然他按这个文件执行” | 将下一轮 Goal 执行提示词保存为仓库根目录 `GOAL_NEXT.md`，包含已有结论、方法目标、公平实验、评审口径与交付标准；本次仅保存交接文件，不启动新实验。 |
| 2026-10-16 | “快速验证下下面这些思路 是否有效（就是如果不跑全量 也能分析出来，就可以，因为我们也还没有冻结算法），如果有效的，你就自动往那个方向去做。”；优先核对真实多轮、证据充分性和跨页补全，页内精读条件性推进。 | T016：审计R2全1091题日志及T015全240题轨迹，固定抽80题逐轮复评（96个新预测判分，无GPU）；确认旧max_iter=3仅一次QA、新查询未执行，本地DocMemo也非三次QA；补页有信号但操作覆盖独立优势未成立。新增完整周期执行器、查询／缺口反馈及可选全文摘要选页；仅无模型回归验证接线，未声称真实5/8轮收益。见T016_report.md。 |
| 2026-10-16 | “可以帮我思考一下。哪些有收益的可以包装成方法 成为我论文的一部分，然后在看看最近的顶会这方面的工作，想想我的创新点呢。” | 核查近期一手论文并写 RESEARCH_DIRECTION.md；结合 T014/T015 区分已验证收益与创新候选。T015 完成 240 题六臂判分及独立审计，效果／质量门未通过，未扩全量；不将次要臂最高分或较短离线前缀包装为已成立的方法／加速。 |
| 2026-10-16 | Requested experiments following the preceding analysis and innovation proposals; supplied a gpt-6-luna API credential and `https://llm-api.net/v1/chat/completions` endpoint (credential redacted). | Opened T014/T015 under research/protocols/T014_T015_protocol.md; credential stored outside git with mode 600; normalize SDK base URL to https://llm-api.net/v1; judge prompt unchanged. |
| 2026-10-16 | “现在我们这里做了很多实验，现在我也觉得裁判模型后续都是用gpt6-luna。然后我们早期跑了我以前做的simpledoc+ 我里面是改动了一些的。然后当时的4.1是比别的方法都好，然后我现在6模型评判 也做了很多消融，好像页面输入控制和重试 其实没有什么收益。然后我们还复现过simpledoc原生的，所以这里面目前有点乱 你需要整理清楚，然后push一个报告给我看，不用太长但是一定要把很多内容说清楚。” | Created concise EXPERIMENT_REVIEW.md and a local reproducible recount; clarified legacy/official identity and historical judges; corrected binary accuracy/paired statistics; flagged T012 image ordering and invalid T013 interventions; updated judge policy and report notices. No model/API calls or raw-result edits. |
| 2026-09-28 | Provided git identity `Code-Yan-ZX` and GitHub HTTPS token ("the one already recorded"); email `2425784791@qq.com` | configured git identity + `~/.git-credentials` (chmod 600, never committed) |
| 2026-09-28 | "下载 MMLongBench-Doc 和相关模型,从头重建基线" | started T001 baseline rebuild per then-current spec |
| 2026-09-28 | "评测直接用子agent就行了。删除这个说法" (judge via subagent, no DeepSeek key) | recorded in T001 spec; **later OVERRIDDEN by brain amendment + CLAUDE.md: judge is ALWAYS DeepSeek API, never a subagent** |
| 2026-09-28 | "模型权重去modelscope 下载会快一点,不用代理。然后我们肯定是要使用conda呢" | switched model downloads to ModelScope (aria2c multi-conn), recreated env as conda |
| 2026-09-29 | "我们路线换了 不用跑simpledoc的基线了。现在就需要你把模型下载好就行了" | stopped baseline preparation (chain script killed); superseded by `research/tasks/T001_AMENDMENT_brain.md` which keeps env/data/ColQwen/Qwen3-VL-8B, adds Qwen3.5-9B, drops SimpleDoc+32B steps |
| 2026-09-29 | "优先国内。国外网站就用代理呢" (domestic sources first; use the proxy for foreign sites) | ModelScope = direct (no proxy); foreign sites (HF, github, pypi) = go through `http://127.0.0.1:7890` from `/etc/environment`. Standing rule for all future downloads/clones. |
| 2026-10-05 | Supplied GPT-4.1 judge endpoint (llm-api.net relay + key) and asked to evaluate R1 with it, "我倒要看看他论文里面的数据能不能复现" | key stored at `$ARTIFACT_ROOT/secrets/gpt41_key` (never committed); `full_R1` re-evaluated with gpt-4.1 as a **secondary, paper-comparable number** (official judge remains DeepSeek per CLAUDE.md) |
| 2026-10-05 | "删除吧 省的污染了。然后评测协议得和官方一样" (delete the max-rounds-5 side experiment; evaluation protocol must match the official/paper one) | deleted `R1_rounds5_results.json` + related files (primary full_R1 results were never touched). **Standing directive: all reported numbers use the official protocol = `evaluation/evaluate_responses.py` with GPT-4.1 via the supplied relay** — matching the DocMemo paper's judge. ⚠️ conflicts with CLAUDE.md/"T001_AMENDMENT_brain.md" (judge = DeepSeek); user directive wins unless the brain amends. DeepSeek R1 eval (61.3%) retained in-repo as a labelled secondary. |
| 2026-10-05 | "后面还是用这个api 和apikey来进行评测。但是模型换成gpt-5.6-luna" (keep same relay endpoint+key for judging, switch model to gpt-5.6-luna) | judge model switched to **gpt-5.6-luna** (same relay/key); R1 re-evaluated under it for judge-consistent R1−R2 comparison; GPT-4.1 R1 eval (71.1%, paper-comparable) retained as the reproduction-checkpoint number |
| 2026-10-05 | Supplied new relay API key ("apikey换成这个"); "github这些外网失败后可以使用7890代理尝试一次,记录到长期记忆" | key rotated at `$ARTIFACT_ROOT/secrets/gpt41_key` (verified 200); network rule recorded to memory: foreign sites direct-first, retry ONCE via 7890 proxy on failure |
| 2026-10-07 | "今晚补跑一个。clone simpledoc官方的。看看他在这个模型里面表现是不是和DocMemo说的一样" | T003 opened: clone `ag2ai/SimpleDoc` @ `d31a960` (official, EMNLP 2025), run with Qwen3.5-9B (vLLM) on MMLongBench 1091; judge = GPT-4.1 (paper口径) — eval launch pending user OK on API cost |
| 2026-10-08 | "要不在用一张卡 并发开高一点呢" + "跑完及时把显卡释放掉呢" | official SimpleDoc parallelized as 3 data shards (GPU1/GPU2/CPU, zero code changes); auto-finalizer merges shards then kills vLLM and frees all GPUs on completion |
| 2026-10-10 | "请检查 T002/T003 的 GPT-4.1 评测为何把可答题的空答案判为正确"（确认案例：官方 SimpleDoc Bergen-Brochure 轮椅题，GT=ESCAPE BRYGGEN，predicted_answer=""，score=1）；若日志不足取 3 题×{正确/空/明显错误}共 9 次现场探针，原端点/模型/judge prompt、禁用缓存；保留原始结果，先不全量重评 | investigation in `research/results/judge_empty_probe/`（含 autogen 缓存取证 + 9 次现场探针，全部判分正常唯独空答案 3/3 判 1）；未改动任何已有 eval 结果，未全量重评 |
| 2026-10-10 | "修正报告的准确率计算：固定 1091 题分母，仅把'GT 可答、predicted_answer 为空且 score=1'的分数改为 0，不删除样本。列出每个系统修正前后的正确数、分母和准确率。三条 score=-1 单独说明处理口径。保留原始结果，无需再调用 API" | added `compute_corrected_accuracy.py` + `corrected_metrics.json` in `judge_empty_probe/`（纯本地重算，eval jsonl 未改动）；README 影响表重写（旧表分母 1086、Δ 方向错误，已注明）；修正前后数字：DocMemo 776→766/1091（71.1→70.2%）、SimpleDoc+ legacy 811→811/1091（74.3% 不变）、官方 SimpleDoc 775→761/1091（71.0→69.8%）；3 条 score=-1（判分输出 JSON 截断、PA 非空）按错误计且保留在分母内，口径不变；T003 报告与 T004 FINDINGS_CN 各加修正注记，原口径数字保留 |
| 2026-10-11 | 两个研究方向 + 一个诊断，直接交executor跑：(1) 对比式页面摘要——候选页摘要保留"这页与其他候选页的差异"（年份/主体/总额vs增量/表格等易混细节），相同token预算下比较普通短摘要 vs 保留差异摘要的选页与答题表现；(2) 按问题类型判断证据是否找齐（维护已确认证据+未检查候选，决定继续看哪页/何时停止；更有潜力但工作量大）；(3) 小诊断：固定QA原始页面，只交换/移除检索阶段生成的文档摘要，看答案是否被带偏。执行方式：实验跑完自动进DeepSeek评审，不用用户同意；评审模型 `deepseek-flash`（即 DeepSeek-V4.1-Flash，api.deepseek.com 实测可用，`DeepSeek-V4.1-Flash` 为无效名），并发开到最高（实测256并发零错误） | opened user-directed tasks T005 (对比式摘要), T006 (证据找齐 pilot), T007 (摘要交换诊断)；judge=deepseek-flash n_jobs=256；gpu/endpoint检查完毕；实验设计与结果见各 report |

### 2026-10-11 verbatim instruction（两个研究方向 + 诊断）

> 我想了两个研究方向，你帮我跑一下实验呢，跑完直接进评审，不用我同意，后续都自动进deepseek评审，并发开到最高。我们评审使用deepseek-flash,模型名就是这个，对应的模型是DeepSeek-V4.1-Flash。
>
> 第一个：让页面摘要保留"这页和其他候选页有什么不同"。……核心假设是：在相同 token 预算下，保留候选间差异，比普通短摘要更容易选对、选齐证据。最先做的实验很简单：固定模型、候选页和预算，比较"普通短摘要"和"保留关键差异的摘要"。如果后者能稳定减少年份、主体、表格之间的误选，就有值得继续研究的机制。
>
> 第二个：根据问题类型，判断证据是否已经找齐。……这个 idea 是：让系统维护已经确认的证据，以及尚未检查、可能改变答案的候选，据此决定下一步看哪页、什么时候停止。它更有研究潜力，但需要对象清单、覆盖范围等额外标注，工作量也更大。
>
> 另外，有一个适合先做的小诊断：固定输入的原始页面，只交换或移除检索阶段生成的文档摘要。看答案是否因此改变。这能检查摘要中的错误描述是否直接带偏了回答。
| 2026-10-11 | "为什么这个跑这么慢啊 三张卡能一晚上跑完么。感觉并发可以特别特别高了 这么多显存，然后跑完记得把模型停掉 避免占用。" | T005 pipeline 从串行改为 3 分片并行（同一 vLLM server 自动 batch）；T007 worker 12→24；新增 scripts/free_gpus_watchdog.sh：T005/T006/T007 全部完成并评审后自动 kill 所有 vLLM session 释放 3 张卡 |
| 2026-10-12 | "复现 MoLoRAG (github.com/WxxShirley/MoLoRAG) 在我们 simpledoc+ 的同配置，全量 MMLongBench-doc。以后裁判模型使用 gpt-6-luna。可以三卡一起跑，跑完记得释放显卡。先做评判模型的校验，没问题就开始复现" | opened user-directed task **T008**: MoLoRAG 官方代码的三种检索（base/M3DocRAG、MoLoRAG beamsearch、MoLoRAG* beamsearch_LoRA）+ 我们的 Qwen3.5-9B backbone + 我们 1091 题 samples.json；**裁判从此换为 `gpt-6-luna`（同一 llm-api.net relay + gpt41_key）**，先用 9 探针 + 旧结果重评一致性做校验；三卡并行，新增 GPU 自动释放 watchdog；跑完 T008 后统一释放显卡 |
| 2026-10-12 | "用gpt-6-luna测一下legacy simpledoc+" | T002 R2（legacy SimpleDoc+）全量重评：**63.43%**（1091 行，answerable 65.53 / NA 56.15，0 解析失败）；与 gpt-5.6-luna 判分一致率 97.2%；结果 `research/results/T002/full_R2_eval_gpt6luna.jsonl` |
| 2026-10-12 | "在复现一下DocLens。和我们本地的simpledoc+ 保持一致。" | opened user-directed task **T009**: 复现 DocLens（ACL 2026, arXiv 2511.11552, Google Cloud AI Research；**无官方代码**，按论文 Appendix A/C 重新实现）：Lens 模块（Page Navigator 全页 T_e=8 采样 τ=0.7 + Element Localizer 版面检测裁剪）+ Reasoning 模块（Answer Sampler T_a=8 采样 + Adjudicator 裁决）；backbone = Qwen3.5-9B（vLLM）、1091 题 samples.json、dpi=144 页图，与 SimpleDoc+ 同配置；裁判 = gpt-6-luna；OCR/版面 = MinerU（论文工具）；三卡跑，跑完释放 |
| 2026-10-14 | 实验②③④⑤（见下方 verbatim）：② SimpleDoc+ 重试开/关 × 9页限制开/关 消融并解释已有提升来源；③ oracle 证据页 vs +随机无关页 vs +易混淆无关页；④ SLEUTH（arXiv 2511.22850）同口径实现 + 相同候选页对照；⑤ 证据页内遮挡无关区域 / 裁剪放大。全部裁判 = gpt-6-luna | opened user-directed tasks **T010**（②消融，3 个新 arm）、**T011**（③干扰页）、**T012**（④SLEUTH）、**T013**（⑤页内区域）；T011 先跑（最快出答案），T010 随后长时间后台跑；GPU 现状：fjr 训练占每卡 ~12.3GB，vLLM 以低 util 单实例共存 |

### 2026-10-14 verbatim instruction（实验②③④⑤）

> ② SimpleDoc+：重试开/关 × 9 页限制开/关。首先解释我们已有提升从哪里来，摘要等其他因素保持不变。
> ③ 完整证据页 / 加随机无关页 / 加容易混淆的无关页。直接回答你最关心的"多几页到底会不会明显伤害回答"。
> ④ SLEUTH 同口径实现，并增加相同候选页的对照。区分它的收益来自检索，还是后续证据提取和输入组织。
> ⑤ 证据页内遮挡无关区域 / 裁剪放大。区分页内干扰与看不清，再决定是否投入自动区域定位裁判模型。
> 我们都用 gpt-6-luna。

### 2026-10-19 T018继续

> 现在显卡空了 你查清楚呢。

核实GPU1、2空闲；仅用GPU1在原累计预算内继续已冻结P1/P2双臂验证，不开发新方法。暂停间隔单列，保留此前取消记录和所有评分。执行补充见 [T018_resume.md](protocols/T018_resume.md)。

T018续跑完成：P1/P2各80题双臂新生成，+5.00pp CI[−4.76,14.93]及−2.50pp CI[−8.75,3.53]均未确认贡献，按两因素停止条件结束；原预算合计2476次裁判、326次生成、77.13分钟服务，GPU1及自建进程组已释放。主优势+4.31pp结论不变，保留全部旧记录；无新方法。报告 [T018_report.md](reports/T018_report.md)。

## 2026-10-19：T019 QA thinking/预算/抽取执行契约

[用户逐字指令](directives/T019_user.md)。执行：开启独立goal，先读CLAUDE/总复盘/T018报告与协议；新建T019配置审计和冻结协议，内部80题四格只改thinking与输出预算，固定gpt-6-luna/原提示/NA；生成400、裁判700、单空闲GPU4h硬限。历史数据及七份未提交文件保留；不继续归因或方法开发。状态与最终交付见T019报告。

T019执行完成：固定80题四格/主原抽取，全部346生成/373裁判、单GPU84.47分钟并已释放；发现标签错配后核验所有模板，原/strict_v0保留，同raw最小修正另列。追加NA空答案获分限制、长度代理计数错误及203.70秒判分暂停均透明记录；未改裁判提示/历史数据、未开展方法或优势归因。结果与复算见[最终报告](reports/T019_report.md)。

## 2026-10-21：T020跨页证据补全诊断

用户直接授权：“请在当前 mpdoc-lab 项目中，实际完成一轮小规模诊断，判断从我们的 legacy SimpleDoc+（下称 SDP）出发，跨页证据补全是否值得继续研究。不要只给计划，不跑全量，不要求必须得到正结果。” 固定60题（可答40尽量24多页/16单页、NA20），先fresh A/R/代理原文复核O，质量与改善空间门过才Q/G/C；原评测gpt-6-luna/add_notanswerable，900新增生成/500裁判/最多1张空闲GPU累计4h，使用后释放。保留全部历史及未提交工作，不覆盖GOAL_NEXT、不执行旧扩样。完整执行约束落实于[T020协议](protocols/T020_evidence_diagnostic.md)，结果待填。

T020完成：固定60/43文档，fresh A32；可答A/R/O19/20/26，6个真实补事实修复＋1同页计数；自动Q/G/C33/30/36，C的4个改善全部同页且59/60不补页，不能归因检查器。格式失败仅按执行状态修3条，1新reader/1新judge，前后总分不变。677生成/330裁判、单GPU1两会话占用上界56.68min并已释放；保留历史/原未提交工作/GOAL_NEXT，未扩样。完整报告[T020_report.md](reports/T020_report.md)。

## 2026-10-21：T021统一新基线及后续诊断顺序

执行：开启用户直接授权的T021，当前优先①②；Qwen3.5-9B实际关闭原生thinking、16384输出上限/131072上下文、原gpt-6-luna提示逐题并发只评终答，保留各方法流程。三套方法各新生成1091题，DocLens元信息预冻结200题（NA45/单页88/多页65/可答无页标注2），6题smoke与200题无交集且正式全量重新生成。使用单GPU1及自建服务，完成后释放。首次SDK默认httpx2绕过记录器，已知3个HTTP200但完整请求数/usage未知，立即停止并归档 `transport_uninstrumented_v0`，不进入评分；显式强制受记录httpx后重跑smoke。原裁判输出保留，执行失败另作0分覆盖，裁判异常保持未决。协议见[T021_unified_baselines.md](protocols/T021_unified_baselines.md)，当前RUNNING；不创建goal、不修改只读task或历史结果，不把启动等同完成。

执行补记（2026-10-21，metadata-v2）：正式生成和smoke逐题评分前发现0144/0189/0941的原始证据页标注为[0]，只修正分层为无有效页标注；全量单页477/无有效标注12，共同200题单页87/无有效标注3，其他层不变。全部200个ID与顺序、六个smoke及原始数据输入完全不变，未重抽样。原始元信息四文件、原prepare源码与旧文档/进度报告先保存metadata_v1；v2保留原抽样时间、修正时间及父版本哈希。以上初始88/2分层记录保留作为历史，不代表当前计数。

### 用户原文（逐字）

**我建议按“统一比较 → 定位错误 → 小规模验证新方法 → 有效后再跑全量”的顺序推进。** 先把你列出的四套比较补齐，后面的 IDEA 根据失败原因来选。

先纠正一个容易混淆的地方：T020发现的多数情况是**必要页面已经进了候选列表，但没有被选给回答模型**。只有部分情况是“模型已经看了，却没读好”。所以我们需要拆开这四步：

**找页面 → 选页面 → 读出事实 → 用事实回答。**

我建议这样排：

| 顺序 | 做什么                | 规模                              | 要解决的问题                       |
| -- | ------------------ | ------------------------------- | ---------------------------- |
| ①  | 统一运行与评分设置，做小规模试跑   | 少量题，四套都测                        | 最终答案是否抽取正确？是否截断？方法自己的流程是否正常？ |
| ②  | 完成你列出的四套基线比较       | SD、SDP、DocMemo各1091；DocLens固定子集 | 相同模型和评测下，各方法实际表现如何？          |
| ③  | 从新版SDP结果中诊断错误      | 建议60–80题，包含错误题及正确、不可答对照         | 主要卡在找、选、读，还是使用证据？            |
| ④  | 根据诊断结果，验证一个最有希望的改动 | 小规模开发集                          | 改动是否真的解决了对应问题？               |
| ⑤  | 冻结方法，在未参与本轮调参的题上确认 | 新的固定小样本                         | 提升是否能复现，是否会伤害原本正确的题？         |
| ⑥  | 通过确认后，跑新方法全量与必要消融  | 1091题                           | 最终提升、成本和各模块贡献是什么？            |

**①②是现在优先要做的，可以直接排起来。**

统一设置就按你说的：Qwen3.5-9B、显式关闭原生 thinking、充足输出预算、gpt-6-luna同提示词逐题并发评分，只评最终答案，保留各方法自己的分析、检索和决策流程。

这里补充三点：

- **正式重新生成答案。** 旧结果换同一个裁判重评，不能替代这次统一配置的实验。
- **DocLens子集在看成绩前固定。** 建议先定200题，覆盖可答、不可答、单页和多页问题；另外三套直接从全量结果中取同一批题比较。
- **准确率和成本一起看。** 至少分开报告可答题、不可答题，以及调用次数、实际阅读页数和耗时。DocLens自己的多次采样可以保留，其额外成本也要体现出来。

运行时，可以让三套全量方法优先处理共同子集，再补齐剩余题。DocLens较慢也不用阻塞其他方法。

**③不是再泛泛地分析“为什么答错”，而是明确错误发生在哪一步。**

| 实际情况                     | 优先尝试的改进              |
| ------------------------ | -------------------- |
| 必要页面根本没进入候选列表            | query改写、明确引用或跨页关系扩展  |
| 必要页面在候选列表，但没被选中          | 改进选页，让选择依据更具体的事实     |
| 必要页面已经输入，但关键事实没读出来       | 问题引导的精读、表格/段落定位、局部放大 |
| 事实已经读出，但年份、主体、范围混用，或计算错误 | 事实适用检查、证据合并与推理       |

这一步主要使用新基线保存的轨迹做核查，**不需要把四套方法再跑一遍**。SDP的结果出来就能开始，不必等最慢的实验结束。

**后面的 IDEA，我目前按下面这个优先级考虑，但允许诊断结果改变顺序。**

**第一优先：从候选页面中取得具体事实，再决定如何选用。**

现在一些选页决定主要依赖摘要。我们可以尝试：针对问题，从少量候选原页中读出具体的句子、表格行或数值，再判断它补充了什么。

例如，系统不只是知道“这页讲公司财务”，而是实际拿到“2022年、某业务、收入为多少”。这样既能帮助选页，也能发现原来漏掉的事实。

这是目前最贴近T020问题的方向。但要和**相同阅读预算的普通补读**比较，确认收益不是仅仅因为多看了几页。

**第二优先：读完具体事实后，检查它是否适用。**

检查主体、年份、单位、统计范围，以及证据是否齐全。

这次要让两组使用**相同页面、相同事实**，一组普通合并，一组加条件检查，才能知道检查本身有没有帮助。也要保留不可答题，观察它能不能减少“看到相关信息就硬答”的情况。

**第三优先：按失败类型做精读或关系扩展。**

- 如果主要问题是表格小字、图中细节没读到，就优先做区域定位和放大。此前T013的裁剪没有真正生效，不能认为这条路已经失败。
- 如果主要问题是缺失页找不到，或者明确的引用关系没有被利用，就尝试少量可靠关系，例如“表格→脚注”“正文引用→对应条目”“续表→前后页”。稠密元素图暂时靠后。

最后，**T020那60题可以留作检查已知问题是否修好的案例集，不能反复围绕它调方法，再用它的涨分证明方法有效。**

我们现在最值得追的研究问题是：**系统怎样确认自己真正取得了回答所需的事实，并据此决定继续找页、精读当前页，还是完成回答。** 先通过上述实验确定其中最主要的瓶颈，再把有效的那一步发展成方法。

## 2026-10-21：T021追加一张空闲GPU

用户原文：

> 又有一张显卡空下来了，你可以使用呢。会不会更快一点。

执行：在原T021内追加经空闲检查的GPU2 / 8045；GPU1继续SD、SDP、DocLens，GPU2先运行与DocMemo已完成283题及当前1题互斥的807题，原卡当前题自然收尾后在样本边界接续归并。模型、提示词、样本身份、方法与评分契约保持原冻结配置。独立记录GPU2进程身份、会话、显卡占用及迁移前后吞吐，两卡实际成本分列；观察实际速度，不预设2倍提速。任务完成或异常清理时分别释放本任务两卡服务。资源补充见[T021协议](protocols/T021_unified_baselines.md)，迁移与运行记录见 `research/results/T021/scaling/`。

## 2026-10-22：核查执行失败、输出预算与重跑必要性

用户原文：

> 这是咋回事。是不是得解决呢，输出限制太少了么 但是也比以前多了吧，以前也是这种情况么。已经跑完了的 是不不影响 不用重跑呢？

执行：对全部3473条保留轨迹/实际HTTP账本做零生成、零裁判的结构审计；核对历史T016/T019预算、循环及抽取记录。分离真正length、继续检索但聊天轮次耗尽、显式末尾终答的标签边界候选与传输/执行异常，并检查原成功行的分析隔离异常。原始结果/评分与冻结源码不改，当前成绩保留为原契约端到端结果；候选不自动恢复、不自行判正确。报告明确同raw重抽/必要重评可免生成，缺失终答需生成，改变token或控制流程须单独新配置小试后再正式比较；不能挑错题补分混入原结果。详见[T021报告复核](reports/T021_report.md)及 `research/results/T021/failure_causes_audit/`。

## 2026-10-22：执行终答修订和小规模验证

用户原文：

> 那就先把终答抽取修好，用已有输出统一重抽，答案变化的再重评，原结果保留。轮次耗尽和截断的问题先小规模验证，确认修好后再确定重跑范围，能复用的就别重跑了。

执行：建立独立`src/t021_revision/`与`research/results/T021/revision_v2/`；按统一的层级分析隔离及保守末尾恢复规则重抽全部3473条已有输出，仅逐字终答变化调用原gpt-6-luna重评，同文本有效旧判分精确复用。原始生成/评分、冻结源码与成本保留。仅在空闲GPU2运行冻结的16次QA小试，分别检验同seed16k/32k输出和复用第二选页补一次阅读，不自动扩全量；结果另存，不并入同raw修订成绩。协议见[T021修订与小试](protocols/T021_revision_v2.md)。

结果：3473条重抽完成，恢复81、撤销31，3361旧判分复用、112变化文本新评，无未决；同raw新增生成0。16次QA小试和同裁判判分完成：新16k对旧length四题均形成终答，32k仅两题；续读六题四条终答、仅两题正确，未确认通用执行修复，故不扩全量。3147条明确终答继续复用，326条未解决路径已分类而未自动重跑；6个预留确认case未运行。GPU2会话1798.204秒后正常释放，原输出与判分均保留，见[T021修订结果](reports/T021_revision_v2_report.md)。

## 2026-10-22：接受固定基线、推送及下个对话交接

用户原文：

> 可以 这个结果推送到远端了么。推送以下，然后我准备开启下个对话 就是看我们的sdp来源是什么，然后我们后续也要进行开始创新点的尝试了，我们前面分析了挺多创新点的。

执行：确认已接受T021-v2固定基线；核对远端`origin/main`已包含完成发布点`b65c6368c2ba1b533379678d21b594e0254817db`，随后将本轮交接与完成发布元数据一起commit/push。交接整理SDP实际加载本仓库普通命名的legacy agent/控制器、与独立plus入口/官方SD的区别、已知冻结来源与未知上游，以及此前创新方向、预算控制和“来源核查→72题事实诊断→一个小规模改动→独立确认→通过才全量”的顺序。没有创建新对话、没有启动新实验，没有重跑基线；旧GOAL_NEXT保持不变。见[下个对话交接](reports/T021_next_dialogue_handoff.md)。


## 2026-10-22：T026审计既有对照与组合，取消工作版本页帽和额外重试

用户原文：

> 那SDP为什么还能多对36题？先检查已有对照是不是设计有问题，或者漏了实际差异和组合效应，把这个矛盾查清楚。固定基线不重跑，先别试新方法。 已经做过尝试的是不是有 9页上限，失败重试。这两个没收益 就把他从其中去掉啊。

执行：登记T026，零新增生成/裁判/编码/GPU调用，只读重算既有控制设计、样本和组合识别边界。按直接用户要求，为后续工作入口取消9页硬cap和Agent失败后额外重试（max_pages=0、max_call_retries=1），其余保留T021 SDP实际适配；旧固定源文件与T021-v2成绩保留。取消属于用户指定配置清理，不宣称两项已证明绝对无用，不赋予新配置旧成绩，不自动启动新实验。协议见[已有对照审计](protocols/T026_control_design_audit.md)。

结果：T026已查明已有局部对照不足以解释全量差值的具体识别缺口：原80题固定净差0，全部净36在未入样1011题；候选实际改变25/80、原SD有11/80题QA超9页而小试全9页、摘要×候选缺一格、同导航请求公共格5题分数翻转。T010交互重算+2.383pp且区间跨0；224分歧无额外重试。新增工作入口只关闭cap与额外Agent重试，原worker/mock与路径隔离独审通过；未运行、未评新配置，旧固定成绩不移植。全部旧保护文件hash复核、结论与配置审计见T026报告。


## 2026-10-22：T027先固定底座和模块，解除历史归因前置门

用户原文：

> 想办法吧。这样我们压根开始不了下一步啊。我真的晕了，就算我们后续基于sdp改进了 ，我们连模块名都说不出来。我也是晕了。

针对“先明确底座和模块继续研究，或必须先补齐旧36题归因”的选项，用户明确回答：

> 先明确底座和模块，继续推进研究

执行：登记T027，将当前系统定义为基于SimpleDoc的本地实验底座，逐组件绑定实际来源/代码/输入输出；历史净36归因仍未决，但不再阻塞后续研究。继承组件与未来新增模块分开；原固定成绩不移植给已清理但未评工作版。整理已试未确认机制及单一后续研究接口；本轮仅CPU合同核对和设计，不重跑基线、不新增生成/裁判/编码/GPU。

结果：已建立research/methods/SDP.md和可复算method_contract.json，实际6类组件逐符号映射到24份源/资源/历史证据，明确继承而非新增创新；工作配置仍无页帽、仅一次尝试且未评分。旧+36归因保留未决、不作后续研究前置门。下一候选接口只设计为读后固定事实的适用性筛选，主动通用复核作主对照，未选样/未实现/未运行，不将T022或T020未确认尝试换名当成功。


## 2026-10-22：T028回到相对SD改动归因，授权实验并先快速36病例

用户原文：

> 所以每个模块的收益 也没有说明白是么。我不要本地sdp，我要知道 我改了sd的什么，然后我现在比他高呢  懂嘛。 必要的话 就跑实验呢。

随后补充：

> 或者 是不是可以快速跑一下 这个36题呢。能大概看一下啊。

执行：暂停新方法方向，把实际差异拆为摘要S、旧真实候选C、9页截断P，R单次；先按冻结规则选择36诊断病例（36是净差，不是天然病例集），全8格及4例同seed重复，用原gpt-6-luna评。固定基线文件/成绩保留，不重跑原1091正式基线；新增同期SD/本地配置只作小规模诊断端点，单存T028。硬限512物理生成/320新判分/单卡2h，不自动扩样，不将这轮当全量确认或新方法实验。

结果：36题完整8格及4题同seed重复已完成，320逻辑运行/320已决结果（含执行失败计零）、0未决。SD条件14/36，仅换既有摘要资源25/36（15救4损、净11），仅换候选15/36，摘要+候选26/36；local资源再加9页帽仍26/36。S在四背景净11–13，C仅0–1，主信号来自摘要生产资源包替换；包内PDF文本/关闭thinking/抽取等子设置未独立拆分，QA仍继承SD。样本旧净6、新净12与全量旧36分开，未作总体确认或创新性宣称。217实际生成/82新gpt-6-luna，GPU2累计2212.580秒已释放；23538独立断言、6例原文链和4996旧保护路径通过。固定全量基线未重跑/未改，候选新方法保持暂停，报告T028_report.md。

## 2026-10-22：T029升级双卡全量，查明相对SD和DocMemo的真实收益

用户原文：

> 要跑全量就跑全量吧。双卡 去跑。一定要弄清楚，sdp 为什么比docmemo高，为什么比sd高。  求你了

执行：将建议的160题确认升级为实际全1091归因。核验空闲后使用GPU1/2，固定每题所有主臂同一卡，按metadata平衡；共享同一实际输入的fresh回复但保留所有逻辑对照。SD侧S×C×P全8格；DocMemo共享S1，进一步做C×N×O×Q16格，拆导航/上下文、先验选页后处理、QA输入构造；在固定DocMemo上游背景做T×I×A8格拆文字/图像/提示，原生候选单列。共29唯一臂，另48题四端点的同卡/跨卡复跑；沿用gpt-6-luna、原评分提示与统一v2终答。旧628/664/644及全旧资产不覆写；本次全量新同期控制端点按最新用户授权必要执行，独立存T029，不试新方法。完整协议见protocols/T029_full_attribution.md。

2026-10-23恢复执行：第一段GPU1遭外部SIGTERM，3条在途QA被中断、2条连接被拒，驱动按协议停止。1007终态/928评分和525次生成尝试/280次裁判原位封存，不用于方法效果。为完成已授权的公平全量实验，主段改在独立T029_r2按同一1091题/29格/seed/提示/核心代码完整新鲜运行，不复用中断段生成或928标签；总预算扣除旧段消耗后再执行，两卡累计仍各48小时。新源/plan/freeze先推送，根nohup持久启动，再做真实smoke独审；不修改旧固定基线、不开发新方法。见protocols/T029_interruption_recovery.md。

2026-10-23裁判传输恢复登记：R2的3410、3411两次裁判无响应超时，3414次尝试均已结算；原10806有效标签与11条null原位封存，生成继续。为完成同一全量任务，仅对这两个已检查的失败组各登记一次同payload新调用，在独立judging_recovery有效视图续接，不重生成、不重评有效答案；保留原两次成本与未报告usage。补充冻结与独立检查先于恢复API；恢复及后续裁判等待由120秒改为600秒，SDK重试仍0、再次未知即停，总预算不增加。该明确人工恢复偏离见protocols/T029_judge_transport_recovery.md；不是新方法试验。

2026-10-23恢复核查：4a75a11推送补充冻结、独立peer明确PASS后，根进程仅发3415/3416两次请求，均取得有效响应；恰11null在派生视图补齐。根与另一独立审计均确认10806有效行、348事实评分行逐字保留。原文件及两次未知usage保留；根nohup的独立continuation与纯CPU收尾协调器已续接，不重启旧失败watcher，生成持续双卡原计划。

2026-10-23第二裁判事件：首个有效视图在0095出现3783/3784/3787三次HTTP400、12条null，3788请求全结算；11890评分(11878有效)与账本原位封存，生成持续双卡运行。原日志无错误正文，原因保留未知。为完成同一全量任务，另登记同层judging_recovery_v2，仅上述三组各一次原payload诊断，新增错误捕获仅保存私有ART原响应正文/hash/长度，三次诊断逐次验证、任一失败停止后续诊断；普通续接沿用冻结批次结清后因未决停止，无自动重试。新源码/来源链/全部别名和预算先冻结推送及独立检查，root才执行；不重评有效答案、不动第一轮恢复、不增加硬预算。见protocols/T029_judge_http400_recovery.md。

2026-10-23未决单题续接登记：v2仅实际发送首诊断3789，再次400，已保存私有339字节原始错误正文并核SHA及0600/0700权限，结构化code为content_filter；余3790/3791未发，原三400原因仍未知。为继续同一全量任务，保留原v2 11890行(11878有效/12null)与3789次完整账本，准备独立judging_pending，canonical保留12null，独立valid working文件仅选择其他1090题继续判分；0095的33预定单元全部保留在最终分母(17已有有效、12null、4尚待首评)。注销未执行诊断预约，普通新请求顺延，原题不改、无自动0095补判；1090完成仅awaiting_manual_0095_recovery，不分析/不DONE，最终全量完成要求不变。见protocols/T029_pending_one_case_judging.md。

2026-10-23续判已执行：judge_pending新源码/合同及小只读回执冻结后以d83d599推送，根prepare/check均0API通过；独立peer核45旧source、20补充绑定、17祖先文件、11878有效行/12null、0095恰17个有效key及全部生成指纹后PASS。根nohup PID124405仅选择1090题继续判分，已写新有效标签，0095无新API；双卡生成持续正常。尚未完成全量，不运行统计或DONE。

2026-10-23执行方预登记备用分析：在未读取总体正确率/模块效果时登记`T029_held_case_identification_bounds.md`，仅在全部生成、其余1090有效评分、缓存/GPU/账本封存且原允许的最终0095同payload恢复再次服务失败后启用。保留全部题目与真实null，不换裁判、不写假标签、不再发恢复请求；三个共享未知量最多八种一致情景用于CPU保守包络，原allvalid门仍未通过，状态明确判分未完成。当前未触发、未分析；正常原题原裁判补齐路径仍优先。这是为完成已授权归因而公开登记的服务故障处理，不是用户新增方法要求。

2026-10-23 04:35 UTC裁判截断事件：pending请求5226 HTTP成功但finish_reason=length、content为空，512输出token均为reasoning，573+512=1085 usage已报；唯一新增1045/r1/c1n0o0q1保持null。评分器已退出，working16228(16227有效/1null)、canonical11890及5231完整结算请求原位封存，双卡生成继续。为完成已授权归因，登记T029_pending_truncated_judge_recovery.md与root事件：新同层judging_pending_resume只对这一原payload做一次原gpt-6-luna512/temperature0/600秒SDK0人工恢复，先freeze+peer实际预检再由root发API；成功仅替1null并继续原1090范围，0095不发、有效标签不重判、基线不动。5226不可用成功响应单独计已知1085，六原失败usage仍未知；保守全段上界31057，硬预算不增。当前仅准备、未发恢复API。

2026-10-23 05:01 UTC截断恢复已执行：新helper/audit及source-only检查以d4e1e6f推送，root0API prepare、独立实际prepared-view PASS，完整初始流/合同/receipt以54df439推送后仅发5232一次。原payload/512/temp0/SDK0/600秒不变，得到有效stop响应(573+396=969)，只覆盖1045一个逻辑null(working16221/canonical16233)，其余16227有效字节及0095全部原样；根与peer实际post核查通过，证据以3d00d13推送。root另行nohup PID422701继续原1090普通评分，从5233起、0095 preallocation禁止、任何新未决批次结清后停。旧pending20证据文件及所有旧raw原位封存；原六失败usage未知、5226已知1085保留。未prepare/API的final/bounds六源将公开修订双祖先接口，旧静态receipt留存待supersede，不改45原科学源/pending20/resume2冻结源，不读中途总体成绩或试新方法。

2026-10-23 06:01 UTC连接事件：5746 APIConnectionError无HTTP响应/usage，0455/r1/s0c0p0与s0c0p1共享同答案两alias保持null。旧resume422701自然按批次结清后退出，5749请求全settled、working17649(17647有效/2null)、canonical17661(14null含0095十二条)及24自有证据文件封存；未发送SIGINT/SIGTERM。root为完成同一归因登记T029_explicit_judge_stages.md与judge_stage_01_incident.json：新通用工具每阶段仍须root新事件检查、冻结/实际peer预检、明确recover一次，不能自动新阶段/重试，也禁止把既往人工恢复失败换新阶段再试。本次仅5746原payload→5750一次2alias；成功独审后另启原1090普通评分。新阶段CLI judge workers8仅为已观测60–212秒延迟调整传输并发，生成仍4/card、所有payload/512/temp0/600秒SDK0/调用预算不变；硬31720/32000不增加，保守上界30778/31058，新增5746 usage未知、5226已知1085保留。当前只准备、未prepare/新增API/总体统计/新方法。

2026-10-23 06:54 UTC连接恢复已执行：通用两源与联合source-only回执7969c0b推送；root0API prepare、独立actualprepared PASS后，完整初始流/合同/receipt和root显式effective指针以855bde6推送，随后只发5750一次原5746 payload。得到有效stop(213+38=251)，仅覆盖0455两个登记null，17647旧有效行与0095全逐字不变；root/peer实际post通过，全部真实raw和恢复回执689c91e推送后，root另行nohup PID610526以预登记8并发续判原1090范围，从5751起。双卡生成仍4/card；新未决必须批次结清后停止，不能自动新阶段/重试。七原失败usage未知、5226已知1085、5232已知969与5750已知251均按物理次计费，各层复制不重复。方法/seed/提示/调用上限/硬预算和旧628/664/644保持，不试新方法、不读总体成绩。末期未激活六源现公开修订effective-stage接口，待新source-only回执与未来真实prepared-view复核；不得加入仍可推进stage祖先source冻结。

2026-10-23 13:30 UTC新连接事件：stage01普通8980在0.323秒APIConnectionError，无HTTP响应/usage；只影响1027/r1/qa_t1i0a0与qa_t1i1a0两个同答案别名(working27663/27664)。PID610526自然结清后退出，8986全settled、27683working(27681有效/2null)、27695canonical(含0095十二null)，27自有regular原位封存。root及独立原审计核27681实际来源，原17649有效前缀/348事实行/0095全字节保持；59冻结源不变，无信号、无新API、无总体统计。root显式登记judge_stage_02_incident.json(78756562)，同一冻结通用工具stage02仅8987原payload一次、原gpt-6-luna512/temp0/600秒SDK0；普通8并发/生成4card及硬预算不变，动态保守30779/31059。两份约60.9MB父raw由原archive.split_jsonl拆6个<20MiB parts，builder与root各在独立空目录真实重建核SHA/bytes，父27文件不改；原位raw保留，仅从git index移除，rootR2 ignore/index/分片/回执一起推送，标明仅封存父证据不是finalaudit完成。新的prepared mutable初始canonical/working将用独立initial索引，不混入global最终索引；不改冻结源码。指针仍stage1，待root0APIprepare及独立actualprepared PASS再更新、冻结推送，之后才sole8987。旧固定结果不改、不试新方法。

2026-10-23 14:01 UTC stage02恢复已执行：27父regular及27681实际来源root/peer核查、父2大raw无损分片/独立空目录恢复及解除gitindex(原位raw保留)以17e95f4推送；root0APIprepare、独立actualprepared PASS、初始3大raw separate index/9parts和root独立恢复proof、pointer2以bc17999推送后，13:53仅发8987一次原8980 payload，13:55有效stop/379+59=438。只更换working27663/64、canonical27675/76两null，27681旧有效与0095全字节、永久27683原工作副本及全部父数据不变；independent --check-recovery PASS27683sources/270599raw assertions，root逐字/成本核查及post2大raw separate index/6parts双方空目录恢复通过，12d93c7推送。root14:01另启nohup PID1282886普通8并发，从8988起、其余1090、0095 preallocation禁止；双卡生成仍4/card不重启。原source53/末期6/两协议全不改，动态保守30779/31059硬上限不增；8失败usage未知/5226已知1085与新438真实成本保留。初始mutable及post快照均独立index，不混global；最终global只sealed父raw，收尾新final raw另索引，原始null/初始parts可复现。未算总体成绩、不试新方法、不改旧基线；完整生成/判分/统计/事实/终审报告推送前不称DONE。

2026-10-23 14:28 UTC：stage02原批次自然结清9241请求后退出，唯一新增9033无响应连接故障影响0168两个同答案别名，28551有效+2null；既有27683有效前缀/0095/348事实字节保留。root登记stage03(34dd1687)，同冻结通用helpers、sole9242原payload一次、普通下一段workers4为连接缓解(无证据8导致故障)，模型512/temp0/600秒SDK0、双卡生成4/card、全部研究代码与硬预算不变。独立source/父全审PASS，3份sealed大raw仅追加global immutable索引和9parts，builder/root各独立空目录实际重建核SHA/bytes/lines。需父证据冻结推送后root0APIprepare，实际prepared独审/初始大raw独立index和root复原PASS、pointer3冻结推送后才能sole9242；post独审/独立post快照冻结后另启普通4并发。保守30780/31060，9失败usage未知、5226 known1085与全部恢复成本保留。固定基线不动、不试新方法、不提前总体效果或DONE。

2026-10-23 stage03实际0APIprepare PASS：derived cbf73363/supp8a9ba8b1，28553working/28565canonical/9241settled。独立actualprepared PASS28551sources/278766raw断言；初始3大raw另存9parts/index3ccfb514，builder与root各自空目录实复原核SHA/bytes/lines，24父与所有旧有效/0095不变。root独立proof362bfb95、peer842f3b41，指针显式更新3并冻结推送后才sole9242；暂无新API/总体成绩。

2026-10-23 14:41 UTC stage03恢复：actualprepared peer842f3b41/初始3raw分片及root实复原362bfb95/pointer3先以ca8b468推送，root另启sole9242原payload，stop190+36=226；helper自然退出。root逐字核仅0168两null变更，28551旧有效/0095/24父/永久28553原工作副本保留，9242全settled0inflight，真实账本旧前缀逐字不变；proof3437730b。等待独立post和2changed大raw独立postindex/空目录复原冻结后才普通worker4；无总体准确率/效应，模型/seed/方法/硬预算均不变。

Stage03 post gate PASS: independent28553sources/278787raw assertions, root-byte3437730b, separate post-index70cab11b and root empty-restoree776f715, peerfb762e1d; freeze/push precedes separate ordinary workers4. No aggregate analysis.

2026-10-23 14:48 UTC root在stage03真实post独审fb762e1d/根逐字3437730b/独立post快照70cab11b及根实复原e776f715以22f4981推送后，另启PID1361013普通4并发，实态grade_selected_1090，从9243起。生成29677/31831继续4/card、无abort；所有方法/59源码/提示/seed/预算不改，不重判旧有效、不试新方法、不提前总体统计。

2026-10-23 15:30 UTC持续执行快照：双卡30633/31831、有效30541，effective stage03/PID1361013普通4并发正常，无新增普通未决；0095的17/12/4分区仍保留。README与当前review整理为实际stage03状态，旧stage01/02和所有失败证据保留历史，不将旧PID当当前进程。继续既定全量归因、统计及报告，固定旧628/664/644与所有方法源码不改，不开新方法。

2026-10-23 16:17 UTC运行里程碑：GPU1已完成全部15918逻辑单元并以frozen_generation_plan_completed自动释放(exit0/noresidual)，GPU2仍处理固定分配的尾部606单元；总31225/31831、有效31160。只读diagnostic确认GPU2持续token/响应、无unknown/abort，HTTP600是操作读取等待而非整个job墙钟，仍有大量既定48h/card预算；继续原分配，不迁移/取消/改参数/额外试验。普通stage03评分4并发持续，完整归因结果与末期0095仍待完成，不提前DONE。

2026-10-23 17:26 UTC全生成里程碑：31831/31831唯一预定结果、17474物理生成全结清(response_received)，缓存complete、两GPU自动释放。stage03正常await95/PID1361013退出；31815有效工作行/31827canonical(95十二null)/4r3未首评，10341裁判全settled0inflight。ROOT新closed父seal be5e1211封存26父regular及closed generationledger，root/独立complete审计与原archive组件无损分片/双方空目录复原并行，仅保存现已immutable数据。先冻结推送，再0API finalprepare、actual独审与独立初始快照/根恢复冻结，之后才原gpt6luna512/temp0/600/SDK0三组95原payload各最多一次，首无效即停；其他原有效不重评、生成不重跑。所有1091仍保留，方法/种子/硬预算/旧固定结果不改，不试新方法，不提前总体归因或DONE。

2026-10-23 17:30 UTC末期前证据门：root与独立closed-parent终审均PASS31815真实来源/310783原raw断言，10341裁判全结算。26父regular及17474已结清生成账本由seal be5e1211绑定；4个新immutable raw以原archive组件分21parts、global仅追加至9项(index12a73b9f)，builder空目录实复原4文件，root另在空目录实复原全9项(638860de)，旧parts/原raw全字节保留。root physical205MB原位保留并通过分片索引复现，仅从git跟踪排除。源/模型/预算/有效判分不改；先冻结推送，之后才0API finalprepare及实际独审，当前final目录/新API/总体效果仍未启动。


### T029末期实际准备（2026-10-23 17:42 UTC）

2026-10-23 17:42 UTC：全31831生成与17474物理生成结清，缓存完成、双GPU释放；stage03闭合31815有效、31827canonical含原95十二null、4r3待首评，10341裁判结清。父终审/9项永久raw无损归档与root空目录实复原通过，316379c已推送。ROOT零API finalprepare已PASS，incident f8170720/supp093688ce；正在做actual prepared独审及独立initial快照，冻结推送前不发末期请求。无新final API/总体效应；旧628/664/644固定，新方法暂停。


### T029实际末期恢复启动（2026-10-23 17:45 UTC）

2026-10-23 17:45 UTC：31831生成/17474物理生成全闭合，缓存完成、双GPU释放。stage03的31815有效评分保留；final实际prepare、独审89c08467、initial独立分片46adc8e6和ROOT空目录实复原1d0da66f均PASS，e9b7cf5已推送。ROOT另启PID1669377恢复原95三payload，拟10342/43/44各一次，逐次有效才下一次、首失败立即停；此前10341裁判均结清，末期尚在预检。全1091分母、旧628/664/644、方法/模型/预算冻结，新方法暂停；无总体效应或DONE。


### T029实际末期三组恢复成功（2026-10-23 17:50 UTC）

2026-10-23 17:50 UTC：全31831生成、17474物理生成结清，缓存完成、双GPU释放。actualfinal prepared独审89c08467与initial/root复原1d0da66f以e9b7cf5先推送；ROOT原payload10342/43/44全部有效stop、usage229/228/211=668，PID1669377自然退出。仅原95十二null被替换，31815既有有效/17旧95/10341账本前缀/26父逐字保留；现31827有效、4r3待首次评分。ROOT逐字隔离PASS，独立post及独立快照进行中，先冻结推送再首评4r3。全1091、旧628/664/644/方法/裁判/预算不改，新方法暂停，无总体效应或DONE。


### T029全量评分与独立统计完成（2026-10-23 18:03 UTC）

2026-10-23 18:03 UTC：31831生成和评分全部有效、0未决，17474生成/10345评分全结清、双GPU释放。独立统计66986断言PASS；同期SD621、仅摘要S661、work659、历史形态657、DocMemo652。work−SD净38(+3.483pp)，97.5%CI[+0.552,+6.476]、Holm.02734通过；主要S资源包净40，四背景35–51，C/页帽未确认独立正收益。work−DocMemo仅7，CI跨0、Holm.6866未确认稳定优势。旧36=38−2+7−7；旧20=7−2+7−(−8)，历史628/664/644不改。正在CPU终审/实际使用与成本/归档/科学报告收尾，未提前DONE，不试新方法。


## 2026-10-24：双卡全量归因完成

2026-10-23 18:43 UTC：全1091题/29条件及预定重复共31831结果全评、0未决，双GPU释放。同期SD621、仅摘要S661、work659、历史形态657、DocMemo652；work−SD净38(+3.483pp)，97.5%CI[+0.552,+6.476]、Holm.02734通过；主要收益是既有摘要生产资源包S（四背景净35–51），非短摘要单项或新增阅读算法。候选/本地9页帽未确认独立正收益；work−DocMemo仅7、区间跨0、Holm.6866，未确认稳定优势。旧36=38−2+7−7；旧20=7−2+7−(−8)。旧628/664/644不改，新方法继续暂停。

用户要求的“查清优势来源”已由完整受控对照、原PDF事实链和独立全量审计完成。工作入口继续无帽/单次调用，不修改固定基线，不挑最高探索臂，不启动新方法。报告[T029](reports/T029_report.md)及全部逐题数据、成本和无损归档随提交交付。


## 2026-10-24：授权数值绑定修复小规模验证

用户原话：

> 那就按这个idea先做小规模验证，重点看能不能修复真实错绑、保住原来答对的题。同模型同预算做好对照，有提点再扩大实验。

执行：登记T030，独立分支、目录与协议；冻结dev8/confirm48、纯合成训练和两个数据条件×两输出接口的真实LoRA小试。正式裁判、旧基线及历史结果保持；仅预登记效果/保护/机制门全通过才考虑后续扩样。本直接授权取代此前“新方法暂停”在此项工作上的限制。

完成：两组各64步LoRA、224条真实四格与96条同输入合成诊断、固定gpt-6-luna完整判分（9探针通过、0未决）及原页机制复核。确认两patch均32/48，主净增0，核心错绑0/5修复；24原正确题无新增误伤但均保留原答。两rewrite均31/48；合成35/48→43/48未转化为真实收益。按预定门停止扩样，未跑1091，GPU0已释放；报告见reports/T030_report.md。

## 2026-10-24：授权T030根因诊断

> 那你仔细分析一下为什么没提点，是这个idea不行，还是训练和实现有问题？尤其为什么合成集有效，真实题却全都不改。先查清原因，再判断该怎么改，还是换方向。

执行：登记T031，保留T030原始结果，先做独立CPU接线与分布审计，再做有上限的固定病例因果诊断；不预先重训或扩样，不把oracle辅助或强制编辑当成新方法提点。

完成：69逻辑诊断、64新生成、63前缀forward全部结清，独立审计PASS，GPU0释放；T030的68项保护文件不变。未发现训练输入/损失/加载接线bug；干预adapter在26真实自然条件全部NOOP，即使减记录、升像素和补源转录。base能提出少数正确主数值但20/26补丁无效，也有跨表/指标误修。合成换图干预跟随新值3/4、完整恢复2/4，证明局部读图但非完整核验。发现短NOOP在动作分歧token的显式CE系数偏重，因果作用未测。结论为保留绑定修复问题、停止当前两记录value-only配方；报告提出数据/接口与动作监督的分开对照，未自动重训或扩量。详见reports/T031_report.md。

## 2026-10-24：冻结 SD + DocMemo页摘要并研究算法方向

用户原话：

> 那我们就把 SD + DocMemo 页摘要作为冻结底座，在这个基础上找一个能冲击 CVPR 的算法创新。你觉得有哪些具体方向值得尝试？

完成：将用户选定底座登记为 `sd_docmemo_summary_v1`，对应 T029 `s1c0p0`、replica 1，661/1091（60.59%）。新增 `research/baselines/sd_docmemo_summary_v1.json` 与同目录 README，绑定S1既有静态摘要、C0旧SD实际候选、P0无页帽、SD导航与QA、Qwen3.5-9B及T029每阶段一次请求的有效前缀；引用既有结果、最终评分和资产索引的路径/SHA256。核对22个引用文件及1091行分数合计661，更新根README和STATUS当前决策。本次未启动模型推理、训练或判分，未完成新的端到端可重运行验证；未修改T027合同、旧运行器、实验及历史成绩，未提交或推送。方向研究以该底座为准，具体新实验尚未启动。

## 2026-10-24：授权关系保持视觉预算分配实现和实验

用户原话：

> 按照你推荐的去实现 然后跑实验看看呢，看看这个方法有没有收益。

执行：登记T032，在冻结SD+DocMemo页摘要S1C0P0上固定真实选页，开发关系组与视觉分辨率预算优化，开发文档校准，独立确认集四臂同页对照；不以历史分数替代同期A。协议见protocols/T032_relation_budget_pilot.md。

T032执行更新（2026-10-24）：已完成3文档8标签的局部可读性拟合、四臂与真实PDF渲染。v2未判分前发现I/J存在广泛非等比拉伸，停止并归档70次物理请求（68返回、2中断usage未知，70逻辑结果）。按技术修复协议保留全部成本、源码和raw，等比内容补白后固定相同88身份、2048预算和原校准重冻v3；四臂均重新真实回答，不复用v2。旧已知528532 token和5328.908秒服务占用计入本研究，累计448请求/6小时服务上限不重置。v3全输入宽高比/预算检查通过，0新判分；完整收益仍待实验完成。见protocols/T032_aspect_repair.md及results/T032/prior_attempts.json。

T032完成（2026-10-25）：v3开发8/确认80题（79物理PDF）四臂352逻辑结果全部结清，340新QA调用、12相同请求alias；standing gpt-6-luna共300新调用，执行失败按原规则计0，352条分数有效、0未决。确认A/I/G/J=46/41/46/40，J−I为2胜3负净−1，J−G为3胜9负净−6，J−A为4胜10负净−6，三个预定继续门全部未过，停止本版扩量；不在确认集调参，不扩1091。G视觉token约降74.5%且正确数点估计同A，但非劣与端到端提速未证。小校准、同页规则组和0跨页组限制保留。新旧校准/生成共428次，已知生成usage下界3078630 token、旧2次未知不补0，裁判83915 token；GPU旧5328.908+新12439.241=17768.149秒，累计4.9356小时正常释放，所属进程消失。完整独立审计PASS、逐题表与成本已落盘，见reports/T032_report.md及results/T032/audit_completed.json。

## 2026-10-25：授权跨页视觉对齐可行性验证

用户原话：

> 你去做吧

上下文：在“原联合预算小修把握低、跨页视觉对应暂存”的建议后，用户明确授权执行。开展T033：先只用CPU清点真实跨页候选并复核冻结底座的自然错配；满足病例门后，做相同原图tile集合、仅排列不同的A/P/R/X开发诊断，再按预定门决定是否实现不读GT的自动匹配与新PDF确认。允许诊断oracle定位但严格分开，不冒充自动效果。旧T032负结果/底座/原裁判不改，不恢复旧J或自动扩1091。协议见protocols/T033_cross_page_alignment.md。

完成：已实现T033独立清点、原图tile重排、执行/判分/服务/统计模块并通过12项合成/静态检查。盲清点173题/32PDF为输入可用范围；固定旧粗规则仅5题/2PDF线索，缺缓存/旋转38题保持未知，不称真实需求上界。有界原图复核12例/10PDF仅1明确对象路由观察和1条件线索，0认证同像素多配对QA布局，未达到预登记6病例/4PDF/3明确自然错门，按协议STOP_BEFORE_QA。实际4tile/3atlas只作名称对应示意、不可评测；没有正式生成plan/freeze、自动matcher或新效能分数。0新增QA/裁判/训练/GPU服务，旧核心资产及标签不改；报告和数据见reports/T033_report.md及results/T033/independent_review.json。本轮结束，不凑样、改门或自动开GPU。

## 2026-10-25：授权组合条件视觉证据绑定小试

用户原话：

> 那就先实现第一条组合条件的视觉证据绑定，跑个40–60题的小试。同模型同预算做好对照，看看能不能修复真实错绑、保住原来答对的题，有收益再扩大。

执行：登记T034，独立实现共享原图取证、逐字段独立匹配与整束条件/来源约束匹配。先检验无训练的可执行匹配原型，明确不是已训练匹配head；三臂共享reader原始候选和final模板，同Qwen3.5-9B、同2次逻辑调用及总16384输出上限。56题开发8/确认48（旧错24/对24），确认与开发及T030/T031物理PDF隔离，32确认题曾见T032的暴露明示为内部机制小试。协议见protocols/T034_compositional_binding.md；GPU0共享显存保护、独立8034与累计4h上限。正式新生成/判分前冻结源码和输入，未达继续门不扩量。

T034执行更新：v1开发8题/24逻辑final共21物理请求结清、0judge/confirm，固定枚举拒绝age_group/condition/dataset等合法语义维度。v2仅允许任意非空≤64字符串type；reader提示逐字、其余binding函数AST及所有56题输入与v1完全相同，27项测试及独立预检通过。初版source/plan/raw/预测归档aborted_v1，171376 token与665.214秒服务占用保留。正式v2同56题重新生成，不复用v1预测；正式最多224生成、研究累计256，GPU4h及裁判200不重置。开发8已完成，确认生成正在执行，尚未读正式准确率或调用裁判。

T034完成（2026-10-25）：开发8/确认48题三臂168条终答与standing判分全部有效、0未决。确认U/I/J均22/48；主J−I1胜1负净0，35物理PDF聚类95%CI[−6.00,+6.12]pp、题级McNemar参考p=1，J−U全平。旧正确24题J保住21、I保住22；全部答案分歧和3预定开发病例共6题源图复核，认证真实绑定修复0，效果/保护/机制门失败，停止本版扩量，不在确认集调参或扩1091。共享取证候选遗漏正确值、漏条件与错标来源为主要局限；本轮无新训练，不据此否定整个方向。

判分一次APIConnectionError按未知保留，原journal/评分归档、同payload恢复单次冻结并独审通过后恰一次显式恢复成功；51旧有效逐字保留，仅3null补齐，随后原评分器完成余题。累计正式173+旧21=194生成、1629237已知token；裁判61成功+原失败1=62，9419token为下界、1条usage仍未知。GPU两会话累计3595.386549秒（0.998718小时）已释放，全部预算守约。27项机制/接线检查、原图/wire公平性、统计及旧核心资产保护独立终审PASS。报告见reports/T034_report.md，逐题分析/复核及原始成本均随结果归档；旧661/1091底座保持。

## 2026-10-25：授权32题读取上限验证

用户原话：

> 那就按你说的做这个32题上限验证，最多一天，同模型同预算做好四组对照。达到预设门槛再考虑训练，没达到就果断换方向，别继续在几个错题上反复调了。

执行：登记T035，四臂32题/32份PDF，旧错16/旧对16，各层single8/multi8；与T034所有题所在PDF、T030/T031及T032开发PDF隔离，排除异常整PDF，不按oracle是否易做替题。冻结底座实际QA原图恢复108张；A同期整页、B准确局部图、C整页+准确局部原文、D固定问题/布局/原文自动取得局部证据。各臂同Qwen3.5-9B、同一次QA/8192输出/原图视觉token上限；B/D概览完全相同、余视觉cap用同一渲染器，C不提供派生答案。纯视觉不可原文转录的限制明示，保持原图；源图注释由另一代理交叉核验，GT只用于诊断页覆盖、oracle定位和固定裁判。绝对一天截止、GPU累计4h、128正式/144累计生成、160裁判上限；32题/输入/源码及门槛在首次QA前冻结。B/C分别需相对同期A在16旧错至少救回4、跨3PDF，旧正确损失≤1且相对A新增损失≤1、全题净增>0和完整预算门；通过只考虑后续训练资格，未过即换方向，不调确认集、不自动训练或扩大1091。详见protocols/T035_reading_upper_bound.md。


T035完成（2026-10-25）：固定四臂32题/32PDF全部128生成与standing标签结清，A/B/C/D=16/15/17/16，16旧对保留14/12/14/13；B/C相对A原始旧错救回2/3题，但真实读取修复各仅同一0141/1PDF，未过事前救回、保护、机制门。C0628收益含A8192长度无终答，0653题意源文冲突不算真修复；B0071局部图截短算法、完整源页仍在概览的审核漏检明示，均不修题重跑。按用户指令停止本版读取路线，无训练、不扩1091、不在本批错题继续调参。128物理QA/65裁判全部settled、无未知usage或未决；GPU1111.176秒（18.52分钟）正常释放，任务一天内完成，独立终审及159旧资产保护PASS。报告、逐题表、原始wire/trace与源图机制复核归档；底座661/1091未改，本轮没有启动下一方向实验。


## 2026-10-25：换方向并选择最值得小试的新机制

用户原话：

> 那就换方向吧。你结合已有实验再找几个有希望达到SOTA的新思路，权衡一下投入产出和成功概率，选一个最值得先做小试的，别再围着这几个错题调了。

执行：登记T036方向筛选。只读已有实验与全量冻结底座，复算文档导航覆盖，查阅近期一手论文，比较新机制的成本、可证伪性和新颖性风险，选择一个有停止门的小试候选。本轮授权范围为研究选择和具体设计；不继承T035失败试点继续修题，不运行新QA、判分或训练。方向概率仅作主观投资判断，不能当实验结果或SOTA承诺。

完成：选择“摘要遗漏感知的页集合导航”为下一次首选小试，备选为证据扰动可答性校准、可执行全文枚举聚合。复算全1091冻结轨迹，135题候选标注完整但QA供页不完整，其中86原错、61正常终答；明确只是覆盖代理，未认证缺事实或摘要遗漏。广义近期曝光/源复核清单并集后仅剩10份内部PDF/55题，且均有早期全量曝光；因此提议先核实外部LongDocURL新48题/48PDF，SHA及内容近重复排除，四臂同模型预算，B/C/D同源索引与评分，C/D同覆盖目标和权重，D仅改为摘要遗漏加权。主D−C净≥4、损原C对≤1、≥4真实新证据修复跨≥3PDF等门同时通过才扩大独立确认，不直接训练；建议两工作日含准备止损。已核查CDS/MIDR/n-Clue/压缩损失检测等先例，创新资格尚未成立，概率仅作定性投资判断。报告、提案、两个CPU清点及复现收据已保存；0新QA/判分/训练/编码器调用，不继续T035旧题调参。见reports/T036_report.md。


## 2026-10-25：授权实现摘要遗漏感知页集合导航小试

用户在完整引用T036方向选择、48题四臂同资源设计及止损门后原话：

> 去实现吧

执行：登记T037，落实[原提案](protocols/T036_navigation_pilot_proposal.md)；先验证外部新PDF、身份去重和共同评分容量，再冻结一次性小试。保留C/D完全相同覆盖函数、权重、共享源输入和reader，D仅引入摘要保留程度。零训练、两天包含准备，不选旧错题；未过可行性门或继续门停止本配方。实施协议见protocols/T037_omission_navigation.md。
