# T024：缓存与官方在线候选的配对归因小试

- 状态：DONE（执行与原文复核完成；候选来源优势未确认）
- 日期：2026-10-22；原裁判 `gpt-6-luna` / 未改 `evaluation/evaluate_responses.py`
- 代码：生成前发布点 `cef3315`；实际源码逐文件绑定在 `freeze.json`（v2），离线分析源码另存哈希。
- GPU：仅GPU2，累计2792.065秒（46.534分钟），含加载、来源核验等待、smoke及完整运行；自动释放，显存回到17MiB、利用率0%。

## SUMMARY

**本次未确认“缓存候选是本地优势来源”。** 固定既有本地页摘要、legacy选页/QA实现及预算，只换候选资源，缓存与官方在线均49/80（61.25%）；缓存4胜4负，差0pp，文档bootstrap95%CI **[−7.50,+7.50]pp**，精确McNemar **p=1.00**。区间仍容许正负作用，不能解释为等效、零贡献或全量优势已被解释。

来源核查确认：缓存由本仓库ColQwen预处理生成；正式在线候选通过官方SimpleDoc函数真实重算，使用T021官方SD实际的 **docmemo依赖环境和CPU/float32适配**，80题排名逐项复现T021首轮记录。两者存在设备、精度和依赖环境等组合差异，本次没有单独隔离某一种因素；也不把候选清单存到文件本身称为准确率创新。

## RESULTS

| 指标 | 缓存候选 | 官方在线候选 | 分母 |
|---|---:|---:|---:|
| 正确 | 49（61.25%） | 49（61.25%） | 80 |
| 可答题正确 | 39 | 38 | 60 |
| NA正确 | 10 | 11 | 20 |
| 单页题正确 | 27 | 26 | 35 |
| 跨页题正确 | 12 | 12 | 25 |
| 执行失败，透明计0 | 4 | 7 | 80 |
| QA输出触及上限 | 1 | 3 | 80 |
| 实际生成请求 | 160 | 160 | 每题选页1次、QA1次 |

主结果来源：[metrics.json](../results/T024/metrics.json)、[逐题判分](../results/T024/judgments.jsonl)。复算：`/home/yzx/doct/artifacts/envs/mpdoc/bin/python -m src.t024.grade analyze`；80文档整体bootstrap20000次，seed20261024。[独立统计](../results/T024/independent_statistics.json)由 `python -m src.t024.independent_statistics` 另行实现，1654项断言通过，全部主结果、子组及成本逐字段一致。

| 预定描述性分组 | n | 缓存/在线正确 | 缓存胜/负 | 差与95%CI（pp） |
|---|---:|---:|---:|---|
| 候选集合相同 | 55 | 33/34 | 2/3 | −1.82 [−9.09,+5.45] |
| 候选集合不同 | 25 | 16/15 | 2/1 | +4.00 [−8.00,+20.00] |

两个子组p均为1.00。全部80题的排名元信息不同，但原formatter按数字页码呈现，55题同集合的完整导航请求（含seed）逐字相同；其中的正确性分歧不能归因于候选暴露变化。独立逐wire检查显示，该55题仅32题完整QA请求相同、41题QA页集合相同；0586与0429连完整QA请求都相同仍出现分歧：各有一臂缺有效终答而计执行0，另一臂终答判1，并非两份有效裁判意见相反。8个终态分数分歧有5个来自这个同输入组，说明本次差异包含生成执行波动，未隔离其后端数值或随机原因。见 [解释复核](../results/T024/statistical_interpretation_review.json)，复算 `python research/results/T024/statistical_interpretation_review.py`。

不同集合25题仍保留在原80题主比较内，不据其较高点估计替换主样本或扩样。两组实际QA页集合有35题不同、45题相同（45题顺序也相同）；选页变化不等于恢复必要事实。

## 来源与控制条件

80题/80文档沿用T023按元数据冻结的成员和顺序（single35/multi25/NA20），不根据旧成绩或候选差异重新挑题；原两份PDF身份异常排除名单保留。48份文档不超过30页，候选自然都是全页；另外7份长文档也同集合，均不删去。25份不同集合的top30交集最少25页、中位28页、最多29页，两边各有51个独有页位置（跨题求和）。数字可从 [candidate_summary.json](../results/T024/candidate_summary.json) 及 [candidate_provenance.jsonl](../results/T024/candidate_provenance.jsonl) 复算：`python -m src.t024.candidate_summary`。

缓存为 `data/MMLongBench/query_top_pages/top_pages_k30_full.json`；原 `gen_top30.sh` 明确调用mpdoc环境与CUDA/bfloat16。历史构建时完整pip快照没有在本轮重新证实。官方在线由固定checkout `SimpleDoc@d31a960` 的原 `custom_generate_reply` 实际编码原问题、MaxSim打分，在第一次LLM调用前捕获候选；使用T021已声明的CPU/float32、4线程适配。每题有新编码、全页分数、排序和start/end记录，旧T021候选只作事后复现核验，没有替代fresh计算。独立来源核验见 [provenance_review.json](../results/T024/provenance_review.json)。

先冻结输入、在线源码和资源，完成新在线检索后，再冻结两套列表及全部下游代码。两组都通过同一legacy候选cache接口注入各自列表，固定同一批DocMemo预处理的静态页摘要，全部字符串原样保留；没有把整个官方SD下游一起切换，也未重生成摘要。两组均fresh执行，包括55题同输入对照。

共同配置为Qwen3.5-9B、上下文131072、每次实际输出上限16384、thinking关闭、检索temperature0.6/原top_p0.95、QA temperature0.1/原top_p0.001、9页上限、150dpi、原method retry3上限、无SDK隐藏重试或响应缓存；实际wire均显式seed20261022+dataset_index。沿用T023的max_iter2有效检索→QA前缀；原max_iter3的第三次检索没有后续QA。选中页和导航生成的document_summary允许作为自然中介改变。同seed没有消除实际生成波动。

固定T021-v2仍为SD628/SDP664/DocMemo644（各1091题）；SDP−SD净36题/+3.30pp。T021固定18文件加T023全部362文件，共380个保护文件哈希未变。没有重跑或改写这些固定基线；本次两个控制条件单存T024。80题小试不用于计算全量优势解释比例。协议见 [T024_candidate_source.md](../protocols/T024_candidate_source.md)，输入与代码见 [plan](../results/T024/plan.json)、[freeze](../results/T024/freeze.json)。

## 原文机制检查

预定检查“按冻结顺序前6个可答正确性分歧”。实际仅5个，已导出全部5个，不补挑其他类型：0278、0303、0198、0429、0859。共享摘要、候选、原navigation/QA全文、原PDF相关页及本地render留在 `/home/yzx/doct/artifacts/T024/mechanism/packets/`；索引和哈希见 [mechanism_cases.jsonl](../results/T024/mechanism_cases.jsonl)。人工检查只描述事实，原裁判分数和执行失败0不改。

| 原题ID | 缓存/在线分数 | 原文与轨迹事实及归因限制 |
|---|---:|---|
| 0278 | 0/1 | 在线选到132页相关柱图，缓存仅取108/127并在导航概述中把相关事件错放127；108/132均在共享候选中，双方独有候选都未进QA。观察到选页变化，没有新增必要页进入候选的证据。原标注95/107仍不直接对应实际图页。 |
| 0303 | 0/1 | 候选集合及完整导航输入相同，两组都读到4/5页。缓存QA已算出245，却受本次导航概述影响最终答步骤类别5；这是同输入执行波动，不能算候选资源收益。 |
| 0198 | 1/0 | 地图34与咖啡表16都已送入两组，在线误定位地图J所在区域；缓存额外17为共享候选的shopping页。两组独有候选均未进QA，不能称缓存恢复了在线候选缺失的必要页。 |
| 0429 | 1/执行0 | 两组导航输入、导航输出、QA页[9,28,57]及完整QA请求均相同。共享导航概述虚构第三处熊，在线QA请求继续检索而无终答；该0为执行失败，变化不能归候选集合。 |
| 0859 | 1/0 | 两组均看到相同原图10与11页；在线额外读12/17/18/19，其中19为独有候选。原图部分收入条超过250刻度，在线QA回扣本次概述强调的top3而答3。可观察到额外页、概述和读阈值路径同时变化，不能单例证明某一中介。 |

详细原图证据、输入哈希与限制见 [review A](../results/T024/mechanism_review_a.json)、[review B](../results/T024/mechanism_review_b.json)。这些案例展示变动路径，不证明缓存独有页带来稳定事实恢复。

## 实际成本与审计

| 下游实际成本 | 缓存候选 | 在线候选 |
|---|---:|---:|
| 选页输入tokens | 503,940 | 505,228 |
| QA输入tokens | 725,501 | 745,101 |
| 合计输出tokens | 110,287 | 136,628 |
| QA图像暴露 | 323 | 331 |
| 请求耗时之和（秒） | 2745.966 | 3350.515 |

固定的是预算上限，实际tokens、图片及耗时允许不同。并发请求耗时之和不等于GPU服务占用；本次服务累计2792.065秒，包含来源核验等待，不把等待删去。没有估算金钱成本或宣称端到端加速。

正式在线80次编码/2个进程共147.200秒，其中模型加载10.196秒、逐题检索墙钟92.286秒（均值1.154秒）、编码91.344秒、MaxSim0.606秒。对现有缓存的80次lookup合计0.001027秒、文件读取0.009900秒；历史缓存构建成本未知且未重跑，不能据此比较完整预处理成本。错误环境预检另有80次/134.480秒，排除出候选比较但保留实际成本；累计160次编码/281.680秒，低于原2小时CPU上限。详细值与命令见 [candidate_summary](../results/T024/candidate_summary.json) 和 [supplement](../results/T024/supplement.json)。

160条最终判分全部结清：114次新gpt-6-luna请求支持118个arm判分（4个严格同case/同终答的配对别名共用raw）；31条有效旧raw精确复用（T021-v2 15、T023 16）；11条执行失败透明记0。新裁判input/output=27,058/3,940 tokens，0传输失败、0自动重试、0未决；旧9/9探针复用，0新增探针。明确传 `--model gpt-6-luna --add_notanswerable`，原提示和temperature0/max512不改，只评统一v2抽出的最终答案。

[完整audit.json](../results/T024/audit.json)通过15894项断言：320次真实请求、160结果/判分、80配对、118条新裁判来源行离线重放（对应114次物理请求）、31个旧复用链、380旧保护文件及673资源哈希；首2对17张原PDF页面重渲染逐图比对通过。独立supplement复核原80题成员、顺序和字段，640个request/response压缩wire恰等于账本引用，无孤立文件。完整wire保留在 `/home/yzx/doct/artifacts/T024/wire/`。

主要执行与复算入口（一次性prepare/freeze入口拒绝覆盖现有目录）见 [executed_commands.json](../results/T024/executed_commands.json)：

```bash
/home/yzx/doct/artifacts/envs/mpdoc/bin/python -m src.t024.run --sample-ids mmlb-0021 mmlb-0968 --workers 2
/home/yzx/doct/artifacts/envs/mpdoc/bin/python -m src.t024.run --workers 4
/home/yzx/doct/artifacts/envs/mpdoc/bin/python -m src.t024.grade grade --model gpt-6-luna --add_notanswerable
/home/yzx/doct/artifacts/envs/mpdoc/bin/python -m src.t024.grade analyze
/home/yzx/doct/artifacts/envs/mpdoc/bin/python -m src.t024.independent_statistics
/home/yzx/doct/artifacts/envs/mpdoc/bin/python -m src.t024.mechanism --render
/home/yzx/doct/artifacts/envs/mpdoc/bin/python -m src.t024.supplement
/home/yzx/doct/artifacts/envs/mpdoc/bin/python -m src.t024.audit
```

## DEVIATIONS / ANOMALIES

1. 第一轮CPU预检误用了mpdoc环境；源码一致不足以保证实际检索一致。原T021执行命令证实SD使用docmemo（torch2.6.0/transformers4.50.3/colpali0.3.9/peft0.14.0），与mpdoc当前依赖不同。第一轮80份输出完整归档，未送入任何下游LLM；在同一80题/资源/算法/精度上补充环境冻结后真实重算80题，最终80/80排名复现。没有按旧候选反复调参。见 [环境纠正协议](../protocols/T024_environment_correction.md) 与 [preflight_archive](../results/T024/preflight_archive.json)。
2. 下游freeze与一个仅修正CPU成本加总的grade.py改动发生竞态；源码guard拒绝了首次smoke，**0模型请求**。旧freeze和拒绝日志完整保留，先核其余源码/plan/资源不变，再显式重绑最终grade哈希，才开始真实smoke。独立逆向patch验证只有两处成本循环变化，未改评分/生成。见 [guard审计](../results/T024/guard_correction_independent_audit.json)。
3. 两个明确排除在generation freeze之外的离线工具，原有own-source guard仍要求纳入freeze；仅兼容其已声明的排除与单独源码hash记录，freeze及生成/评分源码未动。前后源码哈希和精确patch保存在 [offline_analysis_guard_correction.json](../results/T024/offline_analysis_guard_correction.json)。
4. 原定最多6个可答分歧仅有5个，全部检查，不增加样本。11条执行失败（含4条length）原样保留；其中缓存0012、在线0780/0188/0764触及上限。逐题原因见两arm results及metrics；执行失败0不能称为裁判认定回答错误。

成员、摘要、下游生成/评分算法、提示、候选交换定义及预算未因结果调整。不扩样、不重跑固定基线、不尝试新方法。

## OWN ANALYSIS / 论文表述

可写：“本地实现使用legacy SimpleDoc的选页与视觉QA、DocMemo预处理的静态页摘要及预计算ColQwen候选。在固定摘要、实现和预算的80文档候选交换实验中，缓存与官方在线候选均取得61.25%，差0pp，95%CI[−7.50,7.50]pp；尚未确认候选资源带来独立准确率优势。”

结合T023摘要交换结果，目前查清了本地实现组成，仍未确认哪个独立组件解释固定全量优势。不能据本次零点估计宣称缓存无贡献，也不能把不同候选25题的+1净题包装成已验证方法收益；摘要与候选的交互及其他实现差异不在本次单因素实验范围。本轮按用户要求止于归因验证。

## QUESTIONS

无执行所需未决问题；来源的统计归因仍未确认，保留为研究结论。
