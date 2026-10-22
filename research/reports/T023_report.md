# T023：摘要来源交换归因小试

- 状态：DONE（执行与审计完成；优势来源未确认）
- 日期：2026-10-22；裁判：原 `gpt-6-luna` / `evaluation/evaluate_responses.py`
- 代码：生成/评分源码按 `freeze.json` 逐文件绑定，冻结发布提交 `a099691`；独立审计提交 `c5f4ffe`。后续离线分析另存源码哈希。
- GPU：仅GPU2，2152.226秒（35.870分钟），含服务加载与smoke；全部生成结束自动释放，显存回到17MiB、利用率0%。

## SUMMARY

**这次没有确认“页摘要是本地优势来源”。** 同候选、同legacy代码和同预算，只交换已有页摘要，本地摘要48/80（60.00%），官方摘要47/80（58.75%）；本地7胜6负，差+1.25pp，文档bootstrap 95%CI **[−7.50,+10.00]pp**，精确McNemar **p=1.00**。区间仍容许正负效果，不能解释成等效或无贡献，也不能外推为全量优势解释比例。

已确认的系统组成是 **legacy SimpleDoc选页/视觉QA + DocMemo预处理生成的静态页摘要 + 原问题ColQwen top30缓存**。T021没有启用另一个plus入口的verifier等模块。来源与生成沿革见[T022来源核查](T022_SDP_provenance.md)。这里的“本地摘要”指这批已存在资源，不能将它直接命名为新颖的摘要算法、DocMemo记忆模块收益或“信息密度”机制。

## RESULTS

两个arm都使用同一legacy流程，以下成绩只归属T023小试：

| 项目 | 本地摘要 | 官方摘要 | 分母/口径 |
|---|---:|---:|---|
| 正确题数 | 48（60.00%） | 47（58.75%） | 固定80，含执行失败 |
| 可答题正确 | 38 | 39 | 60 |
| NA正确 | 10 | 8 | 20 |
| 单页题正确 | 26 | 26 | 35 |
| 跨页题正确 | 12 | 13 | 25 |
| 执行失败 | 7 | 8 | 分别计0，未伪造raw裁判 |
| QA触及输出上限 | 2 | 0 | 原v2抽取；两条均保留失败状态 |
| 生成物理请求 | 160 | 160 | 每题选页1次+QA1次，无重试 |

交换摘要后，**73/80题QA页集合不同**，仅7题同集合、6题同顺序。选页明显发生变化，但这批题的准确率净收益只有1题。可答题本地少1题，NA多2题；这些分组仅为预注册描述，不能挑选NA子组作为已成立的收益。

指标来源：[metrics.json](../results/T023/metrics.json)、[逐题判分](../results/T023/judgments.jsonl)。复算：`/home/yzx/doct/artifacts/envs/mpdoc/bin/python -m src.t023.grade analyze`。80个文档整体重采样20000次，seed=20261022；独立算术复核见[audit_statistics.json](../results/T023/audit_statistics.json)。

## 控制条件与固定基线

80题/80文档按原身份元数据SHA256顺序冻结：single35/multi25/NA20，先固定成员后才读旧分数，排除两份T022已知PDF身份异常；未从本地独赢题选样，也不称未见测试集。这80题旧固定SD/SDP恰均48正确，故不能将本次差值换算成原1091题差值的解释比例。

仅 `summaries_dir` 在两arm间切换：原DocMemo页摘要和原官方SD页摘要字符串均原样保留。候选cache集合至多30页，原formatter按数字页码呈现；实际选页请求除完整摘要字段外逐字段相同；QA采样字段相同，QA选中页和导航生成的document_summary作为自然中介允许变化。旧max_iter3实际是检索→QA→未使用的检索，本次取相同有效前缀max_iter2；零网络mock证实前两条请求与消息逐字相同。两arm共同显式发送seed=20261022+原dataset_index（T021的配置seed未进旧wire），每请求16384输出、131072上下文、thinking关闭、原检索0.6/QA0.1采样、9页QA上限、150dpi、原retry3上限，无SDK隐藏重试或答案缓存。本地没有text_doc缓存，两个arm均按原实现用空文本回退，仍完整执行视觉QA。

来源和代码、原PDF、两套摘要、候选、样本均先验哈希冻结。受保护18份固定基线文件完全未改，T021及更早正式基线未新增生成/评分；新增的是T023两组控制实验。固定T021-v2仍为SD628/SDP664/DocMemo644正确（各1091），SDP对SD净36题/3.30pp。历史观察复算130胜94负、p=.01916；同候选集合653题净24、不同437题净12、缺记录1题净0，仍有其他混杂，**不能将24/36解释为摘要份额**。[历史只读复算](../results/T023/historical_context.json)由 `/home/yzx/doct/artifacts/envs/mpdoc/bin/python -m src.t023.historical_context` 生成，2182份旧trace哈希通过。

协议：[T023_summary_source.md](../protocols/T023_summary_source.md)；[plan](../results/T023/plan.json)、[cohort](../results/T023/cohort.jsonl)、[freeze](../results/T023/freeze.json)。

## 原文机制检查

按预定顺序取前6个可答分歧案例，核查原PDF相关页、原页摘要、导航和QA原文；判分沿用原裁判，人工检查只解释现象。案例索引/哈希见[mechanism_cases.jsonl](../results/T023/mechanism_cases.jsonl)，完整原文包留在 `/home/yzx/doct/artifacts/T023/mechanism/packets/`；不提交原PDF页全文。前3例详见 `mechanism_review_a.json`，后3例见[mechanism_review_b.json](../results/T023/mechanism_review_b.json)。

| 原题ID | 本地/官方分数 | 原文与轨迹事实 |
|---|---:|---|
| 0278 | 1/0 | 本地取到实际图页108/132，官方漏132并把其他报告图代入；两份原摘要没有证实本地独有必要事实。标注95/107与实际图页不对应，不能按标注缺席推断没有事实。 |
| 0303 | 0/1 | 两组都有4/5；local原QA已算1225×20%=245，最终却按step类别答5，official答245。导航分别强调步骤类别/索赔数，页序与额外页2也不同，不能单归某一中介。 |
| 0713 | 0/1 | QA图像顺序/采样与其他文字逐字相同，仅导航document_summary不同。local按1–9页作答9，official外推概述所列10–14页作答13；原QA明确引用概述，不能把该例归成更好选页。 |
| 0805 | 1/0 | 物理10页（印刷页8）的界面截图可见default_workspace。本地取到10，官方取办公场景/门户页；两份10页原摘要都提到dashboard，未发现本地摘要独有工作区名。 |
| 0198 | 1/执行0 | 物理34是校园地图，16是咖啡店表；本地选中两页。官方导航把地图说成24并漏34，QA请求继续找图。两份原24页摘要其实都正确说图书馆，不能把导航幻觉归成原官方摘要页码错误。 |
| 0439 | 0/1 | 两组都有13页Table8并读到14910/10453/10102/7568；QA分别按步骤移除差和累计移除差运算，给1923与2885。额外12页仅引用该表，未显示新增必要数值。 |

这些案例展示收益与损失的多条路径，不证明某种摘要机制稳定获益。73题选页变化不是73题找对证据；注释覆盖也不能代替原文核实。

## 实际成本与核验

| 在线成本 | 本地摘要 | 官方摘要 |
|---|---:|---:|
| 选页输入tokens | 503,940 | 828,232 |
| QA输入tokens | 752,939 | 773,135 |
| 合计输出tokens | 135,208 | 124,590 |
| QA图片暴露 | 339 | 345 |
| 模型请求耗时之和（秒） | 3549.711 | 3328.280 |

预算上限一致，实际输入/输出、选中页和耗时自然不同。本地选页输入较少，不能据此声称完整系统更快；并发请求耗时之和也不是GPU占用时间。旧摘要预处理成本未知，本次未重生成摘要，未估算金钱成本。

320次生成全部有usage、均结清；裁判131次实际新请求、14条严格同case/同终答旧raw复用、15条执行失败透明记0，总160条最终判分，0未决。新裁判input/output=31,123/4,047 tokens，0传输失败。只把v2最终答案送进未改的原evaluator，明确 `--model gpt-6-luna --add_notanswerable`；旧9/9探针复用，0新探针。

独立[audit.json](../results/T023/audit.json)通过12855项断言：全部320物理wire、160结果、80配对、131新裁判逐次离线重放、14旧复用链、18旧基线和244资源哈希；首2题配对18次物理图像重渲染一致（不是把所有图片都说成重渲染）。[supplement.json](../results/T023/supplement.json)独立重做元数据抽样，640个request/response压缩wire文件恰等于账本引用，无孤立文件。详细命令见[executed_commands.json](../results/T023/executed_commands.json)。

```bash
python3 -m src.t023.prepare prepare
/home/yzx/doct/artifacts/envs/mpdoc/bin/python -m src.t023.prefix_check
python3 -m src.t023.prepare freeze
/home/yzx/doct/artifacts/envs/mpdoc/bin/python -m src.t023.runtime serve
/home/yzx/doct/artifacts/envs/mpdoc/bin/python -m src.t023.run --limit 2 --workers 2
/home/yzx/doct/artifacts/envs/mpdoc/bin/python -m src.t023.run --workers 4
/home/yzx/doct/artifacts/envs/mpdoc/bin/python -m src.t023.grade grade --model gpt-6-luna --add_notanswerable
/home/yzx/doct/artifacts/envs/mpdoc/bin/python -m src.t023.grade analyze
/home/yzx/doct/artifacts/envs/mpdoc/bin/python -m src.t023.mechanism
/home/yzx/doct/artifacts/envs/mpdoc/bin/python -m src.t023.supplement
/home/yzx/doct/artifacts/envs/mpdoc/bin/python -m src.t023.audit
```

prepare/freeze为新目录的一次性入口，现有冻结目录拒绝覆盖；run/grade会跳过完成记录，未决物理请求拒绝静默重试。真实长任务日志在T023/logs；完整wire在 `/home/yzx/doct/artifacts/T023/wire/`。

## DEVIATIONS / ANOMALIES

预注册后无生成/评分算法、成员、预算或提示变更。旧T021为max_iter3；本次max_iter2有效前缀及显式wire seed属于预先声明的两组共有设置，故本次结论以该条件为限。独立audit与离线机制/历史/成本分析工具在生成冻结后新增，源码哈希另存；未进入生成或改变原裁判。

15条执行失败和2条length原样保留；逐题原因/ID见两arm results与metrics。全部80题每arm均真实走选页和QA，未跳题。原数据标注定位问题在0278另行记录，不改数据、不补换样本、不改固定成绩。

## OWN ANALYSIS / 论文表述

可写：“本地实现使用DocMemo预处理的页摘要，并采用legacy SimpleDoc的选页与视觉QA。在固定候选、执行实现与预算的80文档配对摘要交换实验中，本地/官方摘要准确率为60.00%/58.75%，差1.25pp，95%CI[−7.50,10.00]pp；尚未确认摘要资源的独立准确率优势。”

当前仍无法将固定全量优势归到某个已验证的独立方法组件。特别不能写“摘要密度已解释本地提升”或把未执行的plus/verifier、DocMemo记忆模块当作收益来源。按用户要求，本轮停止于本项归因小试，不继续尝试新方法、不扩样、不重跑固定基线。

## QUESTIONS

无执行所需未决问题。统计区间宽，来源归因仍未确认，已明确保留为研究结论。
