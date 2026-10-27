# T043 Report — 完整支持条件下，固定34题未观察到阅读改进空间

- Status: DONE；`PILOT_GATE_FAIL_STOP_CURRENT_RECIPE`。
- 生成代码：`1fd200a9`；生成前冻结plan SHA256：`2fbaf582b65158c9b07b0636b5cf7aadd9cd8964d81de5b0b3ba7ee31ce2629a`。独立审计与源审包准备脚本随后在读取完整判分前提交（`34de10e0`、`351a9d82`），未改冻结生成代码。
- GPU0：2507.576624秒（0.696549 GPU小时，含加载与空闲），进程组和8043端口已认证释放。

## SUMMARY

冻结34题、34份不同物理PDF；A完整8页直接回答、O仅认证支持页、B同8页普通证据笔记、C同8页适用条件/互补证据笔记，standing gpt-6-luna均为**34/34（100%）**。C−B、C−A、O−A均0胜0负；没有可供审核的A错误或C−B修复候选。

探索效果门未过，停止当前笔记代理配方；未运行自然48题确认、未训练、未扩1091。O是特权诊断，未被当成检索方法。第二候选的独立结果见[T044报告](T044_report.md)。

此结果只说明这组已认证支持、主要单页提取题没有观察到剩余准确率空间，不能推论复杂跨页阅读、其他题型或一般训练目标没有空间。

## RESULTS

以下均为完整正式分母，另2道接口题不计准确率。原始来源为`research/results/T043/summary.json`；匿名逐题标签在`per_case.jsonl`。重算用下文CPU分析命令。

| 方法 | 正确/分母 | 准确率 | 执行失败/明确拒答 | 正式生成请求 | 正式输入/输出tokens |
|---|---:|---:|---:|---:|---:|
| A：8页直接回答 | 34/34 | 100% | 0/0 | 34 | 606939 / 4402 |
| O：仅认证支持页，特权诊断 | 34/34 | 100% | 0/0 | 34 | 86365 / 2152 |
| B：同8页＋普通笔记 | 34/34 | 100% | 0/0 | 68 | 1223737 / 13134 |
| C：同8页＋条件/互补核对笔记 | 34/34 | 100% | 0/0 | 68 | 1232853 / 20247 |

所有预定对比（C−B、C−A、B−A、O−A、C−O、B−O）均0胜0负、34持平、净增0、单侧精确McNemar p=1。固定PDF聚类bootstrap区间为[0,0]；全样本差值相同导致退化，**这不是总体真实差异恰为0的证明**。这也不是有代表性的随机题型样本，不能把区间解释为整个benchmark的能力上限。

C/B同页、同调用次数、同中间/终答输出上限，只改变笔记指令。C/A调用次数不等：C两次，A一次。正式C总tokens=1253100，A=611341，比例2.049756；因此本组多读一遍没有观察到准确率回报。O更少页的低成本只描述特权条件，不是可部署选页算法收益。

### 数据与公平性

- 复用T039原48题中**全部34个**既有`SOURCE_CERTIFIED`，不按模型预测或旧分数选择。14个支持认证未知项仍保留在选择收据，未称证据齐全，未补换题。
- 全部34题是LongDocURL开发来源的extract/Understanding；31题单支持页、3题双支持页。A/B/C各8页全部包含既有认证支持集；O共37张支持图。均为原150dpi RGB完整页。
- 34题均为有认证支持的可答题，不包含不可答题；本组不检验不可答识别或拒答校准，0拒答不能当作校准收益。
- 这是条件阅读诊断，A不是重新测量冻结底座661/1091，也不能把这里的100%与该全量60.59%直接相减归因。
- 原问题、原生GT、PDF身份、PNG、代码/配置SHA绑定。模型实际请求只含问题、文档ID、允许的原页及自身生成笔记；未传入GT字段、支持认证说明、旧预测或旧分数。完整wire重建及独立来源检查在结果目录归档。
- Qwen3.5-9B、temperature=.1、top_p=.001、thinking=false；B/C笔记3072，终答16384 tokens；每题各臂共同seed，交错执行。B/C最终保留全部原8页，笔记明确可能出错。
- 原`evaluation/evaluate_responses.py`、gpt-6-luna、temperature=0、max_tokens=512、add_notanswerable=True均未改。相同题/原GT/相同终答才复用判分；不会用代理源审替代standing分数。

### 原页与完整性核验

`independent_wire_audit.json`完整通过：216个生成wire、49个真实裁判响应、全部144条逻辑结果/标签及收据绑定；重建实际payload、终答提取与原evaluator处理，独立复算统计和停止决定。没有只检查摘要表。

全34题源审包的manifest和registered source certificate已绑定。按事前登记规则，错误、修复、退化优先队列包含全部正式题的相应事件，实际队列为0，不能人为制造“真实修复”或将未发生事件记成已证实机制。满分结果另做原页与来源核查，明细和范围见`source_review_docseeker.json`、`source_review_project_context.json`；这类检查不替换standing准确率。

源审知晓问题、原生GT和standing标签，用于检查来源/目标事实相容性及机制解释；不是新的盲测或另一套正确率。

两位审核者分工各17题（并非每题重复双审），共看完37张认证支持PNG及4张额外上下文PNG。所问目标事实与A终答在34题中均相容，未发现可归为A目标答案阅读失败的源见证。输入安全投影重建、49个原裁判响应到144个逻辑标签的映射，以及synthetic正确→1/错误→0均通过。

但终答满分不认证过程可靠：至少13题记录了过程问题，合计18个“题×问题类别”记录，类别可重叠，不是另一套QA错误率。其中10题有明确物理页引用问题；另见C中间算术错误、范围/期间/符号转录、条件断言或笔记内部矛盾。C的一个错误中间计算在最终原图回答中恢复，不能将这种轨迹当作C−B新增正确题。两份源审另保留未核注解、页码体系与源内部口径等不确定性，不强行裁定。原评测没有单独测量这些笔记和引用问题，不能用本组100%声称全部事实链可靠。

### 资源与结清

来源：`research/results/T043/cost_and_release.json`；标准库独立审计脚本`src/t043_cost_audit.py`可重放。

| 范围 | 物理请求 | 输入tokens | 输出tokens | 失败/显式重试/未知usage |
|---|---:|---:|---:|---:|
| 生成（34正式＋2接口，四臂） | 216 | 3356156 | 42171 | 0/0/0 |
| standing判分（正式47、接口2） | 49 | 5855 | 740 | 0/0/0 |
| synthetic连通检查，另列 | 2 | 200 | 49 | 0/0/0 |

144个逻辑判分由49个唯一同题答案目标与95个完全匹配的判分复用支持；生成没有跨臂响应复用。216个生成响应均HTTP200/stop，生成/裁判均0未决。已计量GPU占用含加载和空闲，CPU解析/渲染、代理开发总工时与美元成本未完整计量，不能称研究总成本仅上述GPU或tokens。

共同4 GPU小时、8小时绝对窗口内完成当前停止分支；T044生成/裁判/GPU均0。24条保护记录对应23个唯一路径，原基线合同22项资产及相关evaluator绑定保持SHA/bytes不变，见`research/results/T043_T044/final_baseline_integrity.json`。

### 精确重放

运行目录、原图、原生GT、问题和原始wire保存在`/home/yzx/doct/artifacts/T043/`，不提交git。仓库保留匿名逐题结果、统计、源审元数据、SHA收据与代码。

```bash
# 原冻结生成命令；已完成后不会重新获取GPU或重发已有生成
/home/yzx/doct/artifacts/envs/mpdoc/bin/python -u -m src.t043.runtime run --plan research/results/T043/plan.json
# 完整结果独立重放原judge处理，仅CPU、0 API
/home/yzx/doct/artifacts/envs/mpdoc/bin/python scripts/audit_t043_results.py --plan research/results/T043/plan.json
# 完整分母统计与预登记门
/home/yzx/doct/artifacts/envs/mpdoc/bin/python -m src.t043.analysis --plan research/results/T043/plan.json
# 成本及实时资源释放核验，仅CPU
/home/yzx/doct/artifacts/envs/mpdoc/bin/python -B -m src.t043_cost_audit --output /tmp/T043_cost_and_release_replay.json
# 源审manifest/队列从完整生成与判分重建，0 API
/home/yzx/doct/artifacts/envs/mpdoc/bin/python scripts/prepare_t043_review_packets.py --plan research/results/T043/plan.json --mode packets
# 分工源审元数据汇总，0 API、不生成替代准确率
python3 scripts/summarize_t043_source_reviews.py
```

生成后统一判分使用`python -u -m src.t043.grade run --plan research/results/T043/plan.json --workers 4`。源码data/method的5项、执行器12项CPU检查在生成前通过；T044的13项CPU检查另列于其报告。接口2题四臂全部正常后才进入正式题；不以接口题成绩替代效果判断。

## DEVIATIONS

无冻结科学配置、分母、方法、采样、判分或阈值改变。最初后台启动包装在取得GPU及发送科学请求前退出，后以foreground nohup受管会话启动；没有丢失或额外重发生成。生成、判分、审计和分析由独立supervisor串行衔接，源审包仅在完整判分后开放。

满分后额外分工核查34题原支持页、来源及judge映射，以检查天花板结果；不改变正式分数或扩量门，不按结果另选更难题。自然48题仅完成CPU准备和上下文容量检查，没有生成或判分。

## ANOMALIES

四臂同时满分且差分队列为空是需核查的主要现象。不是通过裁判失败填0、丢样本、按旧正确性选题、响应截断或只留下成功题形成。原评测连通检查包含正确/错误synthetic回答，均按预期处理；正式原raw重放和wire/GT绑定已通过。

## OWN ANALYSIS

1. **本组没有观察到“支持齐全但仍答错”的训练靶点。** A已34/34；O减少干扰也没有增加正确题。该观察不等于模型在所有完整证据任务上没有空间，更不能因易组满分就推出检索必是全量唯一瓶颈。
2. **当前C代理配方没有收益证据。** C/B净增0，真实C−B修复候选0；事前所需净增≥3及≥3源认证修复不可能通过。应停止本配方，不跑已备自然确认，不触发1091，不据此启动训练。
3. **训练目标仍未被实验验证。** 本轮测试未训练reader，只测无训练笔记代理及条件读答诊断；代理配方失败不证伪全部训练方式。下一项投资应先在冻结底座自然错误中找到源认证的完整证据阅读失败，覆盖确实需要多事实组合/作用域区分的题，再比较同监督普通训练。这个后续建议未在本轮自适应开新样本或改阈值执行。

## QUESTIONS

无待确认的本轮执行问题。是否建立更难的自然完整证据诊断群是后续研究选择，不是本次失败后自动换题重试。
