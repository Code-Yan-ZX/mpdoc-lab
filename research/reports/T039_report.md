# T039 Report — 真实证据交换监督的数据门与选页必要条件诊断

- Status: **DONE / SOURCE_SWAP_OPPORTUNITY_INSUFFICIENT**：数据门通过；固定48题的强源检索必要条件门失败，按协议停止。
- 数据门核心冻结：`3bf2d70c`；数据结清：`d71653ed`。
- 下一阶段协议：`89fc8e63`；48题身份/时间窗口：`5899fd77`；源映射与编码计划：`4d79f281`。
- 检索代码：`cf9cdbd0`；分析代码：`93691880`。实际文件级SHA见编码freeze与结果收据。
- GPU 1：**1177.925447秒（19.632091分钟）**，已结清并释放。实际QA、裁判、训练均0。
- 数据阶段GPU与实验模型调用均0；后续实际编码4263页、50查询。代理审阅与开发成本另计，不能称0模型成本。

## SUMMARY

从独立于旧开发PDF的冻结来源选80题/61PDF，CPU挖掘320个真实页候选，按预定顺序双审
前128项。得到66个完整支持集交换对，来自45题/42PDF；同答案异适用性8对/7PDF，
非简单主体年份字面可分16对/14PDF，达到预登记数据门。

53/66对已被BM25或实体年份presence分开。随后在固定48题/48PDF上锁定正支持映射：
34题双审认证、14题未知。全PDF BM25＋ColQwen检索已完整包含其中31题的认证支持集，
只有3题产生认证换页机会，低于预登记的4题必要门，停止本配方。

未执行QA、裁判或训练，不能报告准确率、可救回题数或实际证据修复数量。上述66对
数据审计与34题支持覆盖是不同统计单位；本结果不否定14题未知样本或整个选页方向。

## RESULTS

下表均为数据门审计量，不是准确率。

| metric | value | n | source file | command |
|---|---|---|---|---|
| 冻结开发cohort | 80题/61PDF | 80 | results/T039/selection_receipt.json | `python -m src.t039.data` 的原调用见选择收据 |
| 全物理页/原生文字可用页 | 5292/5237 | 61PDF | results/T039/mining_summary.json | 原命令见 mining_execution.json |
| 待审候选 | 320 | 每题4项 | results/T039/mining_summary.json | 同上；候选不自动标负 |
| 实际双审 | 前128项，256独立记录 | 全320项 | results/T039/source_progress_prefix128.json | 下方审计重放命令 |
| 完整支持交换认证 | 66对/45题/42PDF | 128已双审 | 同上 groups.certified | 同上 |
| 同答案异适用性 | 8对/7题/7PDF | 66认证 | 同上 groups.same_answer | 同上 |
| 非简单主体年份字面可分 | 16对/14题/14PDF | 66认证 | 同上 groups.nonlexical | 同上 |
| 两子集交集 | 1对/1PDF，且BM25分开 | 66认证 | 同上 groups.same_answer_and_nonlexical | 同上 |
| BM25 / presence / 二者至少一个分开 | 51 / 26 / 53对 | 66认证 | 同上 cheap_controls | 同上 |
| 两廉价控制均不分开 | 13对/10题/8PDF | 66认证 | 同上；控制均可测 | 同上 |
| 同答案子集内两廉价控制均不分开 | 1对/1PDF | 8同答案对 | 同上 groups.same_answer | 同上 |
| 未知 | 62已双审 + 192未双审 = 254 | 320候选 | 同上 coverage | 同上；不把未知算负例 |
| ROOT独立原页重渲染 | 66对涉及127物理页，通过 | 全计入认证 | results/T039/review_batch04_render_replay.json | `python -m src.t039.verify_renders`，输入见收据 |
| 独立完整重放及底座保护 | PASS，22保护资产未变 | 四批审计/245文件绑定 | results/T039/data_gate_independent_review.json | 原时点audit重放及哈希命令见该收据 |

复算数据门（不重新判断来源语义）：

```bash
/home/yzx/doct/artifacts/envs/mpdoc/bin/python -m src.t039.summarize_source_progress \
  --audit research/results/T039/review_batch04_audit.json \
  --execution research/results/T039/review_batch04_execution.json \
  --packet-manifest /home/yzx/doct/artifacts/T039/review_packets/packet_manifest.jsonl \
  --provenance research/results/T039/review_batch01_provenance.json \
  --provenance research/results/T039/review_batch02_provenance.json \
  --provenance research/results/T039/review_batch03_provenance.json \
  --provenance research/results/T039/review_batch04_provenance.json \
  --output /tmp/T039_source_progress_replay.json
```

数据门正式审计完整argv保存于review_batch04_execution.json；应保持其中原as-of时间，
输出可改临时路径。所有候选、原页、标签、独立语义记录位于artifacts/T039，仓库只存
身份、哈希和审计决定。来源版本、题面资格、去重及4PDF/5题的旧机器指纹接触披露见
T039_real_evidence_supervision.md与cohort_selection_freeze.json，不能称完全零接触。

数据源审成本：前128项各审阅者分别实际覆盖233与235张不同物理页；批次2–4可测
审阅区间合计3624.86944 reviewer-seconds。首批精确开始时刻未记录，完整总时间、
代理LLM/vision tokens与价格未知，不能用上述部分区间冒充完整成本。ROOT重渲染是机械
验证，不自动证明语义正确；两位源审均有原页依据，互不看对方结论。成本可由同一
source_progress_prefix128.json的costs与reviewer_page_unions复算。

必要条件诊断固定48题/48PDF，另2题/2PDF仅为接口预留；全部是开发文档。按原冻结80题
的question-only顺序取不同PDF，不按来源认证、检索排名或错误替题。源映射先于任何
排名锁定；两个源审均允许使用官方答案线索，不称答案盲审。详细规则见
T039_reader_headroom.md，身份见headroom/selection_receipt.json。

| 必要条件诊断量 | 实际结果 | 来源与复算 |
|---|---|---|
| 正式分母 / 接口预留 | 48题/48PDF；另2题/2PDF | headroom/selection_receipt.json |
| C：双审完整正支持认证 | 34题；未知14题 | headroom/oracle_mapping_receipt.json |
| 未知原因 | 13题未满足充分支持；1题支持页集合不一致 | 同上逐题元数据 |
| ROOT原PDF支持页重渲染 | 37物理页，全通过 | 同上 original_render_replay |
| 全文检索覆盖 | 50PDF，4263物理页；正式4063、接口200 | headroom/retrieval_index.json |
| 基线完整包含认证支持集 | 31/34题 | headroom/opportunity.json逐题页集合 |
| P：实际发生认证换页 | **3/48题**，必要门要求至少4 | 同上；下方analyze命令 |
| QA效果 / 真实新增证据修复 | **未测 / 未审（null）** | headroom/result_summary.json |
| 实际实验调用 | 1次编码模型加载、4263页编码、50查询编码；0 QA/裁判/训练 | headroom/execution_closeout.json |
| GPU实际占用 | 1177.925447秒，单次会话，全部释放 | headroom/gpu_sessions.jsonl；下方closeout命令 |
| 保护资产 | 22项SHA与长度未变 | headroom/execution_closeout.json；独立终审 |

基线使用全原生文字BM25与全物理页150dpi RGB ColQwen2.5图像检索，固定RRF60，最多
8页；不是限候选池检索。O将已认证支持集纳入，再按同一基线排名补满页预算；R使用
原基线页，O/R seed相同且完全相同请求复用物理响应。14题未知严格O=R。P=3意味着
本固定方案最多只有3题能够因O/R输入变化而产生不同结果，无法达到O−R净增至少4的
继续门。因此在QA前停止，而不是测得QA无收益。3题换页机会也不等于3项真实缺事实
或可救回：基线页仍可能存在等价支持，本轮没有做事后修复源审。

编码实际命令（已完成，**无需重跑GPU**）：

```bash
/home/yzx/doct/artifacts/envs/mpdoc/bin/python -m src.t039.headroom_runtime encoder \
  --plan research/results/T039/headroom/encoder_plan.json
```

纯CPU复算最终门与成本，输出到新路径：

```bash
/home/yzx/doct/artifacts/envs/mpdoc/bin/python -m src.t039.headroom_analyze \
  --opportunity /home/yzx/doct/artifacts/T039/headroom/reader/opportunity.json \
  --output /tmp/T039_headroom_result_replay.json
/home/yzx/doct/artifacts/envs/mpdoc/bin/python -m src.t039.headroom_closeout \
  --as-of 1792953026.5662515 --output /tmp/T039_headroom_cost_replay.json
```

原始全页分数、排名、渲染、源映射与各自SHA在artifacts/T039/headroom；仓库的
opportunity.json和retrieval_index.json是仅身份/页号/哈希的元数据副本。完整排名与P
的独立重放、成本与22保护资产复核见headroom/final_independent_review.json。
阅读与判分实现已经通过CPU测试和独立审计，但实际请求清单、QA服务、裁判及训练
均未启动，不把未用代码的测试算作正式效能证据。

阶段从01:36:51（+08）启动到编码GPU释放经过3089.097216秒；截至上述成本收据为
3215.444224秒，包含准备而非仅推理，均在24小时上限内。正支持审阅的新确认区间
合计956.287565 reviewer-seconds；两人分别使用75/76张原页，其中各6张新查看、
69/70张复用。区间之和不是阶段墙钟；旧查看成本保留在数据阶段，代理tokens、价格
和完整开发成本未知，不能用GPU账本代替总投入。

## DEVIATIONS

数据选样前，087072a4曾将T038的“最多80题”误写成必须80题，在选样和开标签之前已
恢复为≤80且≥40PDF（51018407）。实际选80题，不因认证结果补样。

ROOT的临时第五批续审上界脚本把三态字符串与布尔True比较，错误声称第四批同答案
上界为0，进而授权129–160。审阅者指出类型错误后立即撤回；实际完整同答案上界为1，
前128项合并后已达8。冻结audit.py不受影响，原记录未修改。撤销前一名审阅者查看了
129–132的9张原页（相对前128项仅4张新页），未写入判断；另一名零额外接触。额外查看
不计入门槛，源成本保留；不能把前128项的早停描述成从未接触其后任何材料。

全部授权、撤销、暂停/接触收据与独立重放保留在review_batch05_*及
data_gate_independent_review.json。数据门在规定时间内按原条件通过，不调整门槛。

## ANOMALIES

存在问题主体/年份/预算状态与官方标注范围不一致、参考页不充分、候选本身提供等价
支持以及审阅支持集不一致的情况；均保留未知。未修改官方标签，也未用代理判断QA正误。
未知不是来源负例，源认证不是答题判分。

## OWN ANALYSIS

数据门通过的含义有限：同答案8对实际只有7份文档，其中7对被廉价相关性或presence
分开；同答案与非字面子集仅交1对，而且该对BM25仍能分开。当前不足以声称找到了普通
hard-negative监督不能吸收的新信号。

本轮补充证据是：在固定48题中的34题可靠支持映射上，普通全文源检索已包含31题的
认证支持集。剩余3题换页机会不足以满足本配方的一次性继续门，因此**关闭当前小试
配方，不进入训练或扩大确认**。这支持降低当前投资优先级，不能推成所有证据交换
监督无效，更不能把14题未知抹掉后声称测完了完整oracle潜力。

未得到自动选页算法增益或SOTA证据。若将来另立配方，仍需同原页、同源认证标签、
同骨干预算的普通pairwise/setwise强对照，以及物理PDF和内容隔离的独立确认；本轮
不通过调低门槛、补挑题或改页预算继续。

## QUESTIONS

无。已按预登记必要条件门结束本轮，全部实验进程释放。
