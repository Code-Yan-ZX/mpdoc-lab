# T039 Report — 真实证据交换监督的数据门与选页必要条件诊断

- Status: **PARTIAL / RUNNING**：数据门通过；固定48题的下一阶段正在执行，尚无QA效果结果。
- 数据门核心冻结：`3bf2d70c`；数据结清：`d71653ed`。
- 下一阶段协议：`89fc8e63`；48题身份/时间窗口：`5899fd77`；源映射与编码计划：`4d79f281`。
- 数据阶段GPU、实验生成、裁判、编码、训练均0。代理原页审阅有实际成本，不能称0模型成本。

## SUMMARY

从独立于旧开发PDF的冻结来源选80题/61PDF，CPU挖掘320个真实页候选，按预定顺序双审
前128项。得到66个完整支持集交换对，来自45题/42PDF；同答案异适用性8对/7PDF，
非简单主体年份字面可分16对/14PDF，达到预登记数据门。

53/66对已被BM25或实体年份presence分开，剩余13对也未经过强视觉检索考验。
这只证明少量源认证种子可取得，不能推成QA收益、可救题数、可扩展训练或算法创新。
已按原授权冻结48题/48PDF的强全文检索、同页重读及源认证换页诊断；结果待执行结清。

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

下一阶段已固定48题/48PDF及另外2题/2PDF接口样本：
results/T039/headroom/selection_receipt.json。它们全部是开发诊断。使用未认证题O=R
的严格中性控制，先测C（完整支持认证数）和P（相对强检索确有换页的认证题数）；任一
少于4则按必要条件上界提前停止。只有P至少4才运行三组回答。完整预算、原生GT适配、
裁判和一次门见T039_reader_headroom.md。当前不填写未发生的准确率或净增。

固定48题正支持源审已封存：34题获得双方一致的完整支持集，14题保持未知，其中13题
未满足充分支持条件、1题支持页集合不一致。ROOT从原PDF重渲染37张采用支持页并验证
图像SHA。结果与逐题匿名身份见headroom/oracle_mapping_receipt.json，可由
`python -m src.t039.headroom_oracle`的相同输入复核；输出不可覆盖，重放应使用隔离路径。
这些是来源认证数量，不能解释为可救回题数。源映射锁定之后才启动全文源检索。

已冻结50份PDF的4263个物理页（正式4063、接口200），完整原生BM25与ColQwen2.5
图像检索，尚无完成排名或QA结果。编码启动前独立审计通过，见
headroom/encoder_plan_independent_review.json；启动命令为
`python -m src.t039.headroom_runtime encoder --plan research/results/T039/headroom/encoder_plan.json`。
实际运行由headroom/gpu_sessions.jsonl结算，启动请求本身不等于已完成模型调用。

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
hard-negative监督不能吸收的新信号。下一阶段优先检验强全文检索后是否还存在值得投资
的真实回答修复，避免直接用少量种子启动训练。

若必要条件通过，后续仍需同原页、同源认证标签、同骨干预算的普通pairwise/setwise
训练强对照，以及物理PDF和内容隔离的独立确认。本阶段没有SOTA证据。

## QUESTIONS

无须用户补充的信息；沿已授权的阶段门继续执行。当前报告为运行中快照，待下一阶段
实际停止或完成后更新结论、调用与资源账本。
