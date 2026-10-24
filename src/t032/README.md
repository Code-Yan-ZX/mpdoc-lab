# T032：关系保持的视觉预算分配原型

状态：**DONE，2026-10-25（Asia/Shanghai）。当前联合分配没有正收益。** 确认80题A46、I41、G46、J40题正确；J−I净−1、J−G净−6、J−A净−6，预定继续门全部未过。本轮结束，不扩1091，不在确认集调参。

冻结底座为`sd_docmemo_summary_v1`（**SD + DocMemo页摘要**），对应T029 `s1c0p0`、replica1，见[底座合同](/home/yzx/doct/mpdoc-lab/research/baselines/sd_docmemo_summary_v1.json)。本轮仅改变QA视觉输入；检索、摘要、导航选页与问题相关概述复用冻结记录，A同期重新生成。

正式计划为 [plan.json](/home/yzx/doct/mpdoc-lab/research/results/T032/plan.json)，版本3，SHA256 `6612da606505745e3e3142b35ccfc3940e1b30be0da63221cf09dcbea1a3a96f`。全部352个逻辑结果及判分已完成，[完成审计](/home/yzx/doct/mpdoc-lab/research/results/T032/audit_completed.json)通过，自有GPU服务已释放。v2因输入宽高比技术缺陷在0次裁判时停止并归档；v3四臂全部重跑，不复用v2返回。源码、资源、图像和判分由 `freeze.json`、`grading_freeze.json` 及逐图SHA256绑定，完成后不重新prepare/freeze或修改绑定文件。

| 确认80题 | A | I | G | J |
|---|---:|---:|---:|---:|
| 正确数 | 46 | 41 | 46 | 40 |
| 准确率 | 57.50% | 51.25% | 57.50% | 50.00% |
| 平均QA总token | 10325.85 | 6616.94 | 6158.79 | 6431.58 |
| 平均QA延时，秒 | 54.21 | 71.46 | 63.53 | 66.63 |

G与A点估计相同，但配对7胜7负，79物理PDF簇的95%差值区间为[−8.86,+8.86]百分点，不能称为已证明无损或非劣。G视觉token减少74.55%、QA总token减少40.36%，平均QA延时却增加17.20%。额外MinerU/PDF预处理、历史离线解析和上游摘要/检索未完整重新计时，不能声称端到端提速或总成本下降。完整结果见[正式分析](/home/yzx/doct/mpdoc-lab/research/results/T032/analysis_confirm.json)、[逐题配对表](/home/yzx/doct/mpdoc-lab/research/results/T032/paired_confirm.csv)及[报告](/home/yzx/doct/mpdoc-lab/research/reports/T032_report.md)。

## 已实现的机制

`regions.py` 从选中PDF页、既有布局解析与原生PDF文字建立候选区域和依赖组。表格组连接表体、表头、行标签及附近单位/标题；图形组连接图形、图注和单位。相关性、组权重及关系提取仍为显式规则。算法只把图像及源页/位置描述提供给QA，不将用于构造区域的原生文字作为额外答案输入。

每个区域有一组离散尺寸选项及对应视觉token成本。v3中I/J将内容按源bbox比例缩放，居中补白装入原计费画布，共享概览也等比例；G保留既有统一内容DPI策略。画布满足Qwen的32像素网格和单图最小64视觉token，内容字高由实际内容尺寸计算，不把白边当作放大。低清全页概览也占预算。

| 臂 | 实际决策 |
|---|---|
| A | 原始整页请求，同期重新回答；作为底座参考 |
| I | 依区域相关性×单区域可读性，贪心选择每token边际收益最大的区域或清晰度升级 |
| G | 完整组共同进入；枚举全题统一内容DPI，以组权重排序装入预算，比较可读性总效用 |
| J | 完整组束加入与单区域升级共同作为候选，按组效用增量/token贪心分配各成员清晰度 |

组效用为 `weight(g) × Pθ(all members read correctly)`；任一成员缺少显式crop时为0，概览不算完整crop覆盖。共同可读性输入只有最小/平均字高、覆盖率、成员数及源页归一化距离。J是离散贪心近似，并无全局最优保证。

G/J还采用不同的组搜索策略，不能把J−G解释为只改变组内分辨率；三臂共用校准模型，也不能单凭臂间结果证明学习模型优于规则先验。

I/G/J使用同一候选、可读性模型、概览和描述模板，正式每题上限为 `min(2048, A原视觉token)`。A通常成本更高，不能将A与包装臂称作等预算对照。尺寸离散导致I/G/J实际消耗略有不同，余量单列。

## 原型边界与校准

当前88题中可用的跨页依赖组为 **0**。本轮检验的是多页QA输入中的同页关系及清晰度分配，不能据此声称已实现或证明跨页关系学习。

真实校准只覆盖3份开发文档中的3组同页表格，各4/8/16px字高。原9次纯坐标定位接口失败后，独立v2使用可见成员ID框与白画布，再运行9次；v1原始数据保留且不参与拟合。v2有1条输出截断被排除，最终8条标签（3成功/5失败）拟合固定L2、单调logistic模型，按文档等权，无超参数搜索。标签分别保存完整成员精确转录和行列ID匹配；不是QA正确率。

总校准成本为18请求、8061输入token、1580输出token。留一文档Brier为0.344，校准尚弱；成员数和覆盖率在训练中恒定，未学到这些变量的效应。正式三个包装臂共用 [bounded_model.json](/home/yzx/doct/mpdoc-lab/research/results/T032/calibration_v2/bounded_model.json)：先对缺成员组返回0，再将输入截断到训练范围，避免未观测距离的无限外推。该选择在首次正式QA前固定，不代表校准已有跨文档泛化能力。

## 协议与样本

原1091身份清点后，926题满足基础资格，808题形成关系干预。排除项包括既有19个PDF身份异常、123题选页超过8页、8题无实际QA页、12题无metadata标注、3题PDF旋转。选择不读取旧/新正确性、答案或证据页。

固定开发8题/8个doc IDs/8份物理PDF（multi3、single3、NA2），确认80题/80个doc IDs/79份物理PDF（multi40、single20、NA20）。开发内部PDF SHA无重复，与确认SHA交集为0；确认有两个不同doc IDs对应同一PDF内容。题目分母保持80，统计bootstrap按79个物理PDF SHA簇，见[物理PDF聚类登记](/home/yzx/doct/mpdoc-lab/research/protocols/T032_physical_pdf_clusters.md)。总计352个四臂逻辑QA结果；同一题若完整请求字节与全部参数相同，共享一个本轮真实响应，仍保留各臂逻辑结果与分母。物理调用成本去重，历史响应不复用。

首次正式QA前登记的修订：

- [校准接口修正](/home/yzx/doct/mpdoc-lab/research/protocols/T032_calibration_interface_repair.md)：保留v1，新增v2，校准总18≤24。
- [可读性外推边界](/home/yzx/doct/mpdoc-lab/research/protocols/T032_readability_domain.md)：冻结逐项范围截断包装器。
- [预算干预门](/home/yzx/doct/mpdoc-lab/research/protocols/T032_budget_activation.md)：只看开发输入计划，从8192/4096/2048中选出能使至少4/8题I/J不同的最高上限，得到2048；未以准确率选预算。8192产物单独归档。

v2开始生成但裁判仍为0时，固定输入审查发现I/J存在非等比重采样，按[宽高比修复协议](/home/yzx/doct/mpdoc-lab/research/protocols/T032_aspect_repair.md)停止旧版，只修内容缩放/补白和对应字高计算。候选bbox、区域角色、权重、校准、预算及优化器不改；88个身份与全部四臂重新冻结为v3。

v3确认输入中I/J不同69/80、G/J不同80/80；平均视觉token分别为I1949.925、G1933.7125、J1946.7125，A7597.8375。I/G/J完整非平凡组分别93/145/95，内容宽高比变化超过10%的crop三臂均为0。上述仅为输入机制统计，不是QA收益。

旧v2保存70次物理QA发起、68次返回、2次中断/未知和70条逻辑结果，0次裁判；已知返回成本为528532总token，2次未知usage不按0处理。v3有340次物理QA、352逻辑结果（12次同请求共享）；连同旧70次QA和18次校准，累计428次生成、已知3078630总token下界，未重置448上限。

standing judge实际300次请求、352逻辑判分：28条执行失败计0，324条非失败判分中24次同题同预测共享，裁判共83915 token、0未知/0截断。GPU累计旧5328.908秒+v3 12439.241秒=17768.149秒（4.9356小时），低于累计6小时且已释放。来源见[generation_cost_audit.json](/home/yzx/doct/mpdoc-lab/research/results/T032/generation_cost_audit.json)、[judge_cost.json](/home/yzx/doct/mpdoc-lab/research/results/T032/judge_cost.json)。

## 复核与运行入口

从仓库根目录使用研究环境：

```bash
cd /home/yzx/doct/mpdoc-lab
T032_PY=/home/yzx/doct/artifacts/envs/mpdoc/bin/python
```

当前可执行的只读检查及CPU测试：

```bash
"$T032_PY" -m src.t032.runtime status
"$T032_PY" -m src.t032.runner check --split all
"$T032_PY" -m src.t032.grade check --split all
"$T032_PY" -m src.t032.audit_completed
"$T032_PY" -m src.t032.case_analysis
"$T032_PY" -m unittest src.t032.test_regions src.t032.test_calibrate -v
```

当前v3计划的输入统计、宽高比与校准域可只读重算：

```bash
"$T032_PY" -m src.t032.inspect_inputs summary \
  --compare-reference research/results/T032/intervention_summary.json
"$T032_PY" -m src.t032.audit_aspect \
  --compare-reference research/results/T032/aspect_audit.json
"$T032_PY" -m src.t032.audit_domain \
  --compare-reference research/results/T032/readability_domain_audit.json
```

这些命令默认只输出JSON，不发模型请求、不读预测/裁判；`--output`仅接受不存在的新路径，已有文件会被拒绝覆盖。`summary`检查源页、实际预算、统一内容DPI、完整组与I/G/J处理差异。

`inspect_inputs budget-probe`是历史预算选择入口。`dev_budget_probe.json`对应v2的首次QA前选择，不能拿当前v3重算结果与该旧参考做`--compare-reference`；v3沿用2048而不重新择优。精确重现旧选择须使用归档绑定的旧源及隔离目录。

准备阶段入口如下。这里记录本轮的调用方式，**不要对当前冻结目录重跑**。独立复现实验须先登记新的结果与图像根目录；runtime/drive以及图像路径含固定T032目录，不能只换一个`--output`就视为隔离运行。

```bash
"$T032_PY" -m src.t032.prepare inventory --regions --workers 6
"$T032_PY" -m src.t032.prepare select --dev 8 --confirm 80 --seed 20261024
"$T032_PY" -m src.t032.prepare prepare --version 3 --budget 2048 \
  --readability-model research/results/T032/calibration_v2/bounded_model.json
"$T032_PY" -m src.t032.prepare freeze
```

校准stage具有独立的prepared、视觉审批、freeze、request journal及labels。v1的`calibrate prepare`、v2的`calibration_marked`只生成技术输入；`calibrate collect`才发请求，并要求冻结源/图像哈希和批准组ID一致。存在未决请求时拒绝自动重发。重新校准必须使用新stage和新freeze，不覆盖现有18条记录。

使用已有标签可在**事先指定的全新目录**复核CPU拟合，不需重新请求VLM：

```bash
# T032_NEW_STAGE必须是另行建立的空目录，不能指向现有stage。
"$T032_PY" -m src.t032.calibrate fit \
  --labels research/results/T032/calibration_v2/labels.jsonl \
  --allowed-docs research/results/T032/calibration_v2/allowed_dev_documents.json \
  --forbidden-docs research/results/T032/calibration_v2/forbidden_confirm_documents.json \
  --out "$T032_NEW_STAGE/model.json"
```

以下是本轮已经执行的driver入口，现已完成，**不应再次启动服务、生成或裁判**。历史流程为：

```bash
"$T032_PY" -u -m src.t032.drive
```

driver依次执行开发接线门、确认生成、standing judge与确认分析。以下分阶段命令用于说明既有结果来源；只读复核优先使用上面的audit入口，不覆盖完成产物：

```bash
"$T032_PY" -m src.t032.runner run --split dev --workers 2
"$T032_PY" -m src.t032.runner run --split confirm --workers 2
"$T032_PY" -m src.t032.grade grade --split all --workers 4
"$T032_PY" -m src.t032.analysis --split confirm --bootstrap 10000
```

服务通过 `runtime serve` 启动，`runtime stop` 只管理身份匹配的自有进程。本轮使用GPU0、端口8032、131072上下文、最多2并发；累计6小时上限包括旧版，现已自动释放且无残留自有进程。生成无自动重试。裁判沿用未修改的 `evaluation/evaluate_responses.py`，gpt-6-luna、temperature0、512输出，包含不可答题；最终没有未决裁判。

## 产物位置

| 内容 | 位置 |
|---|---|
| 样本、输入计划、冻结资源 | `research/results/T032/{selection,plan,freeze,grading_freeze}.json` |
| 校准原始/修正stage | `research/results/T032/calibration/`、`calibration_v2/` |
| QA/裁判逻辑结果与durable调用记录 | `research/results/T032/arms/`、`requests.jsonl`、`logical_aliases.jsonl`、`judgments.jsonl`、`judge_requests.jsonl` |
| 正式v3图像、压缩HTTP请求/响应、完整trace | ART的`prepared_v3/`和`run_v3/arms/`；服务日志为`server_v3.log` |
| 已停止的v2 | `research/results/T032/aborted_v2/`及`prior_attempts.json`；大raw仍为旧ART的`arms/`，图像为`prepared_v2/` |
| 首次QA前的8192输入版本 | `research/results/T032/pre_call_versions/`及ART的`prepared/` |
| 确认分析、配对表及报告 | `research/results/T032/analysis_confirm.json`、`paired_confirm.csv`、`research/reports/T032_report.md` |
| 完成审计、病例分解和实际成本 | `audit_completed.json`、`case_analysis.json`、`generation_cost_audit.json`、`judge_cost.json`（均在结果目录） |

主比较J−I为2胜3负、J−G为3胜9负，参考J−A为4胜10负。79个物理PDF簇bootstrap区间见报告；题级McNemar/Holm依赖独立性假设，不能代替簇内依赖处理。预定继续门J−I净至少3题、J−A净至少2题、J−G为正均未过，结束当前配方。

该负结果约束当前规则区域、3表8标签校准与贪心组合，不否定整个研究方向；也不能把G的效率点估计包装成联合分配已成立。本轮只有单一模型和已反复开发数据集，0跨页依赖组，未证明独立泛化、非劣或端到端速度收益。
