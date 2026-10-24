# T032 Report — 关系保持的视觉预算分配真实小试

- Status: DONE
- 登记日期：2026-10-24（Asia/Shanghai）
- 完成日期：2026-10-25（Asia/Shanghai）
- 正式代码身份：以`research/results/T032/freeze.json`中的逐文件SHA256为准；旧v2绑定源单独归档。
- GPU / wall time：GPU0自有服务已释放，v3占用12439.241秒；含旧版累计17768.149秒（4.9356小时），低于6小时上限。
- 正式计划：version3，SHA256 `6612da606505745e3e3142b35ccfc3940e1b30be0da63221cf09dcbea1a3a96f`。

## SUMMARY

**当前联合分配J没有观测到正收益。** 确认80题中，A46、I41、G46、J40题正确；J−I净−1、J−G净−6、J−A净−6，三项预定继续门全部未通过。本轮完成交付并停止，不扩展1091，不在确认集调参。

冻结底座为`sd_docmemo_summary_v1`（SD + DocMemo页摘要），对应T029 `s1c0p0`、replica1，身份及资产见[底座合同](/home/yzx/doct/mpdoc-lab/research/baselines/sd_docmemo_summary_v1.json)。本轮固定其真实选页与导航概述，仅修改QA视觉输入；A同期重新生成，历史全量结果不进入本轮分母。

全部352个开发/确认四臂逻辑结果及判分完成，[完成审计](/home/yzx/doct/mpdoc-lab/research/results/T032/audit_completed.json)通过。确认80题/80个doc IDs/79份物理PDF，与开发8题/8份物理PDF按SHA隔离。v2渲染缺陷在0次裁判时停止并保留成本，v3四臂全部重新生成，不复用旧返回。

## METHOD AND SCOPE

| 臂 | 干预 |
|---|---|
| A | 冻结底座的原始整页请求，同期重新回答 |
| I | 相同候选，独立区域相关性×单区域可读性，按边际收益/token分配 |
| G | 完整依赖组装入预算，全题所有crop采用同一目标内容DPI |
| J | 共同可读性加权组效用，贪心比较完整组束与各成员清晰度升级 |

I/G/J共享候选、位置描述、低清概览及同一有界校准模型。组成员缺少显式crop时组效用为0；概览不算完整组crop覆盖。区域、组权重及关系抽取仍为布局/PDF规则，J为离散贪心近似。QA不接收额外原生转录。

候选提取使用既有MinerU布局缓存和原生PDF文字，属于本方法的额外预处理资源，三种包装臂共享。此次没有重新测量完整离线解析、上游摘要和检索成本；视觉token、QA token及共享服务时长均为各自阶段的实际量，不能等同于端到端总成本下降。

三臂共用校准模型，因此臂间差异检验分配策略，不能单凭J胜出证明学习模型本身优于规则先验。G按组权重装入并枚举全题统一DPI，J搜索组束与成员升级，J−G同时包含搜索策略差异，不能只归因于组内分辨率。

正式视觉预算为每题`min(2048,A原视觉token)`；A为原始全页参考，成本通常更高。I/G/J实际消耗因网格、单图最小面积和离散选项略有不同。v3的I/J按源bbox比例缩放内容、在原计费画布内居中补白，共享概览也等比例；G统一内容DPI策略不变。实际内容字高与DPI独立记录，不能按画布尺寸冒充放大。

88题实际可用跨页依赖组为 **0**；开发24个、确认355个非平凡组均属本原型的同页关系。multi是问题metadata分层，并不代表抽取器建立了跨页依赖。本轮不检验已学会的跨页关系能力。

## SAMPLES AND CALIBRATION

无正确性信息的清点得到926个基础合格身份、808个可干预身份。排除19个既有PDF身份异常、123个原选页超过8页、8个无实际QA页、12个无metadata标注及3个旋转PDF身份，保留完整排除记录。固定hash种子`20261024`。

| 划分 | 题数 / doc IDs / 物理PDF数 | multi | single | NA |
|---|---:|---:|---:|---:|
| 开发 | 8 / 8 / 8 | 3 | 3 | 2 |
| 确认 | 80 / 80 / 79 | 40 | 20 | 20 |

静态SHA核对发现，确认题`mmlb-0989`（single，`SAO-StudentSupport_Guidebook-Content.pdf`）与`mmlb-0552`（NA，`StudentSupport_Guidebook.pdf`）是同一手册的相同PDF内容。开发8份SHA无重复，与确认SHA交集为0。题目和四臂分母仍为80，不合并或替换样本；bootstrap按79个物理PDF SHA簇聚类，而非80个文件名。登记见[物理PDF聚类协议](/home/yzx/doct/mpdoc-lab/research/protocols/T032_physical_pdf_clusters.md)。

区域选择、校准和预算干预门不使用QA答案、GT页或旧正确性。数据源为[selection.json](/home/yzx/doct/mpdoc-lab/research/results/T032/selection.json)及[inventory_regions.json](/home/yzx/doct/mpdoc-lab/research/results/T032/inventory_regions.json)。

校准仅用ISEP、PI algorithms、STEPBACK三份开发文档中的三组真实表格，由代理核对源图与原生文字的行列对应，没有独立人类标注；各取4/8/16px字高。初版9请求的坐标定位失败保留而不拟合；v2增加可见ID框且保持实际低清内容，9请求中1条输出截断排除，8条有效标签为3成功/5失败。标签是完整精确转录与行列ID匹配，二者分别保存，不是QA评分。

固定L2、单调logistic按文档等权拟合，未搜索超参数。留一文档Brier=0.34388、log loss=0.95703，局部校准较弱；覆盖率和成员数恒定，相关效应未被学到。正式模型对输入按训练范围截断，缺成员在截断前返回0；3份同页表格的标记转录探针不能外推为图形/跨页理解能力。

校准总成本：18次VLM调用，8061输入token、1580输出token、9641总token。原失败接口也计成本。复核依据为`calibration*/labels.requests.jsonl`、原始`labels.jsonl`以及[校准摘要](/home/yzx/doct/mpdoc-lab/research/results/T032/calibration_v2/summary.json)。

## FROZEN INPUT CHECKS

以下均由[intervention_summary.json](/home/yzx/doct/mpdoc-lab/research/results/T032/intervention_summary.json)计算，未读取新预测或裁判分数。

当前v3只读复算命令为`python -m src.t032.inspect_inputs summary --compare-reference research/results/T032/intervention_summary.json`，宽高比与输入域另由`audit_aspect`、`audit_domain`核对。`dev_budget_probe.json`是v2首次QA前的历史预算选择，不可用当前v3算法与该旧参考做compare；v3沿用2048而未重新择优。

| 确认输入统计（80题） | A | I | G | J |
|---|---:|---:|---:|---:|
| 平均实际视觉token | 7597.8375 | 1949.9250 | 1933.7125 | 1946.7125 |
| 平均图像数 | 3.875 | 20.250 | 17.088 | 19.738 |
| 完整非平凡组总数 | 不适用：整页 | 93 | 145 | 95 |
| 完整跨页组总数 | 不适用：整页 | 0 | 0 | 0 |
| 预算超限 | 不适用：原始参考 | 0 | 0 | 0 |
| 内容宽高比变化>10%的crop | 不适用：整页 | 0 | 0 | 0 |

确认集I/J输入不同69/80，G/J不同80/80；开发集分别为7/8和8/8。组覆盖并未显示J明显多于I，不能仅凭输入差异推断算法收益。v3三臂内容宽高比均只剩像素取整误差，旧非等比形变不再作为当前G/J差异的解释；G/J搜索策略仍不同，不是纯分辨率单因素对照。

### 校准域与输入定性核对（未读预测/分数）

对当前v3完整非平凡组的原始特征复算发现，至少一项超出训练范围的比例为I 92/93、G 139/145、J 95/95。J的成员数为2–7，校准固定3；归一化距离为0.01890–0.22673，训练仅0.05189–0.09131。J中89/95组的平均字高高于训练上界。上越不等于读取失败，但这些输入不能声称已经校准；范围截断只限制数值外推。详见[输入域审计](/home/yzx/doct/mpdoc-lab/research/results/T032/readability_domain_audit.json)，复算入口为`python -m src.t032.audit_domain --compare-reference research/results/T032/readability_domain_audit.json`。

以下定性审查针对**已停止的v2**：确认身份按sample_id排序固定前3题0002/0008/0027，未读取预测或判分，旧源页与旧实际图像位于ART的`audit_inputs/`。未见裁空或串页，但发现以下方法局限；不是总体质量比例或QA归因：

- 0002的`p5_r002`为MinerU文字候选，原bbox与实际crop一致，却在右边界截断“Asians”。这属于候选边界不足，不是PDF坐标错位。
- 0008表格/柱图与原页位置对应；表头与行标签角色仍是几何分块，包含部分数据行/数值，并非精确结构识别。
- 0027的旧p7大图直接拉伸至256×256，且低于该页512×384概览，截图小字难读；v3已修为256×196内容、256×256画布，不再非等比拉伸。字高代理不能代表细字、p12装饰人像条与附近文字被规则连组的局限仍保留。

v3只修复已确认的渲染比例缺陷，候选bbox截字、角色粗糙及关系规则均未修改。当前[宽高比审计](/home/yzx/doct/mpdoc-lab/research/results/T032/aspect_audit.json)绑定v3计划，三臂超过10%/25%的crop均为0；旧审计完整保存在`aborted_v2/`，不能混作当前输入统计。

## STOPPED V2 COST

旧版在0次裁判时停止，所有返回排除于正式v3准确率，A/I/G/J均重新真实生成。[prior_attempts.json](/home/yzx/doct/mpdoc-lab/research/results/T032/prior_attempts.json)固定旧成本与服务收据：70次物理QA发起，68次返回，2次中断/usage未知，保存70条逻辑结果（含2条共享别名）。已知返回消耗371200输入、157332输出、528532总token；两条未知usage不能当0。

旧服务占用5328.908秒计入累计GPU6小时，限额没有重置。新版340次物理QA加旧70QA、18校准，累计428次生成，低于448上限；正式收益分母只使用v3。

## RESULTS

正式来源为[analysis_confirm.json](/home/yzx/doct/mpdoc-lab/research/results/T032/analysis_confirm.json)、[逐题配对表](/home/yzx/doct/mpdoc-lab/research/results/T032/paired_confirm.csv)及通过的[完成审计](/home/yzx/doct/mpdoc-lab/research/results/T032/audit_completed.json)；[独立数值复核](/home/yzx/doct/mpdoc-lab/research/results/T032/independent_statistics_review.json)的396项检查一致。判分沿用原standing evaluator和gpt-6-luna，没有自行重判或改prompt。

| 确认集指标 | A | I | G | J |
|---|---|---|---|---|
| 正确题数 / 80 | 46 | 41 | 46 | 40 |
| 准确率 | 57.50% | 51.25% | 57.50% | 50.00% |
| 终答抽取失败，按协议计0 | 6 | 7 | 7 | 6 |
| 其中输出截断 | 1 | 4 | 2 | 3 |
| 平均视觉token | 7597.84 | 1949.93 | 1933.71 | 1946.71 |
| 平均QA输入token | 8918.39 | 4686.69 | 4450.79 | 4644.66 |
| 平均QA输出token | 1407.46 | 1930.25 | 1708.00 | 1786.91 |
| 平均QA总token | 10325.85 | 6616.94 | 6158.79 | 6431.58 |
| 平均QA延时，秒 | 54.21 | 71.46 | 63.53 | 66.63 |

终答抽取失败除上述截断外，包含navigation输出及分析标签闭合等格式错误；没有将它们从80题分母删除。各臂token/延时为逻辑模型暴露；相同请求物理计费仅一次，见成本段。

| 配对比较 | 胜 / 负 | 净正确题 | 准确率差，百分点 | 79簇bootstrap 95%区间，百分点 | 题级McNemar p | 主两比较Holm p |
|---|---:|---:|---:|---|---:|---:|
| J−I（主） | 2 / 3 | −1 | −1.25 | [−7.32, +3.80] | 1.0000 | 1.0000 |
| J−G（主） | 3 / 9 | −6 | −7.50 | [−16.25, 0.00] | 0.1460 | 0.2920 |
| J−A（参考） | 4 / 10 | −6 | −7.50 | [−16.46, +1.25] | 0.1796 | 不适用 |
| G−A（参考） | 7 / 7 | 0 | 0.00 | [−8.86, +8.86] | 1.0000 | 不适用 |

bootstrap固定10000次，以79个物理PDF为簇，保留同PDF问题并按题目加权。题级McNemar依赖题目独立假设，Holm不消除簇内依赖，故p值仅作参照。区间包含0不能证明等效；G与A同为46题只是点估计相同，没有预设非劣界，也没有证明无损或非劣。

| 分层正确数 | A | I | G | J |
|---|---:|---:|---:|---:|
| single，20题 | 16 | 15 | 15 | 14 |
| multi，40题 | 22 | 17 | 21 | 16 |
| NA，20题 | 8 | 9 | 10 | 10 |

J相对G的净损失主要出现在multi（−5题），single为−1题，NA相同；NA的局部改善没有转成总体收益。预定继续门J−I≥3、J−A≥2、J−G>0均失败。

### 失败贡献与病例边界

[case_analysis.json](/home/yzx/doct/mpdoc-lab/research/results/T032/case_analysis.json)仅复用standing标签，未增加裁判；按固定sample_id顺序保留胜负病例、图像路径和暴露成本。

- J−I：双方均正常终答时1胜2负，涉及一方终答失败时1胜1负。不能把净−1全归因于格式。
- J−G：3次胜出均发生于G终答失败，9次损失全部发生于双方正常终答。因此当前数据没有支持“正常回答时联合策略更好”。其中9个损失病例J输入token均高于G，7个视觉token也更高，更多输入并未保证正确。
- J−A：双方正常终答时2胜9负，失败相关2胜1负。低成本输入仍可能丢失回答所需的信息，但这些计数不能单独定位到读取、组选择或推理中的某一步。

完整crop组不是语义正确或共同可读的证明。J相对G新增15个完整组、失去65个，最终95对145个；这是选择结果的描述，不是失败的因果证据。所有病例保留，不按病例调参或重新选确认题。

[固定四例源图核对](/home/yzx/doct/mpdoc-lab/research/results/T032/qualitative_cases.md)及[逐图记录](/home/yzx/doct/mpdoc-lab/research/results/T032/qualitative_cases.json)进一步限制解释：0117的胜出来自I输出截断，0296胜出时J反而缺少更多图表detail；0152/0240可见选区取舍，但概览仍含原页，0240计0直接来自终答解析失败。不能把这些病例重述为“更清晰所以答对”或“漏裁某图导致答错”的因果证明。

### 成本与效率解释

G相对A平均视觉token减少74.5492%、QA输入token减少50.0943%、QA总token减少40.3556%，但平均QA延时从54.21秒增至63.53秒（+17.1994%）。共享GPU、两并发下的延时仅为本轮描述，未观测到速度收益。额外布局解析、候选构建与历史摘要/检索未完整重新计时，不能据此声称端到端计算或总成本下降。

| 阶段（含开发与确认） | 物理请求 | 已知总token | 备注 |
|---|---:|---:|---|
| 旧v2中止QA | 70 | 528532 | 68次返回，另2次usage未知 |
| 真实校准，两stage合计 | 18 | 9641 | 只计一次，训练实际用8标签 |
| 正式v3 QA | 340 | 2540457 | 352逻辑结果，12次同请求共享 |
| 生成合计 | 428 | 3078630下界 | 仍有旧2次usage未知；448上限未重置 |
| standing judge | 300 | 83915 | 352逻辑判分，0未知/0截断 |

v3 QA物理输入1937099、输出603358 token；逻辑暴露合计2593914 token，不能将共享响应重复计为物理费用。新裁判300次实际请求覆盖324条非失败逻辑判分（24次同题同预测共享），另28条执行失败按协议记0；裁判输入75221、输出8694 token，调用窗口421.810秒。

GPU自有服务已释放，无存活子进程或残留自有进程组。旧5328.908秒+v3 12439.241秒=累计17768.149秒（4.9356小时），低于6小时上限；并发请求耗时之和不是服务占用时间。成本来源为[generation_cost_audit.json](/home/yzx/doct/mpdoc-lab/research/results/T032/generation_cost_audit.json)和[judge_cost.json](/home/yzx/doct/mpdoc-lab/research/results/T032/judge_cost.json)。

## DEVIATIONS / AMENDMENTS

以下1–5项在首次正式QA前固定，未按确认正确率选择：

1. [校准接口修正](/home/yzx/doct/mpdoc-lab/research/protocols/T032_calibration_interface_repair.md)：v1/v2分stage，18次计费，最终8标签/3文档；没有凑齐8组。
2. [外推边界](/home/yzx/doct/mpdoc-lab/research/protocols/T032_readability_domain.md)：原始拟合和超参数不改，I/G/J统一使用训练范围截断包装器。
3. [预算干预门](/home/yzx/doct/mpdoc-lab/research/protocols/T032_budget_activation.md)：开发CPU计划在8192/4096/2048下I/J不同为1/8、3/8、7/8，按预定输入差异门选2048；8192计划和图像归档，不替换旧产物。
4. 相同完整请求在同题内共享本轮真实响应，各臂逻辑分母不变，物理费用去重；未复用历史生成。
5. 本轮共享GPU的eager、批处理及显存设置与T029不同，四臂一致；本轮A同期重答，不使用历史661作当期对照。

正式QA运行期间、裁判调用仍为0时，将裁判HTTP等待从120秒设为600秒，以容纳该服务已知的长等待。模型、原提示、temperature0、512输出及重试0均不变。旧grading freeze保存在`pre_call_versions/grading_freeze_timeout120.json`，新旧值和绑定哈希保存在`judge_transport_configuration.json`；该变更不涉及生成源码或预测结果。

随后按[宽高比修复协议](/home/yzx/doct/mpdoc-lab/research/protocols/T032_aspect_repair.md)停止v2，在未发裁判、未读取新正确性时实施最小比例修复并重新冻结v3。旧70次发起、原plan/freeze/source snapshot/raw及0次judge完整保留于`aborted_v2/`及原ART路径；没有使用旧返回替代新版任何一臂，也未重新选样、调校准或择优选预算。

在仍为0次judge时，静态输入SHA审查将确认统计单位明确为79个物理PDF簇。该修正仅影响判分后的聚类分析，不改变80道题、QA请求、计划或预算，不新增效能指标。

## REPRODUCTION AND ARTIFACTS

运行入口、stage边界及历史命令见[模块README](/home/yzx/doct/mpdoc-lab/src/t032/README.md)。driver已完成、服务已释放，不重新prepare/freeze、发新生成或重判。常规只读检查：

```bash
/home/yzx/doct/artifacts/envs/mpdoc/bin/python -m src.t032.runtime status
/home/yzx/doct/artifacts/envs/mpdoc/bin/python -m src.t032.runner check --split all
/home/yzx/doct/artifacts/envs/mpdoc/bin/python -m src.t032.grade check --split all
/home/yzx/doct/artifacts/envs/mpdoc/bin/python -m src.t032.inspect_inputs summary --compare-reference research/results/T032/intervention_summary.json
/home/yzx/doct/artifacts/envs/mpdoc/bin/python -m src.t032.audit_aspect --compare-reference research/results/T032/aspect_audit.json
/home/yzx/doct/artifacts/envs/mpdoc/bin/python -m src.t032.audit_domain --compare-reference research/results/T032/readability_domain_audit.json
/home/yzx/doct/artifacts/envs/mpdoc/bin/python -m src.t032.audit_completed
/home/yzx/doct/artifacts/envs/mpdoc/bin/python -m src.t032.case_analysis
```

正式分析使用以下命令生成，结果已归档；无需覆盖当前派生产物，上述完成审计可只读复核配对计数和区间：

```bash
/home/yzx/doct/artifacts/envs/mpdoc/bin/python -m src.t032.analysis --split confirm --bootstrap 10000
```

分析输出为`research/results/T032/analysis_confirm.json`，已完整通过完成审计。裁判token可直接从durable journal CPU复算，不调用API：

```bash
/home/yzx/doct/artifacts/envs/mpdoc/bin/python - <<'PY'
import json
from pathlib import Path
rows = (json.loads(s) for s in Path('research/results/T032/judge_requests.jsonl').read_text().splitlines() if s.strip())
ends = [r for r in rows if r.get('event') == 'request_end']
keys = ('prompt_tokens', 'completion_tokens', 'total_tokens')
for r in ends:
    assert isinstance(r['response']['usage'], dict)
    assert all(k in r['response']['usage'] and isinstance(r['response']['usage'][k], (int, float)) for k in keys)
print({'physical_responses': len(ends), **{
    k: sum(r['response']['usage'][k] for r in ends) for k in keys}})
PY
```

当前v3小文件/逐题结果/journal位于`research/results/T032/`；图像为ART的`prepared_v3/`，压缩HTTP请求/响应及trace为`run_v3/arms/`。停止的v2小文件位于`aborted_v2/`，大raw仍在原ART的`arms/`及`prepared_v2/`，由`source_snapshot.json`和`prior_attempts.json`绑定。首次QA前的8192版本位于`pre_call_versions/`与ART的`prepared/`。原校准与修正校准分别在`calibration/`和`calibration_v2/`。冻结前的宽松误检候选仅存ART的`calibration_rejected_unapproved_initial/`，未请求或拟合。

## OWN ANALYSIS AND LIMITATIONS

结果不支持继续扩大当前J配方。相对I的差异很小、区间宽，相对G/A点估计下降；这约束的是当前规则区域、局部校准和贪心策略组合，不能据此否定整个关系预算方向。

学习部分只有3份同页表格、8标签，使用可见ID定位的转录任务；其概率并非验证过的QA成功率。确认完整组的原始特征普遍超训练范围，范围截断只限制数值外推。成员数/覆盖效应未学到，图形细字、跨页关系、更多模型/随机种子和独立数据集均未验证。现有数据集已反复开发，本轮是内部机制小试，不是独立泛化或CVPR方法有效性的证明。

G保留了一个值得后续另行研究的压缩点估计，但7胜7负、宽区间、延时未降和未完整计时的预处理阻止“无损压缩/非劣/端到端提速”的结论。当前交付为可信负结果和受限效率观察，不把它包装成联合分配创新已成立。

## QUESTIONS

无。冻结实验已完成，不扩展全量1091，不在确认集调参或重跑择优。
