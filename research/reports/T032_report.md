# T032 Report — 关系保持的视觉预算分配真实小试

- Status: RUNNING
- 登记日期：2026-10-24（Asia/Shanghai）
- 正式代码身份：以`research/results/T032/freeze.json`中的逐文件SHA256为准；本文起草时HEAD为`e48f05a81e0d78a17b5186aa9b7e9af01e28c342`。
- GPU / wall time：自有GPU0服务已启动；最终占用时间及释放状态待补。
- 正式计划：version2，SHA256 `7c9222d38c7fe322a44305f07a869bcd77fe7f5070433a0f7bafb7ae457f3519`。

## SUMMARY

已实现共享区域候选、同页依赖组、真实图像裁剪、固定预算下的独立/组统一DPI/联合清晰度三种分配，以及真实开发表格的局部可读性校准。冻结底座为SD + DocMemo页摘要，固定其真实选页与导航概述，仅修改QA视觉输入。

本轮固定开发8题和确认80题，按PDF隔离。真实QA已启动，完整生成、standing judge及配对分析尚未完成。**当前没有正式准确率或算法收益结论。** 下表的视觉token与组覆盖均为冻结输入计划统计，不是答题结果。

## METHOD AND SCOPE

| 臂 | 干预 |
|---|---|
| A | 冻结底座的原始整页请求，同期重新回答 |
| I | 相同候选，独立区域相关性×单区域可读性，按边际收益/token分配 |
| G | 完整依赖组装入预算，全题所有crop采用同一目标内容DPI |
| J | 共同可读性加权组效用，贪心比较完整组束与各成员清晰度升级 |

I/G/J共享候选、位置描述、低清概览及同一有界校准模型。组成员缺少显式crop时组效用为0；概览不算完整组crop覆盖。区域、组权重及关系抽取仍为布局/PDF规则，J为离散贪心近似。QA不接收额外原生转录。

三臂共用校准模型，因此臂间差异检验分配策略，不能单凭J胜出证明学习模型本身优于规则先验。G按组权重装入并枚举全题统一DPI，J搜索组束与成员升级，J−G同时包含搜索策略差异，不能只归因于组内分辨率。

正式视觉预算为每题`min(2048,A原视觉token)`；A为原始全页参考，成本通常更高。I/G/J实际消耗因网格、单图最小面积和离散选项略有不同。G的小区域以白画布补齐最小面积，实际内容字高与DPI独立记录，不能按画布尺寸冒充放大。

88题实际可用跨页依赖组为 **0**；开发24个、确认355个非平凡组均属本原型的同页关系。multi是问题metadata分层，并不代表抽取器建立了跨页依赖。本轮不检验已学会的跨页关系能力。

## SAMPLES AND CALIBRATION

无正确性信息的清点得到926个基础合格身份、808个可干预身份。排除19个既有PDF身份异常、123个原选页超过8页、8个无实际QA页、12个无metadata标注及3个旋转PDF身份，保留完整排除记录。固定hash种子`20261024`。

| 划分 | 题数 / PDF数 | multi | single | NA |
|---|---:|---:|---:|---:|
| 开发 | 8 / 8 | 3 | 3 | 2 |
| 确认 | 80 / 80 | 40 | 20 | 20 |

确认PDF与开发PDF隔离；区域选择、校准和预算干预门不使用QA答案、GT页或旧正确性。数据源为[selection.json](/home/yzx/doct/mpdoc-lab/research/results/T032/selection.json)及[inventory_regions.json](/home/yzx/doct/mpdoc-lab/research/results/T032/inventory_regions.json)。

校准仅用ISEP、PI algorithms、STEPBACK三份开发文档中的三组真实表格，人工代理看源图核实行列关系，各取4/8/16px字高。初版9请求的坐标定位失败保留而不拟合；v2增加可见ID框且保持实际低清内容，9请求中1条输出截断排除，8条有效标签为3成功/5失败。标签是完整精确转录与行列ID匹配，二者分别保存，不是QA评分。

固定L2、单调logistic按文档等权拟合，未搜索超参数。留一文档Brier=0.34388、log loss=0.95703，局部校准较弱；覆盖率和成员数恒定，相关效应未被学到。正式模型对输入按训练范围截断，缺成员在截断前返回0；3份同页表格的标记转录探针不能外推为图形/跨页理解能力。

校准总成本：18次VLM调用，8061输入token、1580输出token、9641总token。原失败接口也计成本。复核依据为`calibration*/labels.requests.jsonl`、原始`labels.jsonl`以及[校准摘要](/home/yzx/doct/mpdoc-lab/research/results/T032/calibration_v2/summary.json)。

## FROZEN INPUT CHECKS

以下均由[intervention_summary.json](/home/yzx/doct/mpdoc-lab/research/results/T032/intervention_summary.json)计算，未读取新预测或裁判分数。

只读复算命令为`python -m src.t032.inspect_inputs summary --compare-reference research/results/T032/intervention_summary.json`；预算门为`python -m src.t032.inspect_inputs budget-probe --compare-reference research/results/T032/dev_budget_probe.json`，两者关键字段已核对一致。

| 确认输入统计（80题） | A | I | G | J |
|---|---:|---:|---:|---:|
| 平均实际视觉token | 7597.84 | 1951.43 | 1933.71 | 1947.11 |
| 平均图像数 | 3.875 | 20.250 | 17.088 | 19.738 |
| 完整非平凡组总数 | 不适用：整页 | 94 | 145 | 95 |
| 完整跨页组总数 | 不适用：整页 | 0 | 0 | 0 |
| 预算超限 | 不适用：原始参考 | 0 | 0 | 0 |

确认集I/J输入不同67/80，G/J不同80/80；开发集分别为7/8和8/8。组覆盖并未显示J明显多于I，不能仅凭输入差异推断算法收益。

## RESULTS — PENDING

| 确认集指标 | A | I | G | J |
|---|---|---|---|---|
| 正确题数 / 80 | 待完整判分 | 待完整判分 | 待完整判分 | 待完整判分 |
| 执行失败 / 截断 | 待汇总 | 待汇总 | 待汇总 | 待汇总 |
| 实际QA总token / 延时 | 待汇总 | 待汇总 | 待汇总 | 待汇总 |

待填：J−I、J−G、J−A净收益及救回/损伤；文档配对bootstrap区间、McNemar及主两比较Holm校正；single/multi/NA；物理QA/裁判调用、相同请求共享、18次校准与服务占用成本。未决裁判不得转为0或从分母删除，执行失败按协议计0。

预定继续信号：J−I净至少3题、J−A净至少2题、J−G为正，且不由额外输入成本解释。当前尚未评估。

## DEVIATIONS / PRE-QA AMENDMENTS

以下1–5项在首次正式QA前固定，未按确认正确率选择：

1. [校准接口修正](/home/yzx/doct/mpdoc-lab/research/protocols/T032_calibration_interface_repair.md)：v1/v2分stage，18次计费，最终8标签/3文档；没有凑齐8组。
2. [外推边界](/home/yzx/doct/mpdoc-lab/research/protocols/T032_readability_domain.md)：原始拟合和超参数不改，I/G/J统一使用训练范围截断包装器。
3. [预算干预门](/home/yzx/doct/mpdoc-lab/research/protocols/T032_budget_activation.md)：开发CPU计划在8192/4096/2048下I/J不同为1/8、3/8、7/8，按预定输入差异门选2048；8192计划和图像归档，不替换旧产物。
4. 相同完整请求在同题内共享本轮真实响应，各臂逻辑分母不变，物理费用去重；未复用历史生成。
5. 本轮共享GPU的eager、批处理及显存设置与T029不同，四臂一致；本轮A同期重答，不使用历史661作当期对照。

正式QA运行期间、裁判调用仍为0时，将裁判HTTP等待从120秒设为600秒，以容纳该服务已知的长等待。模型、原提示、temperature0、512输出及重试0均不变。旧grading freeze保存在`pre_call_versions/grading_freeze_timeout120.json`，新旧值和绑定哈希保存在`judge_transport_configuration.json`；该变更不涉及生成源码或预测结果。

## REPRODUCTION AND ARTIFACTS

运行入口、stage边界及恢复命令见[模块README](/home/yzx/doct/mpdoc-lab/src/t032/README.md)。当前统一driver已在运行，不重新prepare/freeze或并发再起driver。常规只读检查：

```bash
/home/yzx/doct/artifacts/envs/mpdoc/bin/python -m src.t032.runtime status
/home/yzx/doct/artifacts/envs/mpdoc/bin/python -m src.t032.runner check --split all
/home/yzx/doct/artifacts/envs/mpdoc/bin/python -m src.t032.grade check --split all
/home/yzx/doct/artifacts/envs/mpdoc/bin/python -m src.t032.inspect_inputs summary --compare-reference research/results/T032/intervention_summary.json
```

完成生成与判分后的正式分析入口：

```bash
/home/yzx/doct/artifacts/envs/mpdoc/bin/python -m src.t032.analysis --split confirm --bootstrap 10000
```

分析输出为`research/results/T032/analysis_confirm.json`；当前尚未完整生成，不将局部输出视作正式结果。

小文件/逐题结果/journal位于`research/results/T032/`；图像、压缩HTTP请求/响应及完整trace位于`/home/yzx/doct/artifacts/T032/`。正式图像在`prepared_v2/`，首次QA前的8192版本位于`pre_call_versions/`与ART的`prepared/`。原校准与修正校准分别在`calibration/`和`calibration_v2/`。冻结前的宽松误检候选仅存ART的`calibration_rejected_unapproved_initial/`，未请求或拟合。

## OWN ANALYSIS — PENDING

目前已验证真实crop、输入成本约束及四臂处理差异能够实现。算法收益与机制解释须等完整确认结果；小校准、同页关系与本数据内部开发的限制，在正负结果下均需保留。后续结论由完整逐题生成、未修改standing judge和配对分析填写。

## QUESTIONS

无待用户输入；继续完成冻结实验，不扩展全量1091或在确认集调参。
