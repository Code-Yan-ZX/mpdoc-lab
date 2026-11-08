# T055 — 跨页联合收益评分小试

- Status: **DONE — 当前gain-head配方不扩量**；完成实验不代表创新有效。
- 实测原方案源码提交：`26d58744`；原冻结提交：`9788eb31`；首判分前补充控制：`e0ed98cb`。
- 原计划SHA：`1f8ed569c436af515c1444c6472aea333a36bf6eb08e036f6f121c7bbe1657fc`。
- 固定原Qwen3.5-9B BF16与standing gpt-6-luna，GPU0/8055；自有服务已释放。

## SUMMARY

完成66个不同物理PDF：2接口、40训练、24留出，每题固定MaxSim top3候选，真实读取3单页、3页对及完整3页。
462次生成、448条训练/留出标签全部结清，220次真实裁判请求全部收到有效响应；无未知请求或未决标签。
联合收益J仅4/24，低于普通top2的5/24、直接效用U的7/24和同结构控制V的7/24。
J相对R为0胜1负，相对U/V均0胜3负，当前配方没有显示额外价值，不直接扩1091或继续调同一留出集。

本轮仅多页题、固定两页预算、3候选的小试；留出PDF与本轮训练PDF分开，但整个MMLongBench历史曝光。
不能与T053全量61.50%直接拼表，不能外推总体性能、独立确认或SOTA。

## RESULTS

| selector | correct / 24 | 含义 |
|---|---:|---|
| R | 5/24 | MaxSim top2 |
| C | 6/24 | 普通query-token覆盖 |
| I | 6/24 | 独立页效用之和 |
| U | 7/24 | 同pair特征、直接正确率监督 |
| V（补充控制） | 7/24 | 与J相同结构的直接效用残差监督 |
| J | 4/24 | 单页效用基线＋真实反事实增益监督 |

J−R净−1（−4.167pp），20k PDF成对bootstrap95%区间[−12.5,0]pp；J−V净−3（−12.5pp），区间[−25,0]pp。
这些是小样本探索性、条件于本轮训练结果的未调整区间，不据此宣称普遍劣于或等价。
逐题原选择与成绩见`results/T055/paired.json`，V预测及统计见`matched_control_predictions.json`、`matched_control_summary.json`。
所有预测在留出生成之前封存；原方案与V分别提前约2.218和1.970秒。CPU核对通过完整时间顺序及train-only重拟合。

| 成本/完整性 | 实测 |
|---|---:|
| 科学生成（含14接口） | 462次，全部HTTP200 |
| 真实裁判请求 | 220次，全部有效已收 |
| 训练/留出逻辑标签 | 280＋168＝448条，无未决 |
| 输入/输出token | 1,619,396 / 20,042 |
| 图像暴露 | 792张 |
| 生成usage未知 | 0 |
| 裁判输入/输出token | 27,061 / 5,618（usage未知0） |
| 自有服务墙钟（含加载、等待训练判分、释放） | 1299.027719秒，约21.65分钟 |
| 终答格式失败 | 1/462，完整分母记0 |

GPU服务墙钟不是模型HTTP耗时之和，也不等于部署时单方法延迟。
本轮支付全部反事实监督/评估轨迹费用；复用轨迹计算选择器结果不意味着线上零成本oracle。
复用旧编码缓存，无新编码器或9B训练；CPU特征准备没有单独完整计时，不记作0。

## DEVIATIONS

原方案、调用、样本、提示、参数和源文件冻结后未更改，无事后调参或改样。
原方案中terminal-only提示、4096输出上限和多页题分层均在首请求前登记，区别于历史T053。

生成训练轨迹期间、**首个裁判请求前**独立补登记同结构V控制，见`protocols/T055_matched_control_addendum.md`。
原U直接预测pair效用，而J另加单页max基线；V匹配J的结构、特征、ridge、裁剪及选页，只改变残差训练目标。
这补足结构归因控制，不改原冻结计划、原结果或调用；没有额外生成/判分。V也在留出生成前封存。
后续覆盖与单页/页对差异诊断明确标作描述性posthoc，不用于改变主指标、选样或调参。

## ANOMALIES

`mmlb-0442/p01`正常HTTP200/stop但只返回自然语言，缺规定终答标签，原解析器报`no_terminal_outside_analysis`。
原文保留，按已登记规则记0，没有重生成、重判其自然语言或修改解析器。
J−R唯一分歧`mmlb-0970`两侧均正常终答，因此净−1不是上述格式失败造成的分差。
没有基础设施失败或未知调用。462请求/响应及图片SHA、448标签的原standing evaluator CPU重放、train-only精确重拟合均PASS。

## OWN ANALYSIS

训练集有5个“两个单页均错、页对正确”的观察，来自4个PDF；留出有7个，来自5个PDF，相关三次均有有效终答。
这些不是源级认证的因果互补修复。它们说明联合收益现象值得研究，但本次17维特征＋小ridge增益头没有把它转成比强对照更好的选择。
训练正增益标签稀疏是可能解释，尚未证明失败原因，也不能由本次小试否定所有联合证据学习。

事后标注清点：top3覆盖全部标注页的训练14/40、留出12/24；原top2分别8/40、5/24。
留出读取完整3页答对10/24，高于本轮各两页选择器，但增加了输入预算。标注覆盖不等于证据充分；不能把全部错误归为缺页。
J−R唯一损失中，被换掉的原页单独可答对，新增页单独答错；这是轨迹描述，不是源级因果认证。
当前决策是停止这版gain-head的直接扩量，保留数据；若继续研究，应重新设计监督/表示并另设未曝光确认，不能在本24题上反复改头。

## REPRODUCTION

在仓库根目录，用同一环境CPU复算，无新API调用：

```bash
CUDA_VISIBLE_DEVICES= /home/yzx/doct/artifacts/envs/mpdoc/bin/python scripts/t055_study.py analyze --execute
CUDA_VISIBLE_DEVICES= /home/yzx/doct/artifacts/envs/mpdoc/bin/python scripts/t055_matched_control.py analyze --execute
CUDA_VISIBLE_DEVICES= /home/yzx/doct/artifacts/envs/mpdoc/bin/python scripts/t055_posthoc_diagnostics.py --execute
CUDA_VISIBLE_DEVICES= /home/yzx/doct/artifacts/envs/mpdoc/bin/python scripts/t055_audit_completed.py --execute
```

第一条会重建原方案基础报告；本报告的补充控制和描述性解释另由后三条对应JSON支持。
主分数/区间/生成成本来自`summary.json`，裁判成本来自`cost_closeout.json`和`judge_requests.jsonl`，同结构控制来自`matched_control_summary.json`，覆盖/分歧来自`posthoc_diagnostics.json`，
原始响应/判分/拟合/封存核对来自`completed_cpu_audit.json`，文件均位于`research/results/T055/`。
完整物理wire、私有真值、服务身份及权重核验位于`/home/yzx/doct/artifacts/T055`，通过逐请求SHA索引引用；不进入git。

## QUESTIONS

无。自有服务已正常释放，没有待续调用或自动扩量任务。
