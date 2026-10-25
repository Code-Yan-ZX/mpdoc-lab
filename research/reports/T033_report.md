# T033 Report — 跨页视觉对齐的可行性验证

- Status: DONE / STOP_BEFORE_QA
- 日期：2026-10-25（Asia/Shanghai）
- 预登记：`a76d05ff`；实现及交付逐文件SHA见`research/results/T033/artifact_manifest.json`。
- GPU / model cost：未启动GPU服务，0新QA、0新裁判、0训练。实际CPU清点、PDF原图核对与示意渲染已执行，未测完整CPU时长。

## SUMMARY

**本轮完成第一关后停止，尚无对齐方法的准确率或收益结论。** 已实现同原图tile位置重排、独立生成/裁判/统计接口，完成不读QA标签的缓存清点，以及有界的真实病例复核。12例/10份PDF中只得到1个明确对象路由观察和1个条件线索；没有认证可用于QA的同像素多配对布局，未达到至少6个有效病例/4份PDF/3个明确自然错的预登记门。

用户在低把握建议后指示“你去做吧”。本轮按[协议](/home/yzx/doct/mpdoc-lab/research/protocols/T033_cross_page_alignment.md)先验证需求，不以执行授权替代效能证据。没有恢复T032的J方案、修改底座或为了跑模型勉强凑病例。

## RESULTS

冻结底座为[SD + DocMemo页摘要合同](/home/yzx/doct/mpdoc-lab/research/baselines/sd_docmemo_summary_v1.json)所绑定的T029 `s1c0p0`、replica1，原661/1091不变。

| CPU清点 | 实际数量 | 口径 |
|---|---:|---|
| 原身份 | 1091题 / 135 doc IDs / 132 PDF SHA | 冻结T029索引 |
| 排除T030/T032已开发PDF并集、异常PDF及无metadata，实际选页≥2 | 173题 / 32 PDF SHA | 输入可用范围，不是已选确认集 |
| 具备非旋转旧区域缓存 | 135题 / 29 PDF SHA | 另35题缺缓存、3题旋转，保持未知 |
| 固定旧缓存表头/行名重合线索 | 5题 / 2 PDF / 19页对 | 粗角色/文本规则，不是真实需求上界 |
| 原MinerU缓存存在 | 683个唯一选中页 | 只检查路径，不新OCR、不解析这些JSON内容 |

上述数字来源为[inventory_summary.json](/home/yzx/doct/mpdoc-lab/research/results/T033/inventory_summary.json)，复算：

```bash
/home/yzx/doct/artifacts/envs/mpdoc/bin/python -m src.t033.inventory
```

完整白名单/缓存逐题索引在ART，由[selection_source_indices.json](/home/yzx/doct/mpdoc-lab/research/results/T033/selection_source_indices.json)绑定。135未匹配样本不是经证实的阴性；固定规则不覆盖一般图形/图例对应，不能把5/2外推为全部跨页问题数量。旧缓存有1个启发式continuation_header组，不是已验证关系；与T032正式88题中0个跨页组的范围不同。

### 原图真实性复核

为寻找开发诊断病例，另用旧standing标签作富集：multi、旧0分、实际选页2–8页的初筛为131题，未按执行状态或异常PDF过滤，也未全部审查。[筛选来源](/home/yzx/doct/mpdoc-lab/research/results/T033/diagnostic_screening.json)绑定规则与ART索引。它与前述盲清点分开，不能进入自动matcher或充当确认样本。

实际有界核对12题/10份物理PDF，均查看了已在冻结QA输入内的原页。全部旧标签保持，不由代理重新评分；以下数字只是源图与轨迹的定性归类：

| 归类 | 数量 / 题目 | 可支持的判断 |
|---|---|---|
| 明确对象路由观察 | 1，0294 | 图中人格对象与跨页样本表的目标被混淆；仍未证明重排可救 |
| 有条件的身份线索 | 1，0192 | 绿色Demo被称为SmallLM，但移除模块的消融口径有歧义 |
| 其他未证明自然错配 | 10 | 包括已正确控制、已正确引用对应数值、集合/统计口径歧义 |
| 已认证同像素多配对QA布局 | 0 | 不满足模型实验前的布局有效性要求 |

0379/0363冻结底座已正确，不能作为救回病例；0227/0503的历史回答所引用对象/数值已可对应原图；0460差异涉及Baseline Wrong与Both Wrong的统计类别，不能当匹配错；0322/0380/0957也未被复核为清楚的跨页错配。不据此改旧0分或宣布参考答案错误。

[12例详细源绑定](/home/yzx/doct/mpdoc-lab/research/results/T033/candidate_authenticity.json)和[简述](/home/yzx/doct/mpdoc-lab/research/results/T033/candidate_authenticity.md)保存PDF、原图、布局、真实trace、旧评分来源及SHA。复核由代理完成，没有独立人类标注，也不是随机抽样。**1/12不能估计全131题或全部430个旧错误中的发生率/可恢复率。**

已记录归类计数可仅CPU复算（复算的是审阅记录，不是重新判分）：

```bash
/home/yzx/doct/artifacts/envs/mpdoc/bin/python - <<'PY'
import json
from pathlib import Path
d = json.loads(Path('research/results/T033/candidate_authenticity.json').read_text())
print({'reviewed': len(d['cases']),
       'clear': sum(c['certified_natural_alignment_error'] is True for c in d['cases']),
       'conditional': len(d['conditional_identity_observations']),
       'certified_QA_layouts': d['certified_equal_exposure_tile_layouts']})
PY
```

### 已实现与实际验证

`src/t033/prepare.py`实现原PDF裁片、等比缩放/补白、opaque ID、源页组织/固定随机/语义组织三种位置策略，核对最终图集中每块像素与原tile完全一致。生成/评分/服务/分析使用独立T033模块，不改T032全局变量或旧冻结源。设计四臂为A原整页、P按页、R随机、X按对应；P/R/X同tile与画布，仅位置不同。

12项合成/静态执行器检查通过，来源为[implementation_checks.json](/home/yzx/doct/mpdoc-lab/research/results/T033/implementation_checks.json)。这些检查不代表活服务端到端验证、自动匹配能力或真实准确率。

另外真实渲染0296的4个方法名称tile及P/R/X三幅图，像素恒等检查通过，[收据](/home/yzx/doct/mpdoc-lab/research/results/T033/preview_receipt.json)绑定来源。下图仅示意两页同名方法的对应，表格数据和header不在裁片内，不能答原题，不计为合格QA布局，也不发模型。

![仅供对应关系示意，不能用于QA判分](/home/yzx/doct/artifacts/T033/preview_0296/X.png)

[decision.json](/home/yzx/doct/mpdoc-lab/research/results/T033/decision.json)记录实际调用准备入口后，空合格病例集被真实性门拒绝；没有创建正式plan、generation freeze或请求账本。未实现自动matcher，没有训练新参数，没有给出成功率百分比。

[独立复核](/home/yzx/doct/mpdoc-lab/research/results/T033/independent_review.json)核对清点/源图/像素收据和停止门，38个旧核心资产SHA与24个旧冻结源码绑定保持有效。未重新跑全T032审计或旧模型实验。

## DEVIATIONS / TECHNICAL REPAIRS

GPU/QA阶段未启动是预登记停止路径，不是执行失败后删题。原拟oracle诊断和自动阶段均未执行，不能写成“实验跑完未见收益”。

CPU接线时发现本地PyMuPDF Rect无`is_finite`属性，改用逐坐标`math.isfinite`；合成PDF crop/atlas检查随后通过。可见tile ID改为只按源页/bbox编号，避免人工对应key泄漏；processor重依赖导入移到病例门之后。这些均发生在0次T033模型请求时。

## OWN ANALYSIS

目前没有足够证据值得启动这版GPU实验，按用户此前“低把握不继续”的要求止损。这个结论约束当前病例、对应定义及呈现方案，不证明所有跨页对齐无效。旧粗缓存线索少也不能证明真实问题少；更换抽取器、扩大人工复核或换数据集可能找到新病例，但本轮不以这些后续投入绕过门槛。

若将来有充分新证据重开，必须先得到带上下文且可答题的真实多配对布局，再用同像素P/X及随机R检验位置作用。人工oracle收益与不读GT的自动对应效果应分别检验。当前不据此宣称新颖性、总体准确率、速度收益或CVPR可行性。

## QUESTIONS

无待用户批准步骤。本轮按停止条件交付；代码和索引保留，未启动新模型实验。
