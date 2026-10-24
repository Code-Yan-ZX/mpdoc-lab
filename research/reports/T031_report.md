# T031 Report — 合成有效、真实不改的根因诊断

- Status: DONE — 诊断完成，停止本版训练配方；不重训、不扩量。
- Commit of frozen code and inputs: `365257c7`；逐文件 SHA 见 `research/results/T031/freeze.json`。事后统计源码为 `src/t031/analyze.py`。
- GPU: 仅 GPU0，已释放；首次诊断请求开始至末次结清365.82秒，包含生成及前缀forward，不含加载。没有启动新裁判或改写历史分数。

## SUMMARY

更有证据支持的是**训练任务覆盖与真实纠错需求不匹配，加上修改动作在真实输入上退化为NOOP**，而不是已发现训练接线bug或证伪所有绑定修复。独立CPU审计未发现输入错位、错误teacher-forcing、未来token泄露或LoRA加载遗漏；两个固定GPU内核锚点的输出也相同。

固定3错2对的主40格中，干预adapter的20格全部合法NOOP；再缩写字段及提供准确原页转录，另6格仍全部NOOP。原模型会尝试修改，但26格中20格违反补丁契约，另有真实的跨表/模型/指标误绑。提高分辨率、减少记录、直接强制非空均未形成有效真实修复，不能只调低编辑门槛。

合成换图显示局部真实读图：干预adapter在4个固定源中3个跟随新目标值、2个恢复完整ledger；但原干净草稿换图后仍不改，交换错误也会只改一半。不能把合成收益归为纯文本捷径，也不能把它外推为完整绑定核验。

共69逻辑结果，64次新生成、63次前缀forward、5条历史响应复用，零未决；T030的68项保护文件全部不变。本轮只报告行为和逐例原页事实，不产生新的benchmark准确率。

## RESULTS

以下数字由C1从[analysis.json](/home/yzx/doct/mpdoc-lab/research/results/T031/analysis.json)及其逐行输入重算。相同题目重复变体不是独立样本，不能用26/26等计数估计总体失败率。

### 训练与实现审计

| 检查 | 结果 | 来源 |
|---|---|---|
| 训练/推理processor | 48/48实际样本全部输入张量一致，包括图像、grid、token和mask | training_audit.json |
| 损失与因果性 | 小模型CPU的稀疏CE与标准masked CE差9.54e-7；LoRA梯度差0；未来target扰动不影响前缀预测 | training_audit.json |
| 具名adapter加载 | 每组124/124张量与保存值相等；两组124张量均不同，全部LoRA B非零；disable/restore通过 | training_audit.json |
| 正式训练 | 每组64次更新、256不同样本各见一次；各步梯度非零；末8步平均CE为0.0200/0.0233 | training_audit.json |
| FLA/原PyTorch参考核 | 真实0120和合成0006两个固定输入，生成文本分别逐字相同、均正常stop；prefix分布TV约0.00548/0.01754 | analysis.kernel_comparisons |
| 不改历史 | T030 68文件、诊断25冻结文件、20外部产物SHA全匹配 | analysis.protection / execution_review.json |

损失/因果性是CPU小模型检查，adapter加载检查使用准确架构及权重映射，不是全9B训练回放。两个kernel probe不是数值等价证明：最大logit差分别0.3125/0.625，未预设等价容限，不能排除其他输入上的内核差异。

### 真实输入行为

固定错误0120、0214、0547；原正确控制0007、0029。主比较为full/minimal记录集合×512²/1024²像素上限×base/干预adapter。minimal只减少预选记录，不改剩余记录的错误值，不删减输入页；compact另改变字段措辞并移除重复证据文字。准确原页转录只作oracle能力上限，不能当成可部署方法。

| 输入组 | 模型 | 逻辑格 | 原始空edits | 有效语义变动 | 有效但语义未变 | 无效输出 |
|---|---|---:|---:|---:|---:|---:|
| full/minimal × 两分辨率 | base | 20 | 0 | 3 | 2 | 15 |
| 同上 | intervention | 20 | 20 | 0 | 0 | 0 |
| compact字段 | base | 3 | 0 | 1 | 0 | 2 |
| 同上 | intervention | 3 | 3 | 0 | 0 | 0 |
| 原页转录oracle | base | 3 | 0 | 0 | 0 | 3 |
| 同上 | intervention | 3 | 3 | 0 | 0 | 0 |
| 强制非空前缀 | intervention | 5 | 0 | 0 | 1 | 4 |

语义变化不等于正确修复。base的有效错误题补丁包括错误的49.5、44.2；正确控制中有来源调整或删除派生记录。本轮没有运行最终合并器或裁判，不能把行为表换算为答题准确率。

逐例事实依据见[case_diagnosis.json](/home/yzx/doct/mpdoc-lab/research/results/T031/case_diagnosis.json)，它区分了原文数值提案与补丁是否实际可执行：

- **0120**：问30–49岁，正确读数为美国72、德国35；旧德国71其实属于美国50–64岁。base/full1024和base/oracle能提出72/35；但缺必要update.page，部分输出还含非法add或陈旧evidence，均未执行。base/full512会把年龄50–64误读成50.64。intervention在全部相关自然变体上仍为空补丁。
- **0214**：旧65/49是total disapprove，题目要求strongly disapprove，正确为46/39；印刷页8对应物理页10。base在仅图像变体中仍复述65/49，oracle后提出46/39但缺来源字段、未解决旧物理页和evidence。intervention即使有原页转录仍NOOP。这表明低分辨率不是全部解释。
- **0547**：需要依据Table4的损失配置选对行，目标AP50为57.3。base/full512把49.5填入AP50，并称来自物理21页Table1；实际该页没有这张表，49.5是物理9页另一模型的AP_M。full1024又提出同一DETR-DC5-R101行的AP_L=62.3；即使有整表转录仍保留错误的61.6。这里存在关系选择失败，不能统一归因OCR或JSON。
- **0007、0029控制**：干预adapter保留原记录；强制非空后主要是重述证据，未展示可靠选择性纠错。原题答对不代表草稿的所有来源字段均已核验正确。

### 合成同问题、同草稿换图

只改变图中r0目标cell/bar，新值不在旧表或旧草稿中，问题、草稿、实体、年份、版式及其他cell保持；bar轴范围也保持。各组4例事先固定，完整ledger比较排除自由evidence措辞，但保留实体、时间、指标、value、unit、page等字段。

| 模型 | 原图完整恢复 /4 | 换图后跟随新目标 /4 | 换图后完整恢复 /4 |
|---|---:|---:|---:|
| ordinary | 1 | 1 | 0 |
| intervention | 3 | 3 | 2 |

- 原clean0001：两模型继续NOOP，旧值162保留，新图应为68。说明“看起来干净”的草稿并未得到可靠重核。
- 0006、0012：intervention分别跟随新图改12、77，而原图输出156、119，且完整恢复；这是真实输入敏感性的正证据，反对“完全不看图”。ordinary仍NOOP。
- 0018：两模型都把目标改为新图93，而不是只交换草稿旧数；但另一条仍为55，实际应70，均非完整修复。单个目标改对不能代替全部绑定正确。

### 监督权重与分布覆盖

两组每源仅1页、2条记录，所有腐败只改value，实体/年份/指标/单位/来源本来正确；没有add/delete、缺事实、错误物理页或派生结果的训练目标。真实56题有215记录、21题空ledger；35个非空ledger的记录数中位8，48条page不在实际输入物理页内。129条纯数值记录中94条在evidence再次重复旧值，合成则为0。以上是覆盖差异，不是各因素独立因果贡献。

另发现训练目标的一个可检验问题：`target_loss`先对每样本的target-token CE取均值，再平均4个样本。NOOP目标只有7token，而非空补丁长得多。虽然patch样本中NOOP:edit=32:96，在真实target首个分歧token处，在唯一一轮epoch内汇总的**NOOP/edit显式CE系数总量**仍达ordinary **2.58倍**、intervention **3.06倍**。这可能使训练更偏好短空补丁，但本轮没有对照重训，不能称它已被证明是NOOP根因，也不等同实际梯度大小。

rewrite虽占77.03%/72.30%的监督token，其显式样本权重都是50%，不能据token数宣称rewrite支配训练。具体目标长度、token分支和计算式见[training_supervision.json](/home/yzx/doct/mpdoc-lab/research/results/T031/training_supervision.json)。

### 预算、重算与交付

69逻辑格=57真实诊断（含5条历史复用）+8合成换图+4内核probe。实际64次新生成、63次去重前缀forward、0 API/新裁判/训练。生成输入102,851token（含5次强制前缀的25token）、输出6,066token；另有前缀forward输入102,363token，总计127次prefill、205,214输入token。5条复用响应不计本轮生成消耗，但其实际执行的前缀forward计入。5条旧参考响应的原2048输出上限如实保留，它们均已在9token正常stop；新生成统一1024上限，kernel probe为128，均greedy。

```bash
# C1：CPU重算行为、原文解析、counterfactual完整ledger、内核差异及保护哈希；不发请求
/home/yzx/doct/artifacts/envs/mpdoc/bin/python -B -m src.t031.analyze
# C2：重算全部监督token、实际target分支及每token CE系数；不启动CUDA
/home/yzx/doct/artifacts/envs/mpdoc/bin/python -B -m src.t031.analyze --training-supervision
```

生成命令是 `CUDA_VISIBLE_DEVICES=0 PYTHONPATH=/home/yzx/doct/artifacts/T030/fla_overlay HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 nohup /home/yzx/doct/artifacts/envs/mpdoc/bin/python -u -B -m src.t031.diagnose run`，计划与源码已在首次请求前冻结。完整输入、输出和实际调用账本分别在 `plan.json`、`responses.jsonl`、`requests.jsonl`、`generation_invocations.jsonl`、`prefix_invocations.jsonl`；大图及logit张量在 `/home/yzx/doct/artifacts/T031`，仓库保存路径和SHA。

## DEVIATIONS

- 用户直接授权此诊断；未编辑 `research/tasks/`、`evaluation/` 或 T030 原文件，未启动后续训练。
- 原始日志先写外部artifact目录，结清后复制到 `research/results/T031/logs/run.log`。仅GPU0并每2秒监控，留至少6GiB空余；不干预其他GPU作业。
- 固定JSON前缀概率诊断按计划执行，但解释价值出现明确限制：人工prefix编码末token为` [`，自然空/非空输出文本重编码第五token分别为` []`、` [{"`，共同token前缀只到前面的冒号。该prefix并非自然两分支的共同token前缀。因此接近1的edit mass不能用来判断自然NOOP决策是否保守，本报告不拿它作归因证据。原generation IDs未保存，以上是精确文本重编码，不能冒充实际采样token轨迹。
- 原冻结材料中的“人工”表示审阅整理，不代表人类独立标注；本轮转录与病例复核由代理查看原页完成。oracle同时提供文字及关系绑定，不能隔离纯OCR。

## ANOMALIES

base/真实26格有20条格式或约束失败，主要为更新缺显式page/evidence、add未嵌套record、物理页类型错误，另有1条达到1024token上限。当前接口要求“只输出变动字段”又对每次更新要求显式来源，虽有提示，仍易使基础模型漏填；这是需要统一的接口问题。它能隐藏某些正确数值提案，却解释不了干预adapter原始空补丁，因为空补丁在解析前就已生成。

强制5格中4条不合法，另1条只改evidence且page98不变；三道错误题没有形成有效纠错。没有对输出做修补后覆盖重跑，也没有把无效输出当NOOP。

## OWN ANALYSIS

### 目前可以判定什么

1. **不支持“训练根本没生效/没加载”**。接线、权重和损失审计通过，且合成对照及换图有可观察差异。尚未穷举所有9B数值路径，故不宣称不存在任何实现问题。
2. **当前配方迁移失败有直接证据**。真实干预26个自然格全部NOOP；去掉记录、提高分辨率、提供源文字均没有改变行为。与base的差异说明adapter改变了修改行为，但base本身也不可靠，不能直接称adapter压制了原本可部署的正确修复。
3. **合成收益只覆盖更窄的能力**。模型能在规则小表中读到新值，但没有稳定核验所有记录。训练仅value腐败也不足以检验真实的指标、配置、范围、来源、遗漏和冗余修复。sum与equal-swap相关确有捷径风险，但换图已反对“全部靠文本交换”的归因。
4. **还有具体待测机制**。短NOOP的决策token权重倾斜、重复错误evidence、生成器语言模板及多页阅读都可能加剧失败。本轮没有分别隔离，不能任选其一当唯一根因；低训练CE也不证明真实能力充分，更不是优先加训练步数的依据。

### 修改还是换方向

**保留“真实证据绑定修复”这个问题，停止当前“两记录、value-only合成补丁”的配方。** 现在没有真实提点证据，不能沿用合成43/48包装论文贡献，也不能靠强制编辑或加大规模弥补。

如果继续，优先顺序应为：

- 先把数据和接口做成真正的绑定任务：记录保留表/图、行列、实体、指标、条件、物理页的可追溯对应；纳入重复错误证据、缺失/多余记录及答案不变的遗漏；每条被修改事实都同步维护来源与相关记录。接口统一成明确、可校验的结构，避免“仅变动字段”和必填来源混淆。
- 用同一问题/同一草稿的成对换图监督，要求输出随目标变化，同时保留未变记录；打散sum/交换等标签关联。仍保留真正无需修改的难负例，而非强迫所有输入有编辑。这样直接针对本轮clean漏检和swap半修复。
- 单独验证动作监督：在同一份新数据上保留原CE对照，再比较独立KEEP/EDIT监督或固定分支权重。不能把新数据、接口、动作loss同时换掉后，把所有差异归功于新loss。

下一轮必须换用不参与本轮诊断的文档，锁定真实错误和原正确控制、同模型同预算，先看合法自主纠错、完整绑定及净救回/误伤，再考虑扩大和论文机制。oracle/强制非空成功不算门槛通过。如果数据与接口改善后，仍不能在这样的新文档小试上自主修复真实错绑，就停止这条训练路线，转向先读出可追溯局部证据再做适用条件选择；不能不断在已看过的错误题上调prompt。

## QUESTIONS

无。授权的根因诊断已完成。下一轮训练或新方向尚未执行。
