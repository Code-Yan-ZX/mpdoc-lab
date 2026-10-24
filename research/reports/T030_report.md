# T030 Report — 干预数据训练的数值绑定修复小试

- Status: DONE — 执行完成，未验证真实纠错收益，不扩量。
- Code: 训练源见 `29decdf3`；正式推理源见 `7adf69b5`；最终统计/审计见 `86b80217`，裁判传输设置见 `57e936c4`。逐文件 SHA 以冻结清单为准。
- GPU: 仅 GPU0；作业已结束并释放。两组正式训练循环分别 106.19 / 107.80 秒，不含权重加载；全部本地生成累计 2424.64 秒，含公共转写、合成诊断及两次生成 smoke，不含权重加载。

## SUMMARY

本版不支持扩量。事先冻结的主比较为 intervention_data/patch 对 ordinary_data/patch；在历史富集的 48 题确认样本上，两者均为 **32/48**，胜负对 **0/0**、净增 **0**、精确 McNemar **p=1**、39-PDF cluster bootstrap 95% 区间 **[0,0]pp**。两臂全部逐字保留原答案，因此这里的零差异不是“未达到显著性”的代称，而是实际行为相同。

核心 5 道原图可确认的错绑题均未修复；广义 12 道自然错误也均未救回。原正确数值题保留 24/24，但这来自原样不改，不能当成选择性纠错能力。每个 patch 臂实际为 47 次格式有效的 NOOP，加 1 次公共转写失败回退。

同一合成验证输入上，绑定恢复由 35/48 提升到 43/48，差异全部来自 patch 的 11/24→19/24；两组 rewrite 都为 24/24。干预数据包在程序生成分布上的收益没有转化为本轮真实纠错收益。两组真实 rewrite 均 31/48，各救回 1 题、误伤 2 题。

224 条真实结果与 96 条合成诊断全部完成，执行审计 15/15 PASS。原 9 项裁判探针全通过，224 条评分未决为 0。没有运行全量 1091 或启动后续训练。

## RESULTS

下表全部来自 [analysis.json](/home/yzx/doct/mpdoc-lab/research/results/T030/analysis.json)，由下面的 C1 命令从逐题结果及固定裁判分重算。核心 5 题包含在广义 12 题中；NA 组原来只有 8/12 答对。

| 确认样本方法 | 正确 /48 | 广义错误救回 /12 | 核心错绑救回 /5 | 原正确数值保留 /24 | NA 正确 /12 |
|---|---:|---:|---:|---:|---:|
| 保存原答案 | 32 | 0 | 0 | 24 | 8 |
| ordinary_data / rewrite | 31 | 1 | 0 | 22 | 8 |
| ordinary_data / patch | 32 | 0 | 0 | 24 | 8 |
| intervention_data / rewrite | 31 | 1 | 0 | 22 | 8 |
| intervention_data / patch | 32 | 0 | 0 | 24 | 8 |

两组 rewrite 的唯一救回均是 0921，误伤均是 0007、0457。0921 的六个联系方式与另一 QR 模块存在范围歧义；固定裁判判新答案正确，但原页机制审阅不将它认证为明确错绑修复。不能把这个 1 题收益归因于干预数据，因为普通数据对照也获得同一收益。

dev 单列：原答案 2/8，四臂均 2/8；两个 rewrite 各 1 胜 1 负，两个 patch 均不改。dev 不参与扩量决策。

合成验证评估的是正确实体/年份/指标/数值等记录绑定的恢复，不是只看最终算术答案；两个 adapter 都使用同一份 intervention_val。

| 合成诊断 | ordinary_data | intervention_data |
|---|---:|---:|
| 全部 | 35/48 | 43/48 |
| patch | 11/24 | 19/24 |
| rewrite | 24/24 | 24/24 |
| clean | 12/12 | 12/12 |
| 近邻实体错值 | 10/12 | 12/12 |
| 年份错值 | 7/12 | 10/12 |
| 答案不变交换 | 6/12 | 9/12 |

预算与完整性同样由 C1 重算：

| 指标 | 实际值 | 来源 |
|---|---|---|
| 正式训练 | 两组各 64 updates、256 个不同样本各见一次；同 seed、顺序、rank8、最后8层、lr1e-4 | training_runs 与 analysis.budget |
| 训练监督 token | ordinary 23,621；intervention 25,166 | 两组 train_log.jsonl |
| 每个 patch 臂实际推理 | 55 次视觉调用、174 张页图、75,987 输入 token、495 输出 token；1 题共同转写失败未调用 | analysis.budget.usage_by_arm_all_splits |
| 每臂最大修复/合并输出 | 各 2048 token；temperature0；同骨干与512²图像像素上限 | freeze 与实际 request journal |
| 本地物理生成 | 394 次；455,094 输入 / 52,671 输出 token | generation_requests / responses 与 analysis.budget |
| 公共合并 | 33 次逻辑合并，共用 20 次相同输入的基础模型响应 | execution_audit |
| 新裁判调用 | 27 次：9 探针 + 18 个不同新答案；SDK retry0 | judge_requests.jsonl |
| 最终逐臂评分 | 193 行严格历史复用 + 31 行新答案评分别名，共224行；0未决 | scores.jsonl |
| 原页机制覆盖 | 必查39/39（31改答+8固定未变），另3条接口诊断；共42条审阅 | mechanism_required / mechanism_reviews |

### 实现与对照

本地 Qwen3.5-9B，bf16，冻结视觉和前部语言层，训练最后8层 attention/MLP 的 5,409,792 个 LoRA 参数。两条件均为标准答案 token 交叉熵，不是新配对损失。每组使用128个合成源×patch/rewrite两模式，共256例；普通组为32 clean源及96随机错值源；干预组为32 clean、32近邻实体、32年份错绑、32答案不变交换源。验证使用另外24个合成源。

方法先从保存的旧 QA 原文共同转写最多8条记录，保留原错，再给四臂相同的完整原 QA 图像与页序。patch 支持 update/add/delete，rewrite 输出完整记录；最终回答共同使用禁用 adapter 的基础模型，不传入自由推理文本。语义字段不变或解析失败时，两种接口均保留原答案。相同合并输入按精确指纹共享响应。

这个比较检验的是整个腐败数据组成包的作用，不能单独识别“等答案交换”的贡献。两组都具有结构化正确记录监督，也没有比较“只监督终答”与“监督边关系”。

### 重算命令与证据

在仓库根目录运行；C1 是本报告全部汇总数字的计算命令，C2 重放实际输入和输出，C3 只检查评分契约与完整性，不发送请求。

```bash
# C1
/home/yzx/doct/artifacts/envs/mpdoc/bin/python -B -m src.t030.analyze
# C2
python3 -B -m src.t030.audit --execution
# C3
/home/yzx/doct/artifacts/envs/mpdoc/bin/python -B -m src.t030.grade check
```

正式训练与生成的完整参数保存在 [execution_plan.json](/home/yzx/doct/mpdoc-lab/research/results/T030/execution_plan.json)；固定裁判实际命令为 `python -u -B -m src.t030.grade run --workers 4 --timeout 600`，沿用未修改的 evaluator、gpt-6-luna、max_tokens512、temperature0、add_notanswerable。

关键文件：[完整统计](/home/yzx/doct/mpdoc-lab/research/results/T030/analysis.json)、[逐题生成](/home/yzx/doct/mpdoc-lab/research/results/T030/results.jsonl)、[逐题固定裁判分](/home/yzx/doct/mpdoc-lab/research/results/T030/scores.jsonl)、[实际执行审计](/home/yzx/doct/mpdoc-lab/research/results/T030/execution_audit.json)、[原页机制审阅](/home/yzx/doct/mpdoc-lab/research/results/T030/mechanism_reviews.jsonl)。大 adapter、合成图及安装目录在 `/home/yzx/doct/artifacts/T030`，仓库保存索引与生成代码。

## DEVIATIONS

- 两组正式训练都使用原 PyTorch 参考核。正式推理前为速度安装隔离的 fla-core/flash-linear-attention 0.6.0，只给本轮推理子进程设置 PYTHONPATH；未修改共享环境或 torch。CPU绑定检查和GPU smoke通过后，所有正式生成统一使用该环境。环境哈希进入请求指纹。训练冻结v2原文归档，推理资源指纹补充为v3；训练源码、数据、超参没有改动，也没有按真实成绩选模型。
- 初次 shell 后台启动没有持续运行；后续改为受会话管理的 nohup，保留 attempt/state/log。为补齐推理环境指纹，中止过仅在加载权重的 kernel smoke；没有该次物理生成请求。两个正式 adapter 均只训练一次，2-step训练smoke产物另存。
- “同预算”按预定协议落实为同模型、样本数、步数、样本顺序与调用/长度/像素上限，并披露实际消耗；两组训练监督token并不完全相等。主比较的两patch实际调用、页图及输入/输出token也恰好完全一致。不能称所有四臂实际计算量完全相同。
- 没有修补观察到的模型输出格式后重跑确认实验，没有扩样，没有更换裁判。

## ANOMALIES

- 0104 公共转写输出无效 physical page，四臂共同回退；分母保留。确认24个原正确数值控制中，16题有非空草稿、7题有效空草稿、1题转写失败。因此24/24安全主要反映保留规则，不能说模型逐一核验了全部事实。
- 确认集 ordinary/intervention rewrite 分别有10/12条格式验证失败（各包含上述共同失败）；patch各1条。合并输出解析失败为0。核心 intervention rewrite 的4条失败均漏写id；原始输出同时仍有错误内容，没有被解析器掩盖的正确核心修复。
- 0457 两种 rewrite 保留79.9、63.2，却把只存在于evidence中的数据集名称删掉，丢失数据集与数值的对应，最终共同合并器答NA。0007也从原正确转为NA。不要只用数字是否改变来判断绑定是否保留。
- 0648 展示真实的答案不变错误：原图为6项、其中4项被提及，答案6−4=2；旧草稿漏掉同一篇论文，变成5−3=2，仍得正确终答。当前方法未修复中间遗漏。它是动机实例，不是本方法成功案例。
- 原页审阅还确认0798/0994的章节闭合证据不足、0921的QR计数范围有歧义；这些属于广义范围压力测试，不应全部称为纯实体/年份边交换。

## OWN ANALYSIS

不扩量。主比较完全没有新增真实行为，核心错绑修复条件失败；完整性与预算门虽通过，也不能替代效果门。rewrite比patch低1题不能变成新训练方法有效的证据，因为普通patch也取得相同32/48，且rewrite还受到格式和表示信息丢失影响。

合成绑定恢复的提升证明两种数据包在这个生成分布上产生了可观察差异，但本版训练覆盖主要是两记录的value修复；真实题常有多页、更多或重复记录、指标/范围轴、印刷页码污染，以及需要add/delete的遗漏。上述分布与表示差异是后续若重新设计时应检查的瓶颈，本轮没有通过消融确定各自因果贡献。

结果仅限这一训练配方、单个seed与历史富集样本。dev8与confirm48在PDF层不交，但MMLongBench已被历史开发使用，来源主要是T021 SD/SDP；这不是当前work全量的随机、全新测试集，也不能外推1091准确率或SOTA。bootstrap区间只重采样本批PDF，不包含训练seed与选样不确定性。

本次验证不支持把这版方法作为已有真实提点的论文方案；也不等于证明所有干预绑定训练都无效。保留动机与负结果，停止本版扩量。

## QUESTIONS

无。用户授权的小规模验证已完成；后续重设计与扩大实验未启动。
