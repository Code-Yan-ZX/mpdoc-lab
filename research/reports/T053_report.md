# T053：全1091题ViSAR移植比较

完整1091题/132PDF、Qwen3.5-9B、gpt-6-luna已结清。固定top10为671/1091（61.50%），ViSAR最多10页为591/1091（54.17%）。

ViSAR相对固定top10：77胜157负，净-80题（-7.333pp）；PDF聚类95%区间[-10.344908683945892, -4.331779493752857]pp；精确McNemar p=1.85141e-07，后者假定题目独立，存在同PDF依赖限制。已知执行失败分别88/193，完整分母保留。

平均读页9.993→3.417。完整逻辑成本、实际新增物理调用、token小计、未知usage、单/多页及不可答分层见[summary.json](/home/yzx/doct/mpdoc-lab/research/results/T053/summary.json)；逐题配对见[paired.json](/home/yzx/doct/mpdoc-lab/research/results/T053/paired.json)。离线查询编码与原缓存复用成本见检索收据。相同完整payload共享真实生成与同答案判分，逻辑方法成本各计一次。

这是开源ViSAR原算法在本地ColQwen2.5-v0.2/9B阅读器上的移植比较；全部MMLongBench题目此前曝光，是开发集。服务本轮统一64k/32图、eager、关闭MM缓存、显存0.47与旧131k配置不同，历史分数不能当同期等预算对照。方法、输入、seed和评估在本轮首请求前冻结；评估目录未改。本报告不主张原创或外部SOTA。复杂源级修复归因尚未完成，不能把净分数全部归为纯检索修复。

复算：`/home/yzx/doct/artifacts/envs/mpdoc/bin/python scripts/t053_recompute_completed.py --execute`。原始请求/响应位于`/home/yzx/doct/artifacts/T053/wire`，裁判位于`/home/yzx/doct/artifacts/T053/judge_wire`，均在账本中有SHA索引；协议见[实验协议](/home/yzx/doct/mpdoc-lab/research/protocols/T053_visar_full.md)。计划SHA：`c829476d39db6b0de55807182ebd4f88a3e50a3c6b33533865d2f82f05ccccc0`。


## User-requested stop and restart

2026-11-06恢复用户此前叫停的实验。原108结果和标签原样复用；两条停机未结请求及未知usage永久保留，各一次相同完整payload技术replacement，全部110旧调用计入累计预算。原方法、原failed smoke门和绝对截止不变。新增服务由GPU1同型单卡承载，绑定独立ready/权重/PID-start/socket；本轮是开发集技术恢复，不是独立确认。全部统计前使用恢复感知校验器逐条核验物理来源；原统计函数仅替换该校验器的导入，计算不变。实际累计物理调用和两个旧unknown见summary.user_restart及resume_20261106/recovery.json。

<!-- T053_POSTHOC_DIAGNOSTICS -->

## 全量后描述性诊断

最终判分均已结清，本轮服务已按generation_complete正常释放。固定top10/ViSAR的navigation_only失败为49/161题。配对77胜157负中，固定臂失败而ViSAR答对20题；ViSAR失败而固定臂答对72题，对应净差−52。两臂均有有效终答的862题中，固定599对、ViSAR571对，对应净差−28；两项合计全量−80。这是按输出状态事后分层的描述性恒等分解，不证明格式修复能追回52题，也不能据此删掉失败题重报准确率。跨页群净少49题；证据漏选与终答行为的源级因果审计仍未完成。

上述诊断来自`posthoc_diagnostics.json`；只复算诊断使用同一脚本的`--diagnostics-only`，不调用模型或裁判。完整复算使用`--execute`，在阻断网络的上下文中重放已有响应；原统计函数只替换物理来源校验器的导入。
