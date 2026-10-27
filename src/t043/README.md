# T043 完整支持条件阅读诊断

冻结计划：`research/results/T043/plan.json`。协议：
`research/protocols/T043_T044_evidence_pilots.md`。

数据是既有LongDocURL开发来源的34个双审完整支持题及2接口题，不是冻结MMLongBench
1091底座的重新全量评测。31正式题单页支持、3题双页支持，范围为extract/Understanding。

每个正式题四臂：A为包含认证支持的8页直答；O只给认证支持页，是特权干扰诊断；
B/C保留全部相同8页，分别用普通证据笔记和主体/时间/指标/范围/互补检查笔记再答。
B/C各两次请求，第一阶段3072、最终16384；A/O一次16384。所有组共同使用原终答
抽取和standing gpt-6-luna。O不参与方法扩量门，也不证明自动检索收益。

私有case/原图/wire/GT/逐次判分位于`/home/yzx/doct/artifacts/T043/`。
仓库结果仅含匿名身份、哈希、逐题分数、聚合、配置和审计。

```bash
# 零网络：冻结plan、源代码、case与图像检查。
/home/yzx/doct/artifacts/envs/mpdoc/bin/python -m src.t043.runner check --plan research/results/T043/plan.json

# 真实生成：仅在没有未知pending且GPU0满足空闲要求时；只管理自己的8043服务。
/home/yzx/doct/artifacts/envs/mpdoc/bin/python -u -m src.t043.runtime run --plan research/results/T043/plan.json

# GPU已释放且生成完整后，通过未改的standing evaluator判分。
/home/yzx/doct/artifacts/envs/mpdoc/bin/python -m src.t043.grade run --plan research/results/T043/plan.json --workers 4

# 必须先核真实wire/GT/原裁判/完成收据，再看统计；以下两步均零网络。
/home/yzx/doct/artifacts/envs/mpdoc/bin/python scripts/audit_t043_results.py --plan research/results/T043/plan.json
/home/yzx/doct/artifacts/envs/mpdoc/bin/python -m src.t043.analysis --plan research/results/T043/plan.json
/home/yzx/doct/artifacts/envs/mpdoc/bin/python scripts/audit_t043_results.py --plan research/results/T043/plan.json
```

请求在发出前durable登记；收到原始body后先落盘再解释。生成未知传输或基础设施500
阻止自动恢复。新裁判协议只允许预登记的连接/超时失败最多一次显式新请求，保留原
失败，不重发孤立pending，不把无效裁判标签算作0。执行失败保留完整分母计0。

`scripts/finish_t043_pilot.py`可等待本研究完整生成和GPU释放后顺序执行判分、独审、
统计和再次独审。数值门未过则停止当前代理提示配方；数值门通过还须至少3项双审
原图认证真实修复，之后才能运行已准备且无GT选页的自然确认。自然确认通过事前门，
才授权同一自动方法的1091全量。当前诊断不是对尚未训练的成组学习目标的效能证明。
