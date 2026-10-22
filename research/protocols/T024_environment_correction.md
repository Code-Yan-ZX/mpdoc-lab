# T024：下游生成前的检索环境纠正

2026-10-22。80题成员、顺序、摘要、选页/QA代码、配对seed和预算均不改。当前尚未调用任何下游选页/QA模型或裁判。

第一轮候选预检用了mpdoc环境。源码 `_cpu_embedding` 虽与T021冻结源码一致，但 `src/t021/run.py` 的 `ENVS(sd='docmemo', sdp='mpdoc', ...)` 及T021实际执行日志显示，官方SD查询编码真实运行于 `/home/yzx/doct/artifacts/envs/docmemo/bin/python`。docmemo使用torch2.6.0、transformers4.50.3、colpali-engine0.3.9、peft0.14.0；mpdoc当前对应2.13.0、5.17.0、0.3.18、0.20.0，ColQwen类继承和forward路径不同。权重控制文件和分片stat与T021记录一致；未发现projection权重/偏置缺失导致随机初始化的证据。

因此第一轮80份mpdoc候选完整移入 `research/results/T024/preflight_mpdoc/`，哈希/原路径映射和无效原因见 `preflight_archive.json`。它们不进入正式候选比较，不删除或改写，不将其72同集合/8不同集合的数字称为正式检索结果。第一阶段原freeze及原代码保留。

新增provenance_v2.py及retrieval_freeze_v2.json，在任何正式查询重新计算前绑定真实docmemo可执行路径、依赖版本/第三方模型源码和同一80题/资源；仍走同一官方原custom_generate_reply，CPUfloat32/4线程、原排序、同样的候选捕获边界。先1题smoke，验证实际路径与记录；再resume余79题，不能反复调参直到匹配旧候选。历史候选仅用于生成完成后的描述性来源核验，不替代fresh计算。新候选重新冻结后才执行共同legacy下游。

这是纠正执行环境，使“官方在线”对应T021实际定义；不改变检索算法、精度、摘要、样本或新方法。第一轮80次编码、两次冷载及134.480秒CPU进程占用全部计入预检成本，正式80次编码另列，CPU准备累计仍受原2小时上限约束。原单GPU3小时服务上限不变，服务加载/等待均计入实际占用，不把等待删去以美化成本。T021/T023固定资产及成绩原样保留。
