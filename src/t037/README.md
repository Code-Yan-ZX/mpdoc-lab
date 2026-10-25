# T037 摘要遗漏感知的证据选页

实施[T036提案](/home/yzx/doct/mpdoc-lab/research/protocols/T036_navigation_pilot_proposal.md)，
精确规则见[T037协议](/home/yzx/doct/mpdoc-lab/research/protocols/T037_omission_navigation.md)。
目标是外部新48题/48PDF的一次性投资筛选；不训练，不把小试当成SOTA证据。

本次已结案：v1与唯一v2实际合成语义门均失败，当前评分配方停止。正式48题、摘要、实际题导航/QA和裁判均未调用；不是选页效能结果。累计5次合成调用、3168token，GPU29.064分钟，服务已释放。

`data`锁定官方LongDocURL发布版本，校验压缩包SHA、1基页码和物理页数，按
seed3701选single24/multi24及独立接口2份。SHA、标题、正文、文字页面及微缩
原图指纹排除旧文档和新集合内近重复。答案只在独立artifact标签中。

`prepare`提取可定位原始文字块，用原ColQwen2.5在全部页上取得共同top30候选，
用DocMemo原配方生产与问题无关的静态摘要，再生成共同输入与冻结清单。
每页导航摘要320token，原文2块×96token，缺失源文字保留unknown。

`selector`严格解析一次共同评分。B按相关性，C/D共用MMR与去重覆盖：
`0.7*page_relevance - 0.3*max_redundancy + 0.3*marginal_coverage`；
C的单元权重为r，D为r*(1-c)，其余计算相同。相近单元以0.9词集合Jaccard
且有序数字字面量一致才聚成线索簇，一簇只覆盖一次；簇权重为成员单元权重的最大值，任一含该线索的
有效原页均可覆盖，因此这是线索簇级遗漏权重，不是每个被选页的局部压缩损失。
覆盖分母为候选页内最大有效簇数，至少1。

`runner`同时期运行A摘要导航和共享B/C/D源评分，最多8张150dpi原页、每阶段
8192输出、文本导航20k、上下文131072。B/C/D阅读提示与overview逐字相同，
唯一区别是原页集合。官方题号、证据页及题型不进入提示。相同完整payload可
物理复用，每臂仍计完整逻辑成本。未知请求和已失败传输不自动重发。

`scorer_probe`在批量摘要前检验真实共享评分器的保留/遗漏信号。v1 的3次实测语义门失败，原始线材、代码和成本已完整[封存](/home/yzx/doct/mpdoc-lab/research/results/T037/attempts/scorer_v1/attempt_manifest.json)。按原T036允许的正式试验前接口校准，只做[一次 v2 提示澄清](/home/yzx/doct/mpdoc-lab/research/protocols/T037_scorer_repair_v2.md)，用独立固定新事实做2次检查。v1 不改写为通过；当前2次与历史3次累计5次，不产生QA成绩。v2失败则停止当前评分配方，不做v3。

`runtime`只管理自己拥有的8037服务，跨准备/接口/正式共享8小时GPU账；
全部工作还受48小时绝对截止限制。其他进程不受管理。

`grade`沿用未改动standing `gpt-6-luna`与`add_notanswerable=True`，192条正式
结果齐全后才判分。`analysis`检查配对门和源图机制门；缺少认证不能通过。
原始数据、完整提示、wire及逐题预测在`/home/yzx/doct/artifacts/T037`；仓库中
只交付源码、可复算索引、身份、汇总与脱敏逐题表。

执行入口（仓库根目录，研究Python环境）：

```bash
PY=/home/yzx/doct/artifacts/envs/mpdoc/bin/python
$PY -m unittest discover -s src/t037 -t . -p 'test_*.py' -q
PYTHONPATH=/home/yzx/doct/mpdoc-lab $PY research/results/T037/audit_scripts/final_stop_audit.py
```

`driver check`是只读执行预检；当前会因已记录失败拒绝继续，这是预期保护。
`driver run`为原登记的分阶段入口，本次不得重跑：CPU与容量门、复用1500个已校验摘要作业、v2合成门、摘要、接口、
正式48题、完整性门、统一判分和分析。独立源图机制认证仍需在全部判分后完成。
任何失败或未知物理调用都阻止自动重试；不得删除日志后重跑。v1阶段日志已随
明确登记的v2修复封存，GPU全局账本继续累计。

原始 `preparation_plan.json` / `preparation_freeze.json` 保持v1字节，v2使用单独的
`preparation_v2_plan.json` / `preparation_v2_freeze.json`，并绑定历史失败清单和修复协议。
已结案的实际状态以[报告](/home/yzx/doct/mpdoc-lab/research/reports/T037_report.md)及
`research/results/T037`收据为准。上述命令不表示所有阶段已运行；尚未运行的48题
不能给出效能结论，通过继续门也只取得更大独立确认的资格。
