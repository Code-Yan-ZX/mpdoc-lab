# T037 摘要遗漏感知的证据选页

实施[T036提案](/home/yzx/doct/mpdoc-lab/research/protocols/T036_navigation_pilot_proposal.md)，
精确规则见[T037协议](/home/yzx/doct/mpdoc-lab/research/protocols/T037_omission_navigation.md)。
目标是外部新48题/48PDF的一次性投资筛选；不训练，不把小试当成SOTA证据。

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

`scorer_probe`在批量摘要前，用3次真实共享评分检查合成保留/遗漏线索和重复/未知源；不产生QA准确率或调参。

`runtime`只管理自己拥有的8037服务，跨准备/接口/正式共享8小时GPU账；
全部工作还受48小时绝对截止限制。其他进程不受管理。

`grade`沿用未改动standing `gpt-6-luna`与`add_notanswerable=True`，192条正式
结果齐全后才判分。`analysis`检查配对门和源图机制门；缺少认证不能通过。
原始数据、完整提示、wire及逐题预测在`/home/yzx/doct/artifacts/T037`；仓库中
只交付源码、可复算索引、身份、汇总与脱敏逐题表。

执行入口（工作目录为仓库根，使用研究Python环境）：

```bash
PY=/home/yzx/doct/artifacts/envs/mpdoc/bin/python
$PY -m unittest discover -s src/t037 -t . -p 'test_*.py' -q
$PY -m src.t037.data all
$PY -m src.t037.data audit
$PY -m src.t037.prepare extract
$PY -m src.t037.prepare candidates --gpu 0
$PY -m src.t037.prepare capacity
$PY -m src.t037.prepare summary-jobs
$PY -m src.t037.runtime serve --plan research/results/T037/preparation_plan.json
# 在另一个终端执行summarize；服务在准备完成后自动释放。
$PY -m src.t037.scorer_probe check --plan research/results/T037/preparation_plan.json
$PY -m src.t037.scorer_probe run --plan research/results/T037/preparation_plan.json
$PY -m src.t037.summary_runner run --workers 2
$PY -m src.t037.prepare build-plan
$PY -m src.t037.prepare freeze
$PY -m src.t037.runtime serve --plan /home/yzx/doct/artifacts/T037/confirm/plan.json
# 在另一个终端先完成独立接口，再运行正式48题。
$PY -m src.t037.runner run --plan /home/yzx/doct/artifacts/T037/interface/plan.json
$PY -m src.t037.runner run --plan /home/yzx/doct/artifacts/T037/confirm/plan.json
$PY -m src.t037.grade check --plan /home/yzx/doct/artifacts/T037/confirm/plan.json
$PY -m src.t037.grade grade --plan /home/yzx/doct/artifacts/T037/confirm/plan.json
$PY -m src.t037.analysis --plan /home/yzx/doct/artifacts/T037/confirm/plan.json
```

运行前应查看数据/容量/独立审核结果。上述命令不是所有阶段均已运行的声明；
实际状态与成本以`research/results/T037`收据和报告为准。失败不通过改题或
增加调用绕过；通过继续门也只取得更大独立确认的资格。
