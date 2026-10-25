# T034 组合条件视觉证据绑定

用户授权的56题内部机制小试，dev8/confirm48；冻结SD+DocMemo摘要底座的实际QA原页不变。协议见[完整预登记](/home/yzx/doct/mpdoc-lab/research/protocols/T034_compositional_binding.md)。

已完成，停止本版扩量：确认U/I/J均22/48，J−I1胜1负净0，旧正确24题J保留21，源图认证修复0；168条全评、0未决。独立终审通过，GPU服务已释放。见[报告](/home/yzx/doct/mpdoc-lab/research/reports/T034_report.md)和[配对数据](/home/yzx/doct/mpdoc-lab/research/results/T034/paired_confirm.csv)。

共享Qwen3.5-9B视觉reader生成问题操作数、条件、原子候选事实和逐字段匹配依据。U不筛，I独立加减分，J执行条件合取、原子来源一致性、重复/冲突检查。J是本轮可执行约束原型，没有训练新权重。三臂共用取证返回、原图和最终回答模板，逻辑上各2次模型请求、2×8192输出上限；实际token和时间单列。unknown保留，不把拒绝一条候选自动解释为整个文档不可答。

模块：data负责固定规则选题和暴露标记；prepare复原原请求图像并冻结；binding执行匹配；runner持久化单次生成/共享reader和精确同payload响应；runtime只管理本任务GPU0/8034服务；grade沿用standing evaluator；analysis汇总逐PDF聚类和控制题保护。

只读复核：

```bash
python3 -m unittest src.t034.test_binding src.t034.test_runner -v
/home/yzx/doct/artifacts/envs/mpdoc/bin/python -m src.t034.runner check --split all
/home/yzx/doct/artifacts/envs/mpdoc/bin/python -m src.t034.grade check --split all
/home/yzx/doct/artifacts/envs/mpdoc/bin/python -m src.t034.runtime status
```

执行顺序（新请求只能针对冻结计划执行，完成后不重跑择优）：

```bash
/home/yzx/doct/artifacts/envs/mpdoc/bin/python -m src.t034.prepare prepare
python3 -m src.t034.prepare freeze
/home/yzx/doct/artifacts/envs/mpdoc/bin/python -m src.t034.runtime serve
/home/yzx/doct/artifacts/envs/mpdoc/bin/python -m src.t034.runner run --split dev
/home/yzx/doct/artifacts/envs/mpdoc/bin/python -m src.t034.runner run --split confirm
/home/yzx/doct/artifacts/envs/mpdoc/bin/python -m src.t034.grade grade --split all
```

原图、压缩HTTP请求/响应、逐题trace位于`/home/yzx/doct/artifacts/T034`；仓库结果保留SHA、reader、selection certificate和每臂最终预测。原取证/JSON错误、无效终答与未知传输结果分别保留；不以重抽、删除样本或换裁判掩盖失败。

`judge_recover`只处理已归档的一次连接失败，其恢复已成功且不可再执行。`grade check`只展示active journal的61次成功；包含原连接失败的研究总计62及1次未知usage，以`analysis_confirm.json`和独立终审的跨事件账为准。共享reader、精确payload别名和归档旧请求均只计一次物理费用。
