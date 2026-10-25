# T033：跨页视觉对应与对齐的可行性验证

**状态：DONE / STOP_BEFORE_QA（2026-10-25）。** 已实现同源tile重排与独立执行/评分/统计接口，完成缓存清点和12例原图核对；未达到预登记真实性门，因此没有启动GPU、QA、裁判或训练，也没有自动matcher或准确率结果。

冻结底座为[sd_docmemo_summary_v1](/home/yzx/doct/mpdoc-lab/research/baselines/sd_docmemo_summary_v1.json)，T029 `s1c0p0`、replica1。T032负结果和全部旧资源保持原身份。新方法前景并未因用户授权而提高；[协议](/home/yzx/doct/mpdoc-lab/research/protocols/T033_cross_page_alignment.md)要求先证实真实需求，再考虑模型实验。

实现分工：

- `inventory.py`：标准库CPU清点，只读取身份、公开问题、实际选页、布局及源索引；不读取QA正确性、答案或证据页。固定token规则仅提供旧粗缓存线索。
- `prepare.py`：从原PDF裁tile，等比例缩放/补白；同一tile只渲染一次，P/R/X仅置换位置，逐块核对最终图集像素。可见ID由源页/bbox排序生成`t00…`，不编码人工对应key。至少两个对象在相同两或三页各有一个tile，才能构成非平凡对齐。
- `runner.py`：独立T033路径/四臂/限额/HTTP证据，A保留原底座请求，未知结果不自动重发。
- `grade.py`：原standing evaluator、gpt-6-luna、512/temp0/include NA，失败0与同题同预测共享；没有实际调用。
- `runtime.py`：独立8033端口、GPU0所有权及累计4h守卫；只做了CPU接口检查，没有启动服务。
- `analysis.py`：完整配对结果门、物理PDF簇统计、失败贡献及预登记继续门；没有生成真实成绩。

四臂为A原始整页、P按源页组织、R固定随机位置、X按人工复核对应组织。P/R/X要求相同tile位图、次数、画布、尺寸、来源标注和提示，仅位置置换；A不是等成本对照。人工对应仅供oracle诊断，不是自动方法。当前没有合格的`oracle_anchors.json`、正式`plan.json`或生成freeze，不应把12例真实性审阅文件直接当成QA病例集。

复核现有CPU清点：

```bash
cd /home/yzx/doct/mpdoc-lab
/home/yzx/doct/artifacts/envs/mpdoc/bin/python -m src.t033.inventory
```

相同输入允许字节一致复跑；有意更改来源时必须新输出路径，不能覆盖旧清点。完整外部索引由[selection_source_indices.json](/home/yzx/doct/mpdoc-lab/research/results/T033/selection_source_indices.json)绑定。

[12项实现检查](/home/yzx/doct/mpdoc-lab/research/results/T033/implementation_checks.json)均为合成/静态检查，不是活服务端到端验证。[prepare门实际拒绝收据](/home/yzx/doct/mpdoc-lab/research/results/T033/decision.json)记录空合格病例集在加载processor前即停止。`check`模式也需要有效freeze/plan；当前缺少它们应拒绝，不应为跑通而造plan。

[0296原图预览](/home/yzx/doct/mpdoc-lab/research/results/T033/preview_receipt.json)实际渲染4个源tile和3种布局，并核对像素恒等，但只展示方法名称对应，缺少表格数据/header，`evaluation_ready=false`；不能回答原题，也不计入合格oracle病例。对应图在`/home/yzx/doct/artifacts/T033/preview_0296/`。

代码可用于以后明确重开时的准备；本轮停止，不运行`serve`、`runner run`或`grade grade`。结论和限制见[报告](/home/yzx/doct/mpdoc-lab/research/reports/T033_report.md)。
