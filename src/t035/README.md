# T035：32题局部证据读取上限验证

用户授权的一次32题内部诊断，16旧错/16旧对、每题不同物理PDF。目标是决定是否值得研究新的视觉证据读取能力。预登记见[协议](/home/yzx/doct/mpdoc-lab/research/protocols/T035_reading_upper_bound.md)。本轮无训练，最长一天。

A为冻结底座实际QA原PNG；B为全部原页概览及源定位局部图（结果复核发现0071算法局部截短，完整性局限见报告）；C为A加原始局部文字/表结构转录；D为同B概览加固定问题/布局/原生文字算法的自动裁片和源文。B/C使用特权源定位，只作有上述局限的诊断；D无额外模型调用。纯视觉信息不人工编成答案填进C。

四臂相同Qwen3.5-9B、同题seed、统一最终提示，每臂一次QA、8192输出上限；每题视觉token上限严格等于A原图总量，文字辅助字段上限24000字符。B/D复用逐字节相同概览，用同一等比渲染器分配余视觉预算；A/C逐字节相同。实际输入/输出token、CPU预处理、自有GPU服务及裁判费用分别记录。

模块：`data`按预定分层冻结32题及恢复108张原始图；`prepare`生成四臂输入并冻结；`runner`持久化单次请求/响应、精确同payload共享和恢复；`runtime`只管理自有GPU0/8035，累计4小时与一天绝对截止；`grade`沿用standing gpt-6-luna原评测契约；`analysis`要求完整128条结果并分别检查B/C研发门、自动D实现比例及源图机制门。

所有真实调用前，32题oracle注释由另一代理逐图交叉审阅。代理只记录原始证据、完整标题/行列/图例和转录局限，不读取GT答案或旧预测，不充当正式裁判。source review、输入准备、模型科学源码和预算均保存SHA。

CPU检查与只读状态：

```bash
/home/yzx/doct/artifacts/envs/mpdoc/bin/python -m unittest src.t035.test_runner src.t035.test_analysis -q
/home/yzx/doct/artifacts/envs/mpdoc/bin/python -m src.t035.runner check
/home/yzx/doct/artifacts/envs/mpdoc/bin/python -m src.t035.grade check
/home/yzx/doct/artifacts/envs/mpdoc/bin/python -m src.t035.runtime status
```

执行次序为prepare/freeze → 独立preflight → 固定首题四臂技术smoke（结果仍计正式分母）→其余预定四臂 →释放GPU→全部128条固定裁判→完整统计与机制审阅。完整及未知响应都不能自动重发；有效裁判不重评。不使用模型中途正确率调参或换题。

仓库结果在`research/results/T035`，原图、高质量裁片、压缩HTTP wire及trace在`/home/yzx/doct/artifacts/T035`。与T034及旧基线完全独立，研究累计费用不因技术修复重置。达到预设门槛仅获得讨论后续独立训练的资格；未达到就停止本读取路线。

已完成：128逻辑结果/128固定标签、0未决。A/B/C/D=16/15/17/16，旧对保留14/12/14/13；B/C各仅0141一项源图认证读取修复，未过预设数值/保护/机制门，决策`stop_this_direction_change_direction`。停止本版读取路线，无训练、不扩量、不在本批题调参。GPU1111.176秒已释放，128物理QA/65物理裁判；报告明确B0071局部完整性漏检、题意歧义及A0628执行失败混杂，不外推通用完美oracle上限。最终[报告](/home/yzx/doct/mpdoc-lab/research/reports/T035_report.md)与[逐题配对](/home/yzx/doct/mpdoc-lab/research/results/T035/paired.csv)可复算。
