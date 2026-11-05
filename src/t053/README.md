# T053：完整1091题开源ViSAR移植比较

两臂固定top10与ViSAR最多10页共享ColQwen2.5-v0.2及Qwen3.5-9B完整页阅读器。全部样本为既有开发数据，评分固定gpt-6-luna原prompt。科学范围、预算、技术恢复与移植偏离见 [协议](/home/yzx/doct/mpdoc-lab/research/protocols/T053_visar_full.md)。

明确执行的有限监督入口：

```bash
/home/yzx/doct/artifacts/envs/mpdoc/bin/python scripts/t053_workflow.py --execute
```

它等待全1091题的检索和资源收据结清后，检查GPU2真实余量并启动自有64k/0.47显存比例服务，冻结本轮源码和资源，实际运行6题技术smoke，再生成2182个逻辑结果并逐步判分。DocAtlas独立CPU评审通过时共用服务跑其固定接口及160题；共享任务结束自动释放服务。主服务最长48小时，不管理他人进程。不要在已有supervisor或service_attempt后重复调用入口；先读实际日志和未决账本。

查看进度：`research/results/T053/` 的 `supervisor_launch.json`、`full_launch.json`、`generation_requests.jsonl`、`arms/*/results.jsonl`、`judgments.jsonl`；模型及工作流日志位于 `/home/yzx/doct/artifacts/T053/logs/`。`generation_finished.json`仅指生成完成；`analysis_complete.json`要求全1091x2有效标签，并写 `summary.json` 和 `research/reports/T053_report.md`。未结清项不会伪装成0分或删分母。

接线检查：

```bash
/home/yzx/doct/artifacts/envs/mpdoc/bin/python -m unittest src.t053.test_runner src.t053.test_runtime_judge -q
```

离线复算（必须已有全部标签）：

```bash
/home/yzx/doct/artifacts/envs/mpdoc/bin/python -m src.t053.analysis
```

原始模型wire、图片数据、查询多向量与中间矩阵放在 `/home/yzx/doct/artifacts/T053/`，仓库保留小型索引与SHA。原数据、旧实验和评估代码不变。
