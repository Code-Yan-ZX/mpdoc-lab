# T045 — 原服务有限运行保险偏离记录

记录时间：2026-10-28 16:09 UTC，首次激活前；实际激活1793203760.868848（16:09:20 UTC）。原科学计划与freeze均不改。

原计划科学截止Unix1793310344（2026-10-29 21:45:44 UTC），总生成9000、每题64调用；原服务supervisor另实现12小时自动退出，2026-10-28 21:46:53 UTC到期。当前原生DocLens多候选与DocPilot工具流程仍运行，16:05 UTC正式各48/160、71/160，未见workflow abort；按当前耗时明显需要超过服务12小时。不能据当前四组分数提前停止慢对照。

用户已授权固定模型直接实验。操作者据此决定使用此前独审通过的 `scripts/t045_server_lease.py`，有限延续同一原live服务到原科学截止之前，不另开服务、不重新开始计时。此举明确偏离原supervisor的12小时运行限制，不补称原协议本来就无此限制，也不延长科学截止或任何请求预算。

保持原GPU2、supervisor595219、server595227、engine595646、同BF16 Qwen3.5-9B权重/alias/8045端口、131072上下文、256图上限及所有实际科学代码/输入/seed/解码/原始记录不变。T046已完成，T047若启动只是该原服务的独立有界客户端，不能控制此保险。

执行使用已审SHA `b4a8c54155da3d83d1253bc0844c3b0dd7157e4ac88ce774a7e447039b21c4b7`，38项离线测试与独立收据见 `results/T045/server_lease_preparation.json` / `server_lease_independent_review.json`。先验证独立user timer及脱离激活进程的同scope watcher均就绪，再仅SIGSTOP原supervisor；不暂停server/engine，不操作其他任务。原科学截止前60秒或原完成/中止/STOP_SERVER标记触发时恢复原supervisor，由它执行原TERM/KILL释放。恢复保险失效则立即恢复原owner；host/common-scope终止等原边界照实保留，不宣称永不中断。

实际pidfd身份、激活/信号/恢复事件、独立timer状态及有限截止记录于 `/home/yzx/doct/artifacts/T045/server_lease/`；激活静态收据另存 `results/T045/server_lease_activation.json`。激活后helper保持字节不变。恢复cleanup请求不等于GPU已释放；最终必须核验当前595227/595646身份消失及相应原owner释放收据，不能用旧592150的释放文件顶替。
