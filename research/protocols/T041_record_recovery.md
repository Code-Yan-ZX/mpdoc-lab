# T041 — 原始响应不变的记录层技术恢复

2026-10-26首次正式阶段产生7physical/9logical后，collect_results误拒记录。两位独立
复核及ROOT一致确认：23个已发physical均HTTP200/stop且结清，27个logical均与原wire
重算的canonical JSON字节完全相同。仅mmlb-0841 B/C中性别名的单位维度内层tuple在
JSON落盘后变list，Python对象直接==误报；预测、类型、程序数值、错误、状态、source、
usage和rawSHA均未改变。不是模型能力失败或新QA配方。原故障与日志保留，不改历史raw。

沿用户“跑了看下这个创新点是不是可行呢”的明确授权修复此实现缺陷并继续。新独立
recovery.py适配器只把runner._result返回值做规范JSON往返，随后仍用原相等检查；
输入/输出的canonical JSON字节相等是前置守卫。原冻结7源码、plan、manifest、模型、
提示、原GT、32分母、全部阈值和seed不变。适配器与本文件SHA在首次恢复调用前另行
冻结和提交。所有后续runner/grade/analyze/account经同适配器入口，记录该技术偏离。
绝不改写已存27logical、不重发已结清23physical、不重新判已有有效5个裁判；只续未发
任务。剩余formal79physical，后续dev/formal判分仍沿原站立裁判与既有上限。

停止过程中自有服务实际退出，但原runtime清理身份竞态留下未结清GPU start。只有
独立只读证据确认原wrapper/child/engine PID均不存在、私有组为空、8042关闭及GPU无
原进程后，才允许追加人工审计end，不删旧start/worker故障记录。以证据采集结束Unix
减原start作为保守占用上界，明确不是精确实耗；将GPU已释放后的间隔也扣预算，原
14400秒与20:50截止不重置。原worker和账本归档，并绑定审计与结清收据。

新服务仍同GPU0/8042；如原runtime再有清理竞态，只在相同强证据下人工结清上界，
不向身份未确认的进程发信号。恢复驱动只顺序调用原模块，不改实际prompt/prediction。
最终报告分别列原模型结果/格式0/技术中断与恢复、所有物理调用、上界成本与此前T040
成本；不能把技术修复本身当机制修复、效能增益或创新证据。
