# T056 首QA前的加载技术恢复

登记时间：2026-11-08。原计划与104份科学payload不改。

原GPU0/8056服务已通过17份模型文件SHA校验，GPU及模型架构正常；但XFS上的默认
safetensors mmap逐片加载缓慢，首片约198秒，第二片仍在进行。旧owner的1200秒
readiness上限从SHA校验前计时，按当前进度有在首QA前终止的风险。

在确认无generation/judge dispatch且未ready后，仅停止此次自有owner及其自建服务组。
完整旧server/verification/release/log/hand-off记录归档至artifacts/T056/service_attempts/1；
不得动节点、关系、PDF、payload、原plan和任何已有科学结果，不得停止其他进程。

允许一次明确技术重启：同GPU0、8056端口、原9B BF16、同64k/.47/2seq/32图/cache0/eager，
只追加vLLM官方加载选项`--safetensors-load-strategy prefetch`，把启动等待上限改为3600秒。
仍受原plan.service_deadline_unix与研究8小时截止约束。两次启动墙钟均累计结算。
预取只改变checkpoint I/O方式；模型文件再按原manifest核对，数学/QA/裁判参数均不改。

新launcher源码单独哈希登记并提交，在任何科学请求前完成记录。所有实际服务命令和
ready身份留存；原科学输入manifest继续严格校验。旧handoff若已因停服退出，归档其
开始/失败标记后只明确重启一次；不重放或掩盖未知的科学请求。
