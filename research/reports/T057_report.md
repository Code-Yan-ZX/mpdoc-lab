# T057 — 作者训练AgenticOCR提取器的本地受控小试

- Status: RUNNING；提取与A/B全部完成，DocLens正式运行中，尚未判分。
- 当前冻结plan SHA：`c3d9e8d6c29bdb92698b0df99c9a9a6192181b56bfd4a899c89e74c5fedbc960`。
- 默认单GPU0；原研究截止2026-11-09 03:32:50 CST，提取阶段截止00:20:36 CST，不因恢复重置。

## SUMMARY

检验作者训练后的AgenticOCR-4B＋真实MinerU动态裁图识别，在同一原Qwen3.5-9B回答器上，
是否优于同top5原页＋完整本页原生文字/缓存MinerU文字的直接读取；另保留同期DocLens完整方法强对照。
纯ID SHA选定2接口和24正式、每题不同物理PDF，不按旧预测或分数换题。
全部为历史曝光开发集，未训练自研模块；不是原论文完整系统复现、独立泛化或SOTA证据。

## RESULTS

正式准确率尚未产生。分母固定24；A/B各26份逻辑结果（含2接口）已完成；L接口2份完成、正式运行中。全部完成后用standing判分。

三臂接口门6/6格式成功；正式A24题格式成功，B23题成功＋1题`missing_terminal`（mmlb-0785，已收200/stop，原输出保留，不重采样）。此处仍不是正确率。

提取阶段检查点：2接口＋24正式、共130页全部成功，无解析默认空列表、失败页或未完成页。
正式120页中52页为合法空证据，接口10页中2页为空；此处不推断答题正确性。
684个物理HTTP全部已收200：提取器263次；MinerU421次（作者循环工具2次，最终证据OCR419次）。
接口技术门PASS；4B/MinerU均released=true且全部18个登记进程身份已退出。
直接来源：`extractions.jsonl`、`extractor_smoke_gate.json`、`generation_requests.jsonl`及ART服务release记录。
接口技术门不使用答案正确率。

## EXECUTION AND COST

初次启动与环境恢复均在ready前中止，两次皆0模型HTTP/0判分/0预测，不作为方法执行失败或准确率0。

| 已完成启动诊断 | 同卡owner墙钟并集（秒） | 登记且已退出进程身份 |
|---|---:|---:|
| attempt0：错误CUDA_HOME使FlashInfer找不到nvcc | 603.378249 | 13 |
| attempt1：KV profile得到−8.4GiB | 397.986362 | 10 |
| 两次合计 | 1001.364611 | 23 |

以上是含初始化、校验与释放的owner墙钟，不是GPU kernel时间。
CPU编译预检三轮子进程elapsed合计383.361秒、首始末终跨度461.601秒；不计GPU服务时间。
初次debug设置错误及短release窗口超时均保留，最终CUDA12.9/O3 sampling编译和动态加载PASS，
torch CUDA未初始化、0 GPU kernel调用；不能代替GPU实际接口验证。

统计命令：结清后运行`/home/yzx/doct/artifacts/T057/venv/bin/python scripts/t057_analyze.py analyze`。
逐启动成本可由`startup_recovery_audit`、`additional_startup_audits`和原归档release记录CPU重算；
完整来源见`research/results/T057/startup_attempts/attempt0/archive.json`及`attempt1/archive.json`。
全部未来真实请求/usage/未知和图像暴露将按原始wire结算。

## DEVIATIONS

固定top5隔离提取作用，未执行作者top30/reranker/邻页扩展；reader采用原9B，非论文主reader。
A/B共享候选池及官方全页面积编码，B可按作者逻辑省略空证据页；不称实际输入页数相同或等token成本。
L保留完整导航/定位/8答案采样/裁决，页池与计算量不同。

启动环境修复仅对自有child指定完整CUDA12.9和独立FlashInfer workspace，保留原sampler/no-repeat处理器。
其后针对显存profile登记串行启动（MinerU ready后才加载4B），三个服务显式video:0。
全部实际请求仅含PDF静态图像；image数量/分辨率、上下文、显存比例、权重、生成参数及预算不变。
保留MM图像预热，未通过跳过图像profile启动。两次旧plan、源码和raw均逐字节归档。

## ANOMALIES

attempt0根因：继承CUDA_HOME为冒号列表，实际nvcc路径不存在。
attempt1已越过编译，KV初始化失败；源码证明整卡free-memory变化会进入本服务profile，
同时未关闭的视频默认上限触发14336-token video预热。日志不足以定量归因全部负值。
两次所有登记进程均释放，无接口题或方法得分。

## OWN ANALYSIS

接口和正式提取已完成；等待原9B三臂回答及standing标签，不从初始化失败或提取终止状态推断准确率。
新模块或表格上下文改进须等全部B−A分歧来源复核后再判断。
固定权重的训练PDF重合尚未完成核验，不能宣称无泄漏；见`training_overlap_review.md`。

## QUESTIONS

无；继续按冻结方案执行。
