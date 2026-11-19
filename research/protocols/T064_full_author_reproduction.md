# T064：官方 InSight-doc 全量受控复现

## 授权与研究问题

2026-11-19 用户原话：

> 什么意思呢 就是咱们局部复现算是成功了是么？还是咱们的创新点 成功了呢。需要跑全量的话 可以直接下发实验跑全量呢

T063 成功跑通的是作者源码、作者训练权重与原骨干的局部对照。12 个正式开发 PDF 中 4/12→6/12 的变化不包含我们的互补探索、对称破缺或等变约束，不能作为这些创新的验证。T062 的互补探索原型未通过接口门，T061 的 KL 约束对同数据 CE 对照净提升为零，原结论保留。

本轮只回答：在完整 1,091 个 MMLongBench-Doc 问题上，作者训练 checkpoint 相对于原 Qwen3-VL-8B，在同一作者放大 Agent 核心、同一输入和预算下，有何准确率与调用成本差异。两组为 `base` 和 `insight`。不添加新机制、训练、融合、提示搜索或按分数选样。后续创新实验需要单独的强对照与消融。

## 数据、来源与曝光

纳入 T053 公共清单中全部 1,091 个唯一 sample_id / dataset_index，不剔除历史失败或困难问题；每组各 1,091 次逻辑推理。原问题文本和文档名字保持。准备时核对 PDF SHA、完整物理页数、200 DPI RGB PNG 的哈希及尺寸；每题提供全文所有页，原始输入缩放 0.25，作者原生 fit/shrink 与工具逻辑保持。不按答案、evidence_pages 或历史得分选择问题和页。

已发现 `mi_phone.pdf` 与 NYU 住宿手册字节相同的源文件问题。冻结前核对官方 HF 固定版本、作者 GitHub 源文件及官方问题讨论，结论记录于 `source_asset_audit.json`。如作者仓库能认证正确 PDF，仅在 T064 独立路径保存并给两组同时替换，完整记录原 SHA、新 SHA、版本、页数与受影响问题；旧 T053/T063 文件、输入和分数不改。如不能认证，不启动正式全量。其余字节相同的文件按来源清单披露。最终 PDF 和页数以冻结 selection 为准。

T063 的 14 个题目作为已曝光标记（2 smoke、12 formal）；本轮全部题统一 `split=formal`，这些题也只计一次。其余 1,077 题并非全新的独立测试：整个数据集已用于历史 T053 等实验，训练重合未知。不能以本轮声称独立泛化或官方榜单 SOTA。与旧 9B 管线的差异含模型、输入、Agent 和来源纠正，不作单一因果对比。

## 原生方法与固定运行参数

复用 T063 已验证的只读 `src.t063.official_runtime`：原作者 `StandaloneInSightRuntime`、`InSightQwenAgentRunner`、工具解析器、crop、transport placeholder 去重及上下文预算代码，不使用作者无工具 chat evaluator 替代。原作者仓库固定到 `25c630fc1f73eca54fec0b25d0c95b48edbfd822`，verl 固定到 `f8b775807f16341c1e970050624bf6b025c90cd1`；训练权重 revision `8821a721652050a1e85116939fea6f3a6215a0ea`。模型路径和每个权重 SHA 全部冻结。已完成的 tokenizer、模板、processor tensor 对等核验作为输入依据；本轮逐请求核 native 返回的 expanded prompt IDs 与原 processor IDs 完全相同。

保留 T063 两组共享的作者 runtime：128K 上下文、16,384 response token 总预算（包含工具响应）、10 user turns / 11 assistant turns、单并发工具、放大倍数 2、初始图最大面积 3,500²、crop 最大面积 1,280²、采样 temperature 0.7 / top_p 0.8 / top_k 20 / presence penalty 1.5 / repetition penalty 1.0、sampling seed 63019。作者 image processor 的实际 64 网格逻辑保持。

单 GPU 原生 vLLM：BF16、TP=1、max_num_seqs=1、max_num_batched_tokens=4096、eager、chunked prefill、prefix caching、mm_processor_cache=0、skip_mm_profiling。为容纳最长 468 页及最多 10 次 crop，image cap 从 T063 的 128 调到 **512**；gpu_memory_utilization 从 0.85 调到 **0.80**，留出更多瞬时图像激活空间。两组完全相同。不是删除页面或降低 DPI。作者默认 256K、多机 Ray、原依赖版本与 standing 裁判差异继续明确披露，称受控复现而非逐位复刻论文分数。

冻结前的两组 CPU 编码均确认最长 468 页初始输入为 122,987 个 expanded processor tokens，初始缩放不变，距离本地 131,072 上下文上限余 8,085。16,384 是总响应预算上限；实际每次生成仍受作者原生剩余上下文 clamp 限制，长文档可能更早触及上限。逐请求记录实际 max_tokens 与上下文使用，不把 128K 运行称为作者 256K 设置的完整等价复现。

每题重新建立原作者 case state，前题答案和轨迹不进入后题。仅共享模型、processor 与只读输入/原生 prefix cache。逐题导出原始作者结果、全部 presented image 来源映射、native 输入/输出、实际 token usage、工具执行与失败、时间和物理调用 ID。大型资产在 `/home/yzx/doct/artifacts/T064`，repo 保存小型记录和汇总。

## 冻结、接口门与资源队列

首次模型调用前冻结公共/私有数据域、代码、协议、模型、作者依赖、裁判与版本清单。T063 冻结源码和资产均不修改。公共生成进程不读取真值。

接口问题在冻结前仅由公共身份选定：T063 的两个 smoke 身份，加上最长 468 页 PDF 中按 sample_id 排序的首题，去重后恰为 3 题。两组分别跑这三题，原样纳入各自 1,091 个分母，正式阶段跳过，不增加免费重复。检查完整物理页绑定、crop 来源、native 输入对齐、运行状态、长文档资源和至少一个有效终答/组；不能以答案正确率作为接口门。任一契约、长文档资源或未决执行问题则停止正式并保留全部尝试，不通过换题或删页放行。

只使用一张 GPU。允许物理编号 0/1/2 中首个持续 60 秒满足资源要求的 GPU，启动前再核对：空闲显存不少于 80% 总显存加 3 GiB、利用率不高于 5%。不停止或修改他人进程。当前无空闲时有限排队。模型 owner 使用独立 session，记录 PID/start ticks 并仅回收自有 session。

GPU owner 总预算 48 小时，生成窗口从冻结起 72 小时；首次资源队列最多 24 小时，每个 owner 最多 12 小时、模型启动最多 1,200 秒、单题最多 1,800 秒。全程最多 24 个 owner epoch，连续三次未完成任何新题的 owner 错误则停止。两个模型依次执行接口门，再依次执行其余正式题。最终裁判窗口冻结起 84 小时。控制器、每题和每次物理调用均持久化，tmux 后台执行。

生成物理调用总上限 `1091 × 2 × 11 = 24002`。原子写入 start 后才调用模型；记录 response/end 后才计入 received。已开始但不能认证完整结果的调用不自动重发、不填零，封存该题 unknown 后仅从新 owner 继续其余未尝试题。完整 terminal artifact 可在核实 plan/case/arm/request 身份后离线恢复；没有任何 physical start 的 CPU 中断可安全恢复。已完成题重启跳过。契约不一致停止，不当作普通模型答错。每次异常、排队和重启成本全部记账。

## 判分与汇总

沿用未修改 `evaluation/evaluate_responses.py`（SHA `f1e11bc772ae031dbdef20325904b2442527747671d247dd9b532e909cd7ce21`），显式 `gpt-6-luna`、`add_notanswerable=True`、max_tokens=512、temperature=0，最多 8 并发、2,182 次物理请求。禁止模型/子 Agent 代评分。裁判真值只在 public manifest 固定后用于 identity 验证与 standing evaluator；保存原始请求、原始响应、usage 与哈希。完全相同身份/答案的 standing 缓存可复用并记来源，未知请求不自动重发。

终答协议与 T063 完全相同：作者最后一条 assistant 文本原样保存/判分，不要求 JSON、不事后加 finalizer、不剥离工具标记。空终答、作者 critical failure、截断、终答仍含 `<tool_call>` 按既有规则为已知执行失败，清楚标识零分 overlay。传输或裁判 unknown 留 null，不能用零冒充已知标签。

主表两组分母始终各 1,091。只有 2,182 个结果和标签均结清时报告完整准确率、配对胜负与差值；未结清仅报告完成数量、已知正确数及全分母的上下界。置信区间按 **PDF SHA 簇**配对 bootstrap（全部同源问题共同重采样），不是把同 PDF 的题当独立样本。源纠正影响题和 T063 已曝光 14 题另列诊断，不用诊断子集挑主结果。

成本列出 native 调用、prompt/completion tokens、crop/重复框、模型时间、全部 owner 时间（包括启动与错误）、排队和 CPU 准备/裁判耗时。wall time 与 GPU 生成时间分开。若任何阶段未运行，不给该阶段的准确率或创新有效性结论。完整报告与自动状态保存在 `research/results/T064` 及 `research/reports/T064_report.md`。

后台结束时自动更新本轮报告、STATUS 中 T064 专属条目及用户指令结算。只提交本轮结果和基于 HEAD 构造的 T064 文档改动；已有其他 staged 内容、代码相对冻结版本漂移或 Git 并发冲突时保留本地结果并记录 checkpoint pending，不混入他人改动。超过 50 MB 的动态输出保存在 ART 并提供经整份重建哈希验证的压缩分片。提交/推送为有限超时操作，其失败不冒充模型实验失败。
