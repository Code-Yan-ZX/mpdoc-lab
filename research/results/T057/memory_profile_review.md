**T057 第二次零科学请求启动失败：显存预热审查**

2026-11-08，审查对象是本机已安装的 vLLM 0.30.0 源码及 `startup_attempts/attempt1` 原始日志。此次审查仅读取源码、日志和配置，没有启动服务、调用模型、运行 GPU、编译或修改共享环境。本记录说明下一次启动修复的依据，不声称修复已经通过。

该轮计划 SHA256 为 `5899047bbd66ba78321baf9754a8395c8e23809086583056ef57dcb21edf19c2`。[归档记录](/home/yzx/doct/mpdoc-lab/research/results/T057/startup_attempts/attempt1/archive.json)确认零科学请求、零裁判请求，观察到的 10 个自有进程均已停止。发生的是服务初始化阶段 KV 预算不足，不能记为任一题的问答失败或准确率 0。

当前实现确实会把其他进程在测量期间的新增显存占用计入当前服务的非 KV 预算。需要准确区分变量名与实际计算：`non_torch_increase` 虽然仍被计算，当前版本最终预算使用的是整卡空闲显存差额。以下公式直接对应本机源码：

```text
T  = 整卡 total_memory
u  = 本服务 gpu_memory_utilization
F0 = 当前 worker 在 NCCL 初始化之后、加载模型之前的整卡 free_memory
F1 = profile 结束并清理临时缓存后的整卡 free_memory
P1 = 当前进程 profile 后记录的 PyTorch allocated_bytes.all.peak
A1 = 当前进程 profile 后记录的 PyTorch allocated_bytes.all.current
G  = 被应用的 CUDA graph 显存估计；本轮 enforce_eager 禁用 graph，G=0

requested_memory = ceil(T * u)
total_consumed = F0 - F1
transient_peak_headroom = P1 - A1
non_kv_cache_memory = total_consumed + transient_peak_headroom
available_KV = requested_memory - non_kv_cache_memory - G
```

`requested_memory` 见 [worker/utils.py:534](/home/yzx/doct/artifacts/envs/mpdoc/lib/python3.10/site-packages/vllm/v1/worker/utils.py:534)，实际乘法在第 539–541 行；初始快照见 [gpu_worker.py:446](/home/yzx/doct/artifacts/envs/mpdoc/lib/python3.10/site-packages/vllm/v1/worker/gpu_worker.py:446)，进入 profile 使用该快照见第 568–572 行。`total_consumed`、瞬时峰值余量和非 KV 合计见 [mem_utils.py:309](/home/yzx/doct/artifacts/envs/mpdoc/lib/python3.10/site-packages/vllm/utils/mem_utils.py:309)，确切赋值分别在第 312–314、318–319、321 行；最终 KV 扣减见 `gpu_worker.py` 第 621–624 行。

`MemorySnapshot.non_torch_memory = (total_memory - free_memory) - 本进程 torch.memory_reserved`，见 `mem_utils.py` 第 152–159 行。这一诊断量也会包含其他进程的占用，但不能据此把当前最终公式错误描述成“仅将 non_torch_increase 相加”。当前最终公式的 `F0-F1` 本身就包含测量期间其他进程显存的净变化，包括其他进程的 PyTorch 权重。vLLM 在 `gpu_worker.py` 第 598–599 行明确假定，同卡其他进程在 profiling 期间不改变显存使用。

归档日志提供的事实如下，时间均为本机日志时间：

| 位置 | 已观察事实 |
|---|---|
| [MinerU server.log:26](/home/yzx/doct/artifacts/T057/startup_attempts/attempt1/services/mineru/server.log:26) 与 [4B server.log:24](/home/yzx/doct/artifacts/T057/startup_attempts/attempt1/services/extractor/server.log:24) | 两个 worker 均在 20:55:37 初始化 NCCL；源码随后取得各自初始显存快照。 |
| [4B server.log:27](/home/yzx/doct/artifacts/T057/startup_attempts/attempt1/services/extractor/server.log:27) | 20:55:39 开始加载模型，第 37 行记录 checkpoint 8.27 GiB；此后仍在加载/预取，没有 ready 记录。 |
| [MinerU server.log:52](/home/yzx/doct/artifacts/T057/startup_attempts/attempt1/services/mineru/server.log:52) | 20:56:40 完成自身加载，记录模型加载占用 2.16 GiB。 |
| [MinerU server.log:54](/home/yzx/doct/artifacts/T057/startup_attempts/attempt1/services/mineru/server.log:54) | 20:56:41 按 14,336-token 编码器预算预热一个最大尺寸视频。 |
| [MinerU server.log:56](/home/yzx/doct/artifacts/T057/startup_attempts/attempt1/services/mineru/server.log:56) | 20:57:15 记录 `Available KV cache memory: -8.4 GiB`；第 75 行抛出没有可用 KV cache blocks 的错误。 |

因此，两个自有服务的加载确实重叠，且不满足上述稳定占用假设。源码证明这种重叠可以污染预算，日志支持本次存在该风险；日志没有逐进程、逐时间点的分项显存数据，不能把 `-8.4 GiB` 全部或精确某一部分归于 4B。checkpoint 大小也不能直接当作这段时间的实际 GPU 分配增量。同卡第三方进程的显存变化、自身临时激活、持久 buffer 等也没有在当前 INFO 日志中完成定量分离。负值表示计算出的本服务 KV 预算不足，不表示整张卡的物理剩余显存为负，也不是已观察到的一条 CUDA OOM traceback。

视频预热超出本轮实际请求域则有独立、确定的配置依据。当前 CLI 仅设置 `{"image":1}`，没有设置视频上限。[multimodal.py:478](/home/yzx/doct/artifacts/envs/mpdoc/lib/python3.10/site-packages/vllm/config/multimodal.py:478) 在第 488–490 行把未指定的模态默认设为 999。[qwen2_vl.py:869](/home/yzx/doct/artifacts/envs/mpdoc/lib/python3.10/site-packages/vllm/model_executor/models/qwen2_vl.py:869) 声明支持 image 和 video，第 872–879 行为两者计算最大 token 数。[encoder_budget.py:79](/home/yzx/doct/artifacts/envs/mpdoc/lib/python3.10/site-packages/vllm/multimodal/encoder_budget.py:79) 将非零上限模态加入 encoder，第 189–193 行选择 token 数最大的模态；[gpu_model_runner.py:6488](/home/yzx/doct/artifacts/envs/mpdoc/lib/python3.10/site-packages/vllm/v1/worker/gpu_model_runner.py:6488) 第 6491–6514 行据此构造并实际执行 dummy encoder。这里视频并非仅出现在无关警告中：日志确认它真的用于预热。

MinerU 保存的 [preprocessor_config.json](/home/yzx/doct/artifacts/models/MinerU2.5-2509-1.2B/preprocessor_config.json) 设置 `max_pixels=1605632`、`patch_size=14`、`merge_size=2`。按 `qwen2_vl.py` 第 970–1029 行的最大图像特征计算，单图上限为 `1605632 / (14×2)² = 2048` 个合并后的视觉 tokens。本轮每个请求上限一图、最多两序列，最多两张这样的图对应约 4,096 tokens，明显小于实际日志中的 14,336-token 视频预热。这里比较的是视觉 token 规模，不是把 token 比例直接换算为显存节约比例，也没有证明 0.14 显存配额必然足够。

建议下一次明确登记的技术恢复同时采用两个局部调整：先独立启动 MinerU，达到 ready 且占用稳定后才加载 4B；所有服务显式设置 `video:0`，保留各自原 image 上限。该实验实际只产生文本和图片，这一限制移除了请求域之外的视频预热。权重、上下文、图片分辨率/像素配置、4B 0.42、MinerU 0.14、reader 0.54、生成算法和 no-repeat 处理器均应保留；不要跳过全部多模态 profiling，也不要为了启动而静默降低图片像素上限。研究绝对截止和原提取阶段截止不应重置。

验证点应是：新 MinerU 日志只选择 image 预热；KV 预算为正且能容纳原上下文；在它 ready 之前不存在 4B 加载进程；4B 随后独立完成其自身 profile；两服务实际占用与外部进程变化被记录。若仍失败，保留相应启动日志及未运行状态，不把它解释为方法无效。当前没有 4B 完成 profile 的证据，不能预先承诺这两项修复足以让全链路成功。此前 CUDA 12.9 的 CPU sampling JIT 编译/动态加载已经通过，本次审查不重复编译。

本次读取文件的 SHA256 如下；vLLM 路径均相对于 `/home/yzx/doct/artifacts/envs/mpdoc/lib/python3.10/site-packages/vllm/`。

| 文件 | SHA256 |
|---|---|
| `utils/mem_utils.py` | `d2b5c90f643d9a4ae17cb68fac19032161bc83329db3c8b30db589620f25b5a7` |
| `v1/worker/gpu_worker.py` | `6994436e4547c0996ab555b3e814e8ccea26b650dfc1b378b97d640745309347` |
| `v1/worker/utils.py` | `0ca3ec6bf4d20076145b7fe64e564962adebedc8f75a856b517ba0b2f2d77acf` |
| `config/multimodal.py` | `271911aee151f17f092228cecee82af0713e9a47340ffdf66834ca7638a50d22` |
| `multimodal/encoder_budget.py` | `f27dcb17d35701eb78b226db91f6779344dec3055de3d452ea34f9ec46355987` |
| `v1/worker/gpu_model_runner.py` | `87c29d08c0bbf66993d8b984811e7325e35e6436242a773feb55ec88f16b2c51` |
| `model_executor/models/qwen2_vl.py` | `24233e656920e3ae05c45d04993ddcaf4c87bf82d60b82b35305498b63356057` |
| `v1/core/encoder_cache_manager.py` | `45f167e4f5a8ae3448ef61ba8d13c21dbb13a90fc55ab49098b7aacedd52e0d1` |
| 归档 attempt1 MinerU `server.log` | `2c8f83e45a28c707d6e17f67561e3b7c1b282e92ac9ec5497ac18af6c46696ce` |
| 归档 attempt1 4B `server.log` | `51873376dc2a37c7f91668b413647611ddd6bc3b8571d5bccf20e310ab834c61` |
