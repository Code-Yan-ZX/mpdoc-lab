# T021：统一配置新基线

- 状态：DONE；报告生成：2026-10-22 10:56:45 CST。
- 仓库提交：`7924d5da8b00e3fbebcc16400b99b02c9cc65871`；实际执行源码以 `run_freeze.json` 的摘要为准。
- GPU：1；自建服务已释放，见runtime_completion.json。

## SUMMARY

三套1091题与DocLens固定200题的新生成及判分已完成；以下成绩来自正式逐题结果。
Qwen3.5-9B、原生thinking关闭、输出上限16384、上下文131072；同一原提示词gpt-6-luna仅评终答。DocLens保留Te=8/Ta=8及裁决。
共同200题在新评分前仅按数据元信息冻结：NA45、单页87、多页65、可答无有效证据页标注3。六题smoke与其无交集，正式全量重新生成。

## RESULTS

进度快照：2026-10-22 10:55:52 CST，来源 [progress.json](../results/T021/progress.json)。以下为快照计数。

| 方法 | smoke生成/6 | 正式生成/计划 | 正式已评分 |
|---|---:|---:|---:|
| SD | 6/6 | 1091/1091 | 1091 |
| SDP | 6/6 | 1091/1091 | 1091 |
| DocMemo | 6/6 | 1091/1091 | 1091 |
| DocLens | 6/6 | 200/200 | 200 |

Smoke执行门：通过，来源 [smoke_gate.json](../results/T021/smoke_gate.json)；该门检查执行完整性，不以准确率选配置。

正式准确率来源 [metrics.json](../results/T021/metrics.json)；可答/NA与共同200题分别比较。

| 方法 | 正式范围 | 正式正确数/准确率 | 可答 | NA | 共同200题 |
|---|---|---:|---:|---:|---:|
| SD | 1091题 | 627/1091（57.47%） | 493/847（58.21%） | 134/244（54.92%） | 116/200（58.00%） |
| SDP | 1091题 | 661/1091（60.59%） | 529/847（62.46%） | 132/244（54.10%） | 107/200（53.50%） |
| DocMemo | 1091题 | 637/1091（58.39%） | 526/847（62.10%） | 111/244（45.49%） | 121/200（60.50%） |
| DocLens | 200题 | 133/200（66.50%） | 98/155（63.23%） | 35/45（77.78%） | 133/200（66.50%） |

| 方法 | 在线调用 | 回答源页阅读 | 图像暴露 | 逐题耗时合计秒 | usage未知调用 |
|---|---:|---:|---:|---:|---:|
| SD | 3271 | 6379 | 6552 | 56060.89 | 4 |
| SDP | 3274 | 4394 | 4399 | 53807.84 | 1 |
| DocMemo | 2356 | 5766 | 6103 | 61482.02 | 58 |
| DocLens | 698 | 16664 | 125488 | 37553.80 | 10 |

DocLens导航源页暴露/回答源页暴露/裁剪图暴露：76072/16664/16848。单页/多页/无标注分层与逐题成本完整保留在metrics.json。

本次GPU服务实际占用 62989.89 秒（该会话；来源runtime_completion.json），区别于并发逐题耗时合计。

`reading_pages`是回答阶段源页阅读次数，重复和DocLens回答采样计入；图像暴露另含裁剪图。导航OCR页、回答源页、裁剪图分列，裁剪不当作新页面。静态摘要/向量/排名/OCR资源沿用，离线预处理成本未知，不能并入本轮在线速度收益。

## DEVIATIONS

保留方法检索、选页、分析、重试与停止流程；修复SD/SDP物理图像与标签对齐，统一明确终答抽取。原max_round=3仍是聊天轮次，不解释为三次完整QA。

## ANOMALIES

首次试跑因SDK默认httpx2绕过最初记录器，已知3条完成HTTP200日志；完整请求数、实际thinking和token成本未知。已停止并归档transport_uninstrumented_v0，不评分；后续强制受记录httpx后重跑。未知成本不计为0，已知token总量只能视为下界。
原始裁判结果保留；execution_failure_zero_v1仅将生成/抽取失败的报告分覆盖为0。裁判异常或无效JSON保留未决，不当作已正常判错。
元信息v2修正：原始0144/0189/0941的证据页[0]无效，改列无有效页标注；全量该层12题、单页477题。共同200题的ID和顺序完全不变，仅0941移层；smoke文件不变。原数据/输入身份不改，v1文件及原prepare源码先归档metadata_v1；迁移前无正式行及smoke判分，原始抽样时间与修正时间、父版本摘要分开保留。

## OWN ANALYSIS

T021当前任务是建立新基线。随后从新版SDP轨迹冻结60–80题，区分找页、选页、读事实、用事实；包含正确和NA对照。先在开发集验证一个对应改动，再用独立固定小样本确认，有效才跑新方法1091题及消融。T020六十题仅作已知问题回归。

## REPRODUCIBILITY

实际启动命令及时间见 [executed_commands.jsonl](../results/T021/executed_commands.jsonl)；来源摘要见 [report_inputs.json](../results/T021/report_inputs.json)。该清单绑定本次读取的进度/结果；运行中的账本后续会继续增长。

```bash
python -m src.t021.prepare --verify
python -m src.t021.run status
python -m src.t021.report --final
```

本次正式指标的实际重算命令（CPU）：

```bash
/home/yzx/doct/artifacts/envs/mpdoc/bin/python -m src.t021.analyze --results sd=/home/yzx/doct/mpdoc-lab/research/results/T021/formal/sd/results.jsonl --scores sd=/home/yzx/doct/mpdoc-lab/research/results/T021/formal/sd/scores.jsonl --results sdp=/home/yzx/doct/mpdoc-lab/research/results/T021/formal/sdp/results.jsonl --scores sdp=/home/yzx/doct/mpdoc-lab/research/results/T021/formal/sdp/scores.jsonl --results docmemo=/home/yzx/doct/mpdoc-lab/research/results/T021/formal/docmemo/results.jsonl --scores docmemo=/home/yzx/doct/mpdoc-lab/research/results/T021/formal/docmemo/scores.jsonl --results doclens=/home/yzx/doct/mpdoc-lab/research/results/T021/formal/doclens/results.jsonl --scores doclens=/home/yzx/doct/mpdoc-lab/research/results/T021/formal/doclens/scores.jsonl
```

| 方法 | 正式结果SHA256 | 原始评分SHA256 |
|---|---|---|
| SD | `ac72d31d1d4fec84952db0b0ef43a734b0fcbb0cef4ae5c66c9298e3bce5a1e3` | `0af3389a383a9dcba7a97b797e6a4ed0c4d8505d8126ea25085f502dc6a73bd2` |
| SDP | `2acec27ccf6cd72bbc8e9a6dc163cf1188d125095a4a09aa5ababef854405ef8` | `cc888fa5c2e0bcc2096be6ecf100c641c81b4d80c23646a9dbff88355dbe8323` |
| DocMemo | `d7609e0c139b3a351afbce24405d38617483275987d93f171bf8b7ab17c22e48` | `814f4cb434ce2b9d2307ab6c481636a95098f5c9a65eea3de64a73e34d554617` |
| DocLens | `9c9b481baf6354fbc616f6cf59315de57f8722db9346e152ccc3b943bb9dc4ac` | `2d6b55520512003dc7099251ab5d46382fdfe50512c859fe198900a19f077fba` |

## QUESTIONS

无新增用户确认请求；未完成阶段保持未完成状态。

<!-- T021_GPU2_SCALING_BEGIN -->
## GPU 2 并行运行补记

更新：2026-10-22 10:56:46 CST。迁移状态：`needs_attention`。

2026-10-21 用户追加授权使用空闲显卡。GPU 1 / 8044 继续 SD、SDP、DocLens；GPU 2 / 8045 接续 DocMemo 未完成题。
新增服务从原服务记录复制 Qwen3.5-9B 启动命令，仅改端口并指定 GPU 2；模型别名、131072 上下文、16384 输出上限、原生 thinking 关闭、方法流程、提示词、样本身份及评分契约保持原配置。
GPU2先处理与原卡已完成及当前题互斥的807题；原卡当前题自然收尾后，在完整样本边界恢复普通账本，再持续归并新分片的原始完整行。原轨迹和账本保留；分区、迁移与源码摘要核验见 `scaling/remainder_partition.json`、`scaling/migration.json`、`scaling/merge_offsets.json`。正文单卡字段来自原渲染器，本节补充此次双卡资源变更。

切换：2026-10-21 23:49:58 CST；GPU 2 worker 启动：2026-10-21 23:43:43 CST；DocMemo 切换前已完成 284 题、剩余 807 题。

| 服务 | 进程状态 | 累计 GPU 服务占用秒 | 已归档会话 |
|---|---|---:|---:|
| GPU 1 | 已停止 | 62989.9 | 1 |
| GPU 2 | 已停止 | 40941.6 | 1 |

两卡占用分别计算；运行中数字含截至更新时间的本会话。两卡秒数之和为 GPU 时间，不等同实验墙钟时间。缺少释放会话时不推断其完整占用。

| 正式生成服务 | 已开始/已结束调用 | 未结束调用 | 已知输入/输出 tokens | 已结束但 usage 未知 | HTTP 耗时合计秒 |
|---|---:|---:|---:|---:|---:|
| GPU 1 | 7867/7867 | 0 | 83791308/6896703 | 42 | 161436.0 |
| GPU 2 | 1732/1732 | 0 | 17727012/1372783 | 31 | 37245.6 |

调用与 tokens 合并正式请求账本及 `scaling/fresh_docmemo_shard/requests.jsonl`，按 request_id 去重后以实际 8044/8045 URL 归属；归并前也计入新卡调用。未知 usage 和未结束请求单列。HTTP 并发耗时之和不充当 GPU 占用。预检、smoke、裁判和最初传输事故成本仍按主报告原账本另列，未并入本表。

| 方法 | 迁移前完成题/小时 | 迁移后完成题/小时 | 迁移后观察完成题/秒数 |
|---|---:|---:|---:|
| SD | 62.0 | 未知 | 未知/未知 |
| SDP | 70.0 | 未知 | 未知/未知 |
| DocMemo | 46.0 | 72.1 | 807/40275 |
| DocLens | 18.0 | 未知 | 未知/未知 |

迁移后观察至少满 300 秒才显示速度。前后题目、负载与并发构成不同，以上只是实际吞吐快照；不预设加卡使速度翻倍，也不据此给出严格因果加速比。

资源与操作依据：`scaling/gpu2_server.json`、两卡各自 `server_sessions.jsonl` / `runtime_completion.json`、`scaling/gpu2_occupancy.jsonl`、`scaling/migration.json` 和 `scaling/throughput.json`。
<!-- T021_GPU2_SCALING_END -->
