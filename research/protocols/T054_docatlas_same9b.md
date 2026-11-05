# T054：DocAtlas 同 Qwen3.5-9B 适配竞争

日期：2026-11-05（Asia/Shanghai）。用户已授权实际比较，可在资源允许时扩全量；本登记先固定既有 T045 的 6 接口和 160 正式题，不按历史答案、分歧或正确率选题。所有 MMLongBench 样本已有历史开发曝光，不能称独立确认集。

## 方法与边界

官方代码 `https://github.com/microsoft/DocAtlas-Harness`，固定提交 `183be5498432b0e911e6e74daa177f8b6fd2532f`，只读 clone 为 `/home/yzx/doct/artifacts/DocAtlas-T054`。保留官方 AgentLoop、Search/Read/Note/Review、工具参数/提示、来源笔记、记忆归档、树注释与 PageIndex 建树算法，不将本试验称论文原样复现。未运行强化学习，不改变权重。

主 agent、Search/Review 辅助、PageIndex 标题/页码检查与摘要全部使用同一份 BF16 Qwen3.5-9B，本地生成关闭 thinking。原代码的 Azure Responses 链转为 OpenAI-compatible Chat Completions，保存完整本地对话镜像、工具 call_id 与图片标签。官方 skills 仍在隔离子进程运行；解释器 wrapper 只拦截 Search/Review 的生成 client，其余工具逻辑保留。没有更强辅助模型，也没有真实答案/人工支持页选路。

复用 DocLens 已有 MinerU 2.5 每物理页 `.md`、content-list 与局部图片，不再解析。只生成官方要求的目录映射，原资源只读。PageIndex 的原生 PDF 文字入口替换为同文档 MinerU 页文字，避免扫描 PDF 丢空；仍运行官方建树、检查和总结，所有生成调用计账。保留文档物理页，生成树的每个页范围须通过 `[1, PDF页数]` 校验；空/无效树计已知执行失败，不无声回退为平坦树。全文 PDF、Markdown、content-list、图片、上游源码与适配源码首次模型请求前绑定 SHA。

## 输入与资源

推理公开输入仅 `sample_id / split / seed / doc_id / question / PDF与资源身份`。答案、原题型、evidence_pages 不进入公开 case 或请求。原混合 T045 case 文件只读投影，原 SHA 与选择身份保留；后续判分/分组从隔离分析资源获取。

预期共用服务：65,536 context、32 图片上限、16,384 最大输出、同9B BF16、thinking=false。只使用本地 localhost 服务，禁止重启/结束他人 GPU 进程。主代理拥有 GPU 服务生命周期；本适配不启动 GPU。图像由官方 Read 从原 PDF 渲染并保留原局部图，单次 Read 最多3页、跨轮最多32图 FIFO；官方提示的页数参数对应设为3，其余提示不根据接口正确率调整。

官方声明 Python>=3.11；当前单独 T054 venv 继承已有 Python3.10/mpdoc，只补 pypdf。只运行实际可兼容源码；环境差异如实记录，不安装官方 Docling/GPU 解析依赖，不以安装成功冒称完整官方环境一致。

## 预算与执行顺序

1. CPU 准备资源、全页映射校验和工具链测试。CPU fixtures 的 Search/Review 响应明确为桩，不是研究预测，不发生成/裁判请求。
2. 首2个固定接口题真实全链路（含按需建树）；门只看真实接线、终结与日志完整性，不看答案正确率。无接口门不得发正式题。
3. 同冻结配置、并发1，先以固定正式前8题观察时间与资源，属于同一个160题任务的前缀；不得根据分数删题、改提示或择优重跑。随后持续完成全部160，除硬预算/科学异常停止。

每题主 agent 最多16轮、线上物理生成最多32次，包含 Search/Review 辅助；最后一主轮按官方代码强制不再工具调用。主输出上限16,384，辅助2,000；所有 temperature=0、固定同题 seed。建树每文档物理生成最多128次、单响应4,096输出，离线成本单列，文档级固定索引共享不称免费。整个 T054 首次模型调用起12小时、所有生成合计最多14,000次。使用者不得在部分成绩后扩预算；若需技术续接应另行登记并保留历史时间/错误。

SDK/HTTP不自动重试。每次物理请求先写 start 与 gzip payload，再写 end、原始响应、HTTP/finish/usage、图片数和阶段。timeout/连接中断/429/5xx 或已有无 end 的 start 写 STOP 并暂停，不填0或重新发请求。已知400/解析/终结/资源异常如实保留；已知完整执行失败在效能分母中计0。unknown usage 不伪造0费用。已存在完整结果不重跑；未结清的 sample session 不允许静默换新会话。

首次请求绑定 T053 `server_ready.json` SHA、完整17个权重文件的既有验证收据、PID/start_ticks 与监听端口身份；每个主/辅助/建树物理请求前在T054核验绑定的ready并复用未改动的T053 runtime进程/监听helper。辅助验证代码也绑定SHA，不读取T053实验答案或plan。模型服务改变立即暂停。已存在session、trace或物理在线请求而无最终result的样本，以及有建树请求/树文件却无完整索引收据的文档，均暂停等待明确技术恢复，不转成执行失败0。全局14,000次/12小时耗尽以BaseException暂停，不给余题写0；单题32次/单文档128次是事前方法预算，可记已知执行失败。工具JSON在进入官方argv映射前严格验证布尔/数组/对象类型，错误参数返回工具错误，不把字符串`"false"`按Python真值当True。

首次真实请求前的传输接线修订：可通过绝对路径环境变量`T054_SHARED_READY`显式指定新服务ready，默认仍为`/home/yzx/doct/artifacts/T053/server_ready.json`。续跑服务指定`/home/yzx/doct/artifacts/T053/continuation/server_ready.json`，其同目录`model_verification.json`必须匹配canonical17文件模型清单。首次绑定后，ready路径与SHA写入T054 runtime，后续子进程不依赖环境变量、不得静默换服务。允许任一相同型号的物理单卡，GPU index必须合法且只读`nvidia-smi --id=<index> --query-gpu=index,name,uuid`返回同index、严格名称`NVIDIA GeForce RTX 4090 D`；GPU index/name/UUID固定写入服务身份。每call继续检查ready SHA与owner PID/start_ticks/端口归属，无须重复硬件查询，不修改任何ready字节。其余必须保持.47显存比例、64k context、32图、2序列、4096 batch、8053端口、BF16同权重与原工具parser。`src/t053/runner.py:verify_service`硬编码旧ready，因此修订后仅复用未改动的`runtime.process_start_ticks/listener_owned`，在T054自身实现等价的ready/PID/监听核验；不更改任何T053原冻结文件。不改算法、提示、解析、样本或预算，前三版CPU freeze与字节保留；第三版接线误加的GPU2限定在0API阶段纠正，GPU0/1/2同型号均接受。

## 判分、比较和报告

生成结束交主代理统一 standing `gpt-6-luna`、原 `evaluation/evaluate_responses.py` 和原 prompt、temperature0、max_tokens512、add_notanswerable=true。本适配不修改或自行启动裁判。输出解析仅取官方 `Final answer:` 行，缺行保留原终答文本；不读取 GT 做格式修补。

比较原 T045/T049 DocLens 的固定160题；跨运行服务context/限额不同，属于本地原生资源适配竞争，不宣称等成本因果结论。报告完整分母、配对胜负、PDF聚类区间、NA/可答描述、全部失败，以及线上/离线调用、候选、token、图片、未知usage与共享服务墙钟。未全结算不给部分准确率排名。全量扩展需先单独冻结相同协议与预算，不把160开发选择后的分数称SOTA。

## 命令

```bash
/home/yzx/doct/artifacts/T054/venv/bin/python -m src.t054.runner prepare
/home/yzx/doct/artifacts/T054/venv/bin/python -m src.t054.runner cpu-smoke
/home/yzx/doct/artifacts/T054/venv/bin/python -m src.t054.runner freeze
/home/yzx/doct/artifacts/T054/venv/bin/python -m src.t054.runner run --endpoint http://127.0.0.1:PORT/v1 --split interface --limit 2
/home/yzx/doct/artifacts/T054/venv/bin/python -m src.t054.runner run --endpoint http://127.0.0.1:PORT/v1 --split formal --limit 8
/home/yzx/doct/artifacts/T054/venv/bin/python -m src.t054.runner run --endpoint http://127.0.0.1:PORT/v1 --split formal
```

必须使用父代理确认的实际服务端口；服务还需支持原生 tools。以上均为明确 argparse CLI，不执行任何旧无CLI workflow 的 `--help`。
