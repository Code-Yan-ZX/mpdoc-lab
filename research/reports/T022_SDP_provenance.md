# T022：SDP实际来源、执行差异与资源审计

日期：2026-10-22。只读核查已有源码、历史和结果；新增生成、裁判、GPU调用均为0。T021-v2固定基线与全部旧结果不改。

## 已确认的身份

**本轮SDP是用户旧项目的本地legacy实现，经T021适配后运行；有公开前身的逐文件证据，但不是已证实的“官方SimpleDoc+”。**

本仓库根提交`2468ba8f92fa10aa2881cf8c366fd1452260030f`已经带入legacy代码。过去仅凭根README的“SimpleDoc-based”无法确定导入前来源；本次找到同一用户的公开[ multipage-docvqa-diagnosis 固定提交 d4fc96c ](https://github.com/Code-Yan-ZX/multipage-docvqa-diagnosis/tree/d4fc96ce66226b85e7eb815a3f2321b3525fd5d4)。GitHub提交时间为2026-08-17。**T021冻结的55份SDP文件在本仓库根提交中，全部与该公开提交的Git blob SHA1相同**；另外列出的11份核心/预处理文件也全部逐字匹配。这证明代码内容对应；本仓库没有记录导入动作的父提交，不能据此证明具体clone/copy命令，或确定用户旧项目最早基于哪个ag2ai提交。

公开前身README把普通命名的`pipeline/run_simpledoc_chat.py`及普通agents称为SimpleDoc+，并把`max_iter=4`作为其canonical配置。因此“SDP实际走普通文件名”不等于“误跑官方SD”。但T021确实使用`max_iter=3`，没有执行该README声明的4消息循环配置；旧项目的模型、数据规模、摘要和裁判也不同，其成绩和循环修复声明不能移植到T021。[公开前身README](https://github.com/Code-Yan-ZX/multipage-docvqa-diagnosis/blob/d4fc96ce66226b85e7eb815a3f2321b3525fd5d4/README.md)

论文的一手正式来源把代码链接指向`ag2ai/SimpleDoc`；本地官方SD checkout的origin正是该地址、HEAD为`d31a960afdbd74ed7e746a94614d1f4782134508`，相关源码工作区干净。该论文/仓库支持“官方SimpleDoc”身份，不支持把本地SDP命名成官方SimpleDoc+。[EMNLP 2025论文](https://aclanthology.org/2025.emnlp-main.1443/)、[官方固定提交](https://github.com/ag2ai/SimpleDoc/tree/d31a960afdbd74ed7e746a94614d1f4782134508)

## 实际调用图与版本边界

```mermaid
flowchart TD
    W["T021 worker + transport"] --> B["baselines.run_one / _load"]
    B --> S["sdp: 本仓库 ROOT"]
    B --> D["sd: artifacts/SimpleDoc @ d31a960"]
    S --> C["普通 groupchat_controller"]
    C --> R["普通 RetrieverAgent"]
    C --> Q["普通 ReasoningAgent"]
    R --> RR["step02_page_retrieval + page_retrieval_prompt"]
    R --> A["DocMemo生成的静态摘要 + 原问题top30缓存"]
    Q --> QQ["step03_target_page_qa + doc_qa_prompt + 原PDF"]
    QQ --> P["T021图像/标签对齐 + 原agent解析"]
    P --> V["保留raw，离线统一终答v2"]
    X["独立 run_simpledoc_plus_chat"] --> Y["plus controller / plus agents / hooks / verifier"]
```

T021通过适配器直接创建普通controller，**连普通`run_simpledoc_chat.py` CLI也不经过**。独立plus入口静态导入`RetrieverPlusAgent/ReasoningPlusAgent`、hooks及配置相关verifier；它有updated_question、QA文本截断、备用页数组等实现，但本轮均未启用。冻结inventory覆盖目录，包含这些文件只证明它们被存档，不证明调用过。详见`call_graph.json`。

| 边界 | T021 SDP实际执行 | T021官方SD实际执行 | 独立带plus入口（本轮未运行） |
|---|---|---|---|
| 源码 | 本仓库普通agents/controller | 独立官方checkout普通agents/controller | 本仓库plus agents/controller |
| 候选 | 原问题SHA1身份的既有ColQwen top30缓存 | 原问题在线CPU ColQwen评分top30 | 缓存/在线回退及可选hooks，取决于CLI |
| QA页cap | 普通ReasoningAgent真正截取前9页 | 适配参数max_pages=10，但官方ReasoningAgent没有截取此参数，不能称为生效硬cap | 正规化、去重、max_pages及失败页数组回退 |
| 重试 | Retriever和QA各最多3次尝试 | 普通agents没有这层外部三次循环；SDK/传输层另论 | timeout、页数组回退等单独实现 |
| 导航提示/QA提示 | 与本地官方版本逐字相同 | 同左 | 默认路径可同，但流程不同 |
| QA核心/普通controller | 与本地官方版本逐字相同 | 同左 | QA plus模块、条件停止selector不同 |
| max_round | 3条聊天消息；通常2次检索/1次QA | 同左 | CLI默认4；不能倒推已执行 |
| 本轮资源 | 共享DocMemo页摘要 | 官方生成页摘要 | 没有本轮实际资源/成绩 |

源码差异中，local `step02`新增temperature与摘要串override接口；本轮T=0.6且override关闭，正常提示构造与官方相同。MaxSim注入、强制top5和预算替换都关闭。两份`utils/openai_helper.py`不同，但T021实际使用的`initialize_client`仍返回AG2 `OpenAIWrapper`；本地新增兼容包装类不能仅因存在而当作实际执行路径。实际HTTP统一由T021 transport限制16384输出并关闭原生thinking。

本仓库根提交之后，相关普通agents仅在`b0985ea`把固定3次重试改为可配置参数（默认仍3）；普通runner只加同名CLI。T021实际值3，行为不因这次参数化而变。其余核心QA/提示/controller从根提交未改变。差异全文保存在`official_vs_legacy__*.diff`和`import_vs_T021__*.diff`。

## 冻结与实际轨迹核验

`run_freeze.json` SHA256仍为`473f786543d06845ced459ef6556d50a7d90f21a7502de62776c667b83d2ee0f`。本次重算的全部来源源码inventory、静态文本资源inventory及17份T021适配源码与冻结值完全一致：SD 11文件、SDP55文件；SDP inventory仍为`bf991b9b626fa159d851b304bf644d95421aff8dbcd68853b441627bba95d290`。大权重/embedding的冻结项只有stat inventory，本次不把它们说成完整内容校验。

全部2182份SD/SDP逐题trace重新计算SHA256，与各自原results记录相符。SDP1091条`source_commit`为`491f10f`7条、`fcac508`377条、`7924d5d`707条；这三个提交中的全部55冻结文件均完全相同。commit在题目结束时读取HEAD，故不能称整轮唯一固定HEAD。官方SD1090条成功返回配置均为`d31a960`；另1条错误trace没有source_commit，明确保留未知。

SDP每题均记录2次候选检索。1090题有1个QA输入事件，1题因同一次QA重试记录2个QA输入事件；这不是两轮独立阅读。全部检索/QA `question_used`仍为原问题。普通ReasoningAgent没有把新问题作为`updated_question`传给retriever，controller又无条件交替；所以现有循环不能描述成执行了真实query改写和3次QA。官方SD可用trace也都是2次检索/1次QA。

这些是机制/执行核查，不是对答案正确性的自行判分。T021-v2终答提取在保留raw上离线执行，未回接旧Agent控制器；不能据此声称新的停止流程跑过。

## 静态摘要与候选缓存的真实来源

| 资源 | 实际路径 | 可证据化的生成沿革 | 冻结摘要 |
|---|---|---|---|
| SDP/DocMemo页摘要 | `artifacts/mmlb/qwen35_9b/summaries` | `gen_summaries.sh`调用DocMemo `preprocess/generate_summaries.py`；保留完成日志 | 135文档/6522页；inventory `f7987cc1…` |
| 官方SD页摘要 | `artifacts/SimpleDoc/outputs/qwen35_9b/summaries` | `run_sd_summaries.sh`调用官方预处理；保留完成日志 | 135文档/6522页；inventory `9088ddd8…` |
| SDP top30 | `data/MMLongBench/query_top_pages/top_pages_k30_full.json` | `gen_top30.sh`调用本仓库预处理、GPU1 ColQwen2.5；完成日志1090缓存 | 1091行/1090个唯一doc+question身份全覆盖；文件SHA256 `b1c63e9a…` |

两份摘要生成shell都用`docmemo-model`服务别名、150dpi、2048输出上限；DocMemo预处理额外拼入PDF可抽取文本，保留模型返回内容，官方预处理抽取`summary`标签。二者摘要模板逐字相同，生成代码和输入组织不同；本轮不是“SDP专属新摘要prompt”。服务别名不是不可变权重身份，Qwen3.5-9B归属有历史运行报告/服务上下文支持，缺少每页请求账本时不能进一步声称逐请求权重校验。

共享摘要字符合计6,955,091，官方11,605,583；空摘要分别0/12。字符数仅描述保留资源，不能推导信息更密或准确率差来自摘要。公开前身README记载的旧32B摘要不是本轮使用资源。候选缓存覆盖1090唯一身份是因为1091题中有重复doc+question，并非丢1题。

T021保留旧静态资源且只度量在线成本；历史预处理token、逐请求成本及完整服务占用未知。本轮不通过重生成摘要来填补缺失历史。

## 额外发现：PDF身份异常，须从机制归因中分离

核查72题`mmlb-0846`时发现其`dr-vorapptchapter1emissionsources…pdf`实际与`digitalmeasurementframework…pdf`**整文件逐字相同**：15,398,470 bytes、196页、SHA256 `13562992665a0bcb5b7ae43f633c32005b03a78f189db00890cefdd4db862ba8`。原150dpi重渲染其T021送入QA的9页，PNG SHA256 **9/9与原trace完全相同**，不是本次查看时选错文件。其能源问题与所见数字营销内容不对应，应列数据/资源身份异常，不能强归找页、读事实或用事实失败。

对135 PDF全部校验，132个唯一内容hash、3组重名内容：上述一组，`NYU_graduate.pdf`/`mi_phone.pdf`，以及两份StudentSupport。与保留的HF固定revision `2ff6aa9`树清单比较：133份hash/size均符合；`mi_phone.pdf`实际为NYU字节，**hash和size均不符**；`dr-vorappt`hash与源缓存LFS值相符，但源缓存记录size 11,191,551与该hash实际对象15,398,470矛盾。StudentSupport两名在源树即为同对象，不能仅因重复判坏。

两份异常文件关联全量19题，原72内仅`mmlb-0846`。这只影响归因可靠性，不改旧分母、旧答案、旧成绩或原72成员。下一步pilot应在冻结前明确资源有效性规则，不能用异常数据的失败作为方法补页空间。

**来源限制：**本次尝试获取HF固定revision原始LFS指针，直连网络不可达、按既定规则单次代理重试SSL失败；没有获得新远端指针。因此目前可确证本地字节和保留下载清单的差异/内部矛盾，不能将责任确定归于上游或本地下载。未下载/替换任何PDF。详见`pdf_resource_audit.json`与`hf_pointer_snapshots.json`。

## 可复算工件

全部新工件在`research/results/T022/provenance/`。`source_comparison.json`绑定公开固定提交/tree及根提交；`freeze_verification.json`逐文件核摘要；`trace_summary.json`及`{sd,sdp}_trace_cases.json`逐题追踪；`resource_lineage.json`绑定生成shell/日志/资源摘要；`baseline_snapshot.json`保留原/修订结果与分数hash；`call_graph.json`明确实际与未执行路径。GitHub API公开快照保留在`user_{repo,commit,tree}.json`、`official_commit.json`，无需重访网络即可复算内容对应。

```bash
# CPU，只读旧工件，输出到新provenance目录；无API/GPU调用
python3 research/results/T022/provenance/audit.py
/home/yzx/doct/artifacts/envs/mpdoc/bin/python research/results/T022/provenance/pdf_resource_audit.py
```

本报告新增来源证据与资源限制，不把身份澄清当新方法，不归因历史优势，不重跑固定基线。后续继续原72题事实诊断并据其结果选一个公平小试方向。
