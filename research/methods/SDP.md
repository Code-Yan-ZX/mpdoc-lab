# SDP方法定义卡

2026-10-22。当前规范名称：**基于SimpleDoc的本地实现（SimpleDoc-local；项目标签SDP）**。

SDP是实验底座标签，不是已证实的创新算法名。历史净36题归因仍未决，但不再阻塞未来新增机制的研究。

## 真实组件与来源

| 模块 | 做什么 | 来源／身份 | 实际实现 |
|---|---|---|---|
| 离线页摘要 | PDF页图像、可提取页文字 → 物理页码→静态页摘要 | DocMemo预处理流程（只复用静态产物）；继承/基础组件 | `/home/yzx/doct/artifacts/DocMemo/preprocess/generate_summaries.py:38` `summarize_page` |
| ColQwen2.5候选页召回 | 原问题、文档页embedding → 候选物理页top30 | 既有ColQwen2.5多向量检索＋本地离线缓存读取；继承/基础组件 | `/home/yzx/doct/mpdoc-lab/preprocess/generate_query_top_pages.py:98` `main` |
| SimpleDoc摘要导航选页 | 原问题、候选页摘要（按物理页数字排序） → 所选页码、问题相关导航概述 | 继承SimpleDoc流程和导航提示；继承/基础组件 | `/home/yzx/doct/mpdoc-lab/modules/step02_page_retrieval.py:65` `query_llm_for_page_retrieval` |
| SimpleDoc所选页多模态QA | 原问题、所选PDF页图像、页号、导航概述、可用页文字 → QA原始回复、终答或继续检索请求 | 继承SimpleDoc ReasoningAgent及QA核心；继承/基础组件 | `/home/yzx/doct/mpdoc-lab/agent/reasoning_agent.py:21` `custom_generate_reply` |
| SimpleDoc交替调度 | 检索Agent与QA Agent的消息 → 按聊天消息预算交替调度 | 继承普通GroupChat controller；继承/基础组件 | `/home/yzx/doct/mpdoc-lab/pipeline/groupchat_controller.py:10` `create_groupchat` |
| 运行与评价适配 | 原始请求/回复与物理页图像 → 页图对齐、wire账本、统一终答 | 共享T021适配与离线revision-v2评测；继承/基础组件 | `/home/yzx/doct/mpdoc-lab/src/t021/baselines.py:109` `_patch_simpledoc` |

上述模块均可准确命名；它们不是SDP新增有效模块的清单。DocMemo只提供静态摘要预处理产物，没有启用其记忆读写。

```mermaid
flowchart LR
  Q[原问题] --> C[ColQwen候选页]
  S[离线页摘要] --> N[SimpleDoc摘要选页]
  C --> N
  N --> P[所选PDF页图像]
  P --> V[SimpleDoc视觉QA]
  N -->|导航概述| V
  V --> A[原始回复及统一终答提取]
```

## 版本与成绩归属

| 版本 | 页帽／总尝试数 | 成绩归属 |
|---|---|---|
| 历史T021 SDP，离线v2评分 | 9页／3次 | 664/1091，原SD628；只属于这套历史实现 |
| 当前工作配置 `sdp_working_uncapped_single_attempt` | 无硬页帽／1次 | **未运行、未评分**；不能贴664或+36 |

工作入口：`python3 pipeline/run_sdp_working.py --describe`。模型、提示、摘要、候选和原控制流程沿用T021；在线原v1提取与未来统一离线v2评测分开声明。max_iter=3实际只有一次QA。

## 论文基础系统描述

> 我们以SimpleDoc的摘要导航与多模态问答流程为基础，使用ColQwen2.5候选页检索，并复用DocMemo预处理产生的静态页摘要。上述继承组件构成实验底座；后续新增机制的贡献在相同执行条件下单独评估。

## 已经试过，不能换名当作新成功模块

| 实现机制 | 已有结论 |
|---|---|
| 操作需求驱动证据覆盖控制 | 未确认超过通用充分性主动对照，格式门未过；不能将次要臂最高分替换主结论。 见`research/reports/T015_report.md` |
| 问题约束驱动补读 | 相对普通补读未确认收益。 见`research/reports/T017_report.md` |
| 邻页/续表扩展 | 未确认关系扩展收益；不能把oracle补齐空间当作自动算法收益。 见`research/reports/T020_report.md` |
| 读页前五字段适用性筛查 | 本批改善均未新增页，相对同页重读未确认；不同于读后固定事实的合并实验。 见`research/reports/T020_report.md` |
| 先抽原页事实再普通合并 | 未通过确认；两臂合并器相同，事实优先臂没有独有必要事实恢复，不换名重复宣称新方向。 见`research/reports/T022_report.md` |

## 下一步候选接口

**读后事实适用性筛选**：设计中的候选模块，尚未实现、未实验，也没有新颖性结论。

输入是同一份原页reader实际产物，而非各臂重新读取的不同事实；实际阅读产物仍可包含误读，不是已认证真实事实。研究实体、时间、单位、范围是否适用于问题；冲突与未知分别记录。它接在共用事实读取之后、共用最终合并之前。

这不同于T022的先抽事实（只变读取，合并相同），也不同于T020读页前的摘要字段筛查。它是本地未完成的读后对照条件，不能据此宣称世界首次或必然有效。

计划3臂：A普通事实整合、G通用复核、M显式适用性复核；共同渲染器只将keep/uncertain事实ID的原始文本送给相同合并器，不改写事实，不把各臂长理由或新答案提示送入final。各臂2次调用、相同fact records、页图暴露、输出上限和第一步结构。**主比较M−G，M−A为次比较**，避免额外一次复核或调用解释收益。第一步必须是有用的处理，不能用空调用凑预算。三臂均输出同一批fact_id的keep/drop/uncertain，遗漏按共同uncertain规则处理，不默删事实。

当前未选样、未冻结提示、未运行。执行前仍需把状态字段/适用判断规则、触发日志、预算和确认门写成单独协议；本定义卡不直接授权执行。

## 后续推进规则

1. 不再将解释旧36题作为进入下一步的门槛；历史归因保留未决。
2. 新增机制使用自己的描述性模块名，逐项指明在现有流程中改了哪个输入、状态、决策或输出。
3. 未来小试同时运行同批冻结样本上的共同起点/主动对照和新增机制；不先重跑旧1091基线。
4. 统一离线v2终答提取与原gpt-6-luna评测，记录实际成本、失败、触发率、损伤和配对区间；原文核查不替代裁判。
5. 名称代表机制身份；创新性和收益必须分别由文献核查及公平实验支持。

机器可读合同：`research/results/T027/method_contract.json`；复算：`python3 -m src.t027.method_contract --check`。
