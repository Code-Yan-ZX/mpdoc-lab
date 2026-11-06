# T054：DocAtlas 同9B适配准备

- Status: CPU_READY_WAITING_FOR_MODEL_SERVICE
- 上游：`microsoft/DocAtlas-Harness` commit `183be5498432b0e911e6e74daa177f8b6fd2532f`。
- 本报告当前没有真实生成预测、裁判成绩或方法排名；尚未启动GPU。

## SUMMARY

已准备与T045相同的6接口+160正式题公开输入、70份PDF、3526页原MinerU Markdown、3250局部图，10372个原始资源文件SHA绑定。公开case只含问题/文档与运行身份，不含答案、真实证据页或题型。原资源只读映射到官方目录格式，原始资源及上游源码不修改。

CPU集成核验通过：3526页全部可读，2920个Markdown图引用全部成功解析，0缺失。真实Read/Note工具子进程、官方Search/Review响应解析、工具call_id、图片转接、来源笔记、树注释、记忆归档后完整对话重建与每次Read最多3页保护均通过。真实PageIndex算法已走到受控同9B生成入口后由CPU桩终止，未发请求、未产生科学索引。

独立预发审查提出的三项保护已在0真实调用下修正：未结清session/已付费请求不得被重新建会话后转为失败0；每次主/辅助/建树请求绑定T053服务ready/PID/start_ticks/监听归属；全局请求/墙钟耗尽使用BaseException暂停，不给剩余题写0。另对工具参数加入严格JSON类型门。CPU注入覆盖未结清session、已付费无result、全局deadline、全局总调用、单题预算和服务身份变更六种边界，均通过且0网络。第一版CPU freeze及其源文件字节保留在`cpu_freeze_v1.json`和`/home/yzx/doct/artifacts/T054/cpu_revision_v1/`，修订不抹除历史。

上述为接线检查，不是模型效能测试。CPU的Search/Review和主agent响应明确为fixture，不计入研究预测。真实2接口题仍须等待父代理提供共享服务地址；正式160题必须通过不看正确率的接口门。

## IMPLEMENTATION

保留官方AgentLoop、四skills、post-note hooks与PageIndex。主agent的Responses API输入转换为Chat Completions；完整镜像保存function call ID、工具输出与图片标签，记忆归档后重新构造完整对话。官方SkillDispatcher依然运行隔离子进程；`scripts/t054_python.py`仅将Search/Review的辅助client替换为同9B记录器。

所有角色与建树调用统一本地Qwen3.5-9B、BF16、thinking=false。无强化学习或权重修改；不保留论文GPT-5.4辅助。PageIndex页文字入口改为已存在MinerU OCR，其他算法保持；输出树须通过物理页范围/非空校验，无静默平坦树fallback。线上/离线请求分别计费，未知网络状态写STOP暂停，不自动重试。

## VALIDATION

来源：`research/results/T054/preparation.json`、`research/results/T054/cpu_smoke.json`。重放：

```bash
/home/yzx/doct/artifacts/T054/venv/bin/python -m src.t054.runner prepare
/home/yzx/doct/artifacts/T054/venv/bin/python -m src.t054.runner cpu-smoke
```

首次真实生成前冻结：

```bash
/home/yzx/doct/artifacts/T054/venv/bin/python -m src.t054.runner freeze
```

配置、预算、接口与正式命令见 `research/protocols/T054_docatlas_same9b.md`。真实服务必须支持Qwen3.5原生tools；只接受localhost。CPU检查不证明任何模型端工具调用行为、context容量、最终答案正确性或速度，后续真实接口负责验证。

## DEVIATIONS

这是明确标注的同9B适配：替换Azure Responses传输，现有MinerU2.5目录重映射且用于建树页文字；64k context、32图片、Read最多3页、16主轮/32线上物理调用、128离线建树调用/文档及12小时整体墙钟。论文分数不能直接复用。

当前独立T054 venv继承Python3.10/mpdoc并只补pypdf6.21.4；官方声明Python>=3.11，未安装完整官方Docling环境。当前实际执行的工具及算法源码通过CPU兼容核验，环境差异保留，不能宣称官方环境一致。复用的历史MinerU解析成本未知，不能称端到端预处理免费。

## QUESTIONS

无须用户追加许可。等待父代理提供安全共享的同9B服务，然后执行固定两题真实接口。

真实入口由父代理`T053`工作流统一调度，本适配子代理不另行启动，避免双入口。独立CPU终审收据通过后，该工作流执行2接口→固定正式前8→全部160；异常请求不隐式重试。

父代理的T053首轮真实smoke后释放原服务，T054仍为0真实API。因此在正式前归档第二版CPU freeze和字节，增补`T054_SHARED_READY`续跑服务ready接线；默认旧ready保留。T053旧`runner.verify_service`硬编码旧ready，现由T054核验显式绑定的ready SHA与同目录模型验证收据，仅复用未修改的T053 runtime进程/监听helper。17文件canonical模型清单、BF16、.47、64k/32图/2序列/4096 batch/8053均严格检查。不修改T053旧源码/plan，也不修改T054提示、模型、算法、解析、样本和预算。最新接线已完成父代理独立复核：新freeze全部文件/config校验通过，28项ready路由测试在阻断网络下复核通过，真实旧服务已释放而不能绑定，canonical17文件收据已核对；当前仍0真实模型/裁判API，等待新服务后执行原真实接口门。

第三版接线误加了仅GPU2限制，已在0API阶段归档第三版freeze/源码后纠正。现允许同型号任一物理单卡；绑定时只读查询index/name/UUID，严格要求`NVIDIA GeForce RTX 4090 D`、index与ready配置一致，并将硬件身份固定到runtime。之后按原方式每call检查固定ready SHA/PID/start_ticks/socket，不重复硬件查询、不改ready。相关CPU测试覆盖同型GPU0/1/2接受、非法index/异型号/查询index不匹配拒绝；原完整工具integration结果按未改动的算法/传输/解析源码SHA作为source proof复用，没有重跑科学预测。


## 2026-11-06 实际停机数据CPU诊断

原服务实际发出88次PageIndex建树请求，87个HTTP200响应、1个停机未结，在线QA和正式结果均0。首接口题mmlb-0681对应24页学生手册，实际花费84次建树调用后，冻结adapter拒绝PageIndex输出的非法物理范围`12:9`；不是网络失败，也不能据此判断QA准确率。第二文档发出4次树调用，其中1次停机时未结，原unknown及费用保留。首题结果中的calls=0仅指在线agent调用，不能据此把84次建树称为免费。

本次只做CPU取证，未改原算法、adapter范围约束或旧结果。GPU1优先T053全1091题对照；T054仍HOLD，先设计明确索引恢复后再申请计算。原始ledger、故障收据与逐文档成本见`research/results/T054/restart_cpu_diagnosis_20261106.json`。
