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
