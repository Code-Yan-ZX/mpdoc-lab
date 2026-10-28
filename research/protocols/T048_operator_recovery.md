# T048 — T045操作事故后的固定模型技术恢复

## 事故与范围

2026-10-28约16:10 UTC，根操作者误将无argparse的 `scripts/t045_study.py` 当CLI用 `--help` 执行；原脚本实际启动重复workflow，未结清B/D journal使重复接口worker拒绝启动，异常入口写abort/STOP_SERVER。独立服务保险按设计恢复原owner，原服务被提前释放。这是操作者事故，不能归咎于方法、网络稳定性或模型能力。

独立初核有2950个generation start和2950个end，其中两个end为RemoteProtocolError/unknown，无响应或usage；无500。B已有6接口+48正式完整结果，D已有6+72；A/C/E/F各6+160完整结果、原standing标签、87冻结源码和evaluator均未变。两unknown分别是B `mmlb-1086` step3 AnswerSampler、D `mmlb-0495` step10 react_decision。旧结果/请求/unknown、原freeze、原失败、成本与事故标记全部保留，不删除/补0或改写原记录。详细证据见 `results/T045/operator_incident_review.json`。

本登记是在首次恢复模型请求前作出的技术修订，不是原连续T045实验。用户已要求实际固定模型实验；继续必要的可审查恢复，不重新索取已授实验授权。仅恢复B/D缺失结果，不能因已见分数改样、弱化原方法或重跑已完成失败。T047从未freeze或请求，若后续使用恢复服务，须在其首次freeze前明确修订服务身份。

## 最小恢复规则

保持同166题、原6接口/160正式划分/顺序、同原BF16 Qwen3.5-9B权重/完整vLLM配置/alias/8045端口/解码/seed/图上限。新服务有新PID，不能宣称原PID连续运行。原模型17文件按历史ModelScope下载SHA manifest只读核对并事前绑定；原T045未做的事前权重SHA不补造。

所有54个B、78个D已完成结果（含已知失败）完整身份/trace/request SHA核验后显式复用，不重新生成。两活跃题重新执行原冻结adapter的CPU控制流，但逐步返回原已收到的200响应；每一步必须stage、attempt及规范化完整actual payload（含图片字节/seed/采样）与原请求严格相同。仅到最后unknown边界时允许一次明确技术replacement，必须与原unknown完整payload完全相同，原unknown永久保留并关联新ID。不得从头发一整题、复跑已收200、重写prompt以迁就replay或对结果择优。若CPU控制流/工具状态无法精确重建则停止并报告，不放宽匹配。

DocPilot CPU工具使用独立T048 workspace，旧workspace不写。已解码确认普通clone会把绝对screenshot路径改掉，因此采用bwrap子进程mount namespace：host根目录只读，将T048 clone在子进程视图挂到原T045绝对logical路径，必要的工具缓存也用独立clone映射。这样只重定向文件I/O，模型看到的路径/图片/payload字节保持原样；明确禁止payload字符串替换。冻结前真实CPU重放必须通过，host原目录前后SHA必须相同，namespace命令与mount清单事前绑定；不满足则停止。后续未发题按原冻结adapter执行，未完成全部固定集前不输出B/D准确率。全部D旧结构JSON本次事前hash，原T045漏冻缺口仍保留，不能据新清单补称旧输入事前覆盖。

新 `src/t048` 不改原冻结模块或全局常量，不写旧T045结果/ledger；只读原方法及其固定资源。公开生成输入仅问题/源资源/必要结果投影，不含GT/类型/支持页/评分；完整GT与引用指纹保存在私有清单。冻结前独立CPU测试、真实活跃题replay到unknown边界，以及完整资源/旧记录/源码哈希检查通过。所有新原始wire、replacement映射和成本分账保留。

## 有限预算与判分

原科学截止1793310344及原全局9000生成不变：旧2950次物理请求加本次新请求累计，不重置；单case原已发（含unknown）加本次新发物理调用最多64，重放不发HTTP也不重复计历史usage。仅两unknown允许一对一技术replacement，不进行任何其他自动生成重试。原n8/empty候选等作者算法行为不改；4xx/已知解析失败仍0；新的unknown/5xx停止恢复，不填0或再发。服务owner仅清理自己新建的进程组，原GPU占用/服务启动与事故释放成本单列。

standing evaluator/hash/gpt-6-luna/temp0/max512/add_notanswerable=True不改。原同方法已结清标签按完整GT/预测/raw identity精确复用；旧完整但未判分或新答案可正常新评，不免费重生成。新裁判HTTP最多400，旧T045+新T048合计不得超过原2200；只有连接/超时允许一次明确记录重试，非法/未知不填0。原各标签保留，不挑较高分。

先登记复用的全部原接口结果及其标签，不按正确率决定资格；原接口已全部合格，不能因本次先看到结果另设门槛。运行原顺序剩余正式题，完整160/arm及全部有效标签结清才允许效果分析。不会自动训练、扩1091、调提示或延长截止。

## 报告与边界

原T045保留 `INTERRUPTED_BY_OPERATOR` 状态和原四组完整结论。恢复版7方法表（A/C/E/F原T045、C2原T046、B/D技术恢复）须同时标明继承与新生成来源，不称原连续六臂预注册结果或独立SOTA确认。主配对B−A、D−A；其他配对描述性，20k物理PDF聚类bootstrap seed20261028048及双侧McNemar，分母160不变、69物理PDF。任一B/D未完整则不出7方法效果排名。

分别报告原完整方法费用、本次新费用、重放次数、两技术replacement及原unknown缺失usage。完整含unknown成本无法精确则为null并给已记录小计，不用成功替换response估算原unknown费用。新服务时长加原启动/释放和准备成本不冒充独立method吞吐。生成数据上的同骨干方法比较仍有价值，但事故技术修订和开发集曝光限制始终公开。
