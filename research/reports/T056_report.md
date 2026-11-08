# T056 — 视觉条件与数值对应关系机制小试

- Status: DONE。全部生成、standing判分、来源复核和独立CPU复放完成；自有服务已释放。
- 结论：本版显式关系输入未显示收益，未达事前投入门，不扩量或进入本配方训练。
- 原Qwen3.5-9B BF16 / standing gpt-6-luna；没有训练新模块，不是端到端方法或SOTA成绩。
- Plan SHA: `181a2d6aa61f3bd11017cd6cdb98c2b2dad4efd44cc6000fd6a56c992829e067`。

## SUMMARY

检验的问题：原图、文字/数字和坐标相同时，增加正确的条件—数值关系，能否减少自然QA取值错误。
按纯问题侧规则及固定SHA选择24个不同物理PDF，另2个深入曝光接口，不按旧正确率选正式题。
题目身份固定后，四臂共享官方参考证据页及固定干扰页，每题实际3页。这是特权证据条件下的开发诊断，
参考页和认证对象均不保证覆盖题目的全部所需证据。

22正式题的完整局部对象/关系经两位源审，2题未知回退并保留24题分母。
B/G/C逐字节共享原子节点和坐标，包含竞争条件与数值；C增加源认证关系，G增加固定几何关系。
原生文字缺失的局部图表补充了283个人工可见节点，三臂共享，不能称自动OCR或免费输入。
G使用认证对象和节点，C还使用认证关系，均不能当作可部署系统成绩。

## RESULTS

全部结果采用未修改评测器及standing gpt-6-luna，显式add_notanswerable=True。

| 输入臂 | 正式正确/24 | 正确率 | 认证子集正确/22 | 正式格式失败 |
|---|---:|---:|---:|---:|
| A 原始页面＋原生全文 | 13 | 54.17% | 12 | 0 |
| B A＋原子文字框/坐标 | 13 | 54.17% | 12 | 1 |
| G B＋几何关系 | 12 | 50.00% | 11 | 1 |
| C B＋正确源关系（oracle） | 12 | 50.00% | 11 | 1 |

主比较C−B：1胜、2负、21平，净−1题，即−4.17个百分点；按PDF配对bootstrap 95%区间
[-16.67,+8.33]个百分点。C−G为1胜1负、净0，区间[-12.50,+12.50]。
正式24题中22题实际payload不同，两个未知题四臂严格复用同一请求。
区间很宽，不据此宣称正确关系普遍有害，也不把本轮未见收益推广为视觉对应学习无效。

接口0351/0547的8份输出均满足终答格式，过技术门，不计入正式成绩。
正式0115在B/G/C三臂均返回文字但缺少终答标签，HTTP200/stop，按冻结extract_final记0；
没有服务器请求失败、截断、盲重发或事后补标签。它不构成C−B的胜负。

### 全部C−B分歧的来源复核

仅沿用standing分数，来源复核不另判准确率。主审及独立复核均覆盖全部3处分歧，结论一致。

| 题目 | B→C | 可观察现象与解释限度 |
|---|---|---|
| 0254，唯一胜例 | 26%→Not answerable | B明确用Smartphone的24%→50%计算，但问题询问Bike；C改为拒答。属于范围/拒答变化，没有恢复目标数值绑定的证据。 |
| 1014，损失 | 11,749→9,107 | C只给终值；9,107与遗漏2,642租赁负债相容，但未披露操作数，内部路径未知。 |
| 0525，损失 | 32%→36% | 源中相关16+16=32，C只给终值，无法区分错误选格与算术错误。 |

不能从终值反推唯一错误链，也不能把答对直接解释为内部对应机制恢复。
事前门要求C−B净增至少2题且至少2份PDF有来源支持的对应修复；本轮净−1，观察到的数值单元格绑定修复为0。
因此停止当前显式图关系输入配方的直接扩量/训练。真正视觉关系模块及同监督grounding/SFT对照未运行。

## EXECUTION AND COST

104份逻辑结果及104标签全部结清：98次真实生成、6次精确输入复用；49次真实裁判、52条同题同答案判分复用、
3条冻结格式失败记0。全部物理请求收到响应，pending/unresolved及未知usage均为0，无自动retry。

| 实际费用记录 | 生成 | 裁判 |
|---|---:|---:|
| prompt tokens | 1,375,956 | 7,039 |
| completion tokens | 5,457 | 1,165 |
| total tokens | 1,381,413 | 8,204 |
| HTTP累计秒数 | 735.332 | 108.898 |

真实生成图像暴露294次。生成两个token details字段由服务返回null，未补0；裁判完整明细已重放，
其中reasoning_tokens=547，属于completion明细，不能再加到total。没有独立货币费用账单。
实际最大输入0451/G为60,611 tokens，与CPU容量预估一致。
各臂固定相同输出上限；额外节点/边增加输入长度，因此不是等输入token成本比较。

两次自有服务owner累计3,231.588秒（53.860分钟）：第一次1,122.501秒，第二次2,109.087秒。
这是含权重验证、冷磁盘读、依赖导入、预热、生成和退出的owner墙钟占用，不是纯GPU计算时间或方法延迟。
第一次未ready，0生成/裁判，原记录完整保留；第二次在相同科学配置下完成运行。
最终release_reason=generation_complete；自有API、engine、owner均退出，8056监听关闭，未停止他人进程。
完整源审总耗时和研究代理tokens未知，不能计零；已记录的组装时间不冒充全部准备成本。

## DEVIATIONS

首QA前发现若干PDF原生文字缺失，补充完整局部对象的人工原子节点及bbox，所有B/G/C共享，第二位源审逐图复核。
没有按效果换题、补派生答案、删竞争值或改变原图。

首次CPU容量预检在0451/C超出64k余量而停止，当时0生成/裁判、未创建plan。
统一改为短opaque ID及列式JSON，未删节点/边/页；旧builder和失败事件保留于
artifacts/T056/preparation/build_before_compaction.py及results/T056/preparation_events.jsonl。
最终104请求容量预检全部通过。

第一次服务采用默认lazy权重读取，冷磁盘等待使原1200秒启动窗口不足；主动停止的仅为自有服务，0科学请求。
在任何QA之前另登记一次I/O恢复：科学配置、权重、dtype、上下文、显存比例及全部payload不变，
只增加官方safetensors prefetch加载方式、启动等待改3600秒，保留原绝对服务截止。
第二次自有owner/API另使用best-effort I/O priority 2，未改全局配置或他人进程。
恢复协议、归档映射、两次权重核验及累计成本均经独立审计，无第三次启动。

## LIMITATIONS AND ANOMALIES

- 全MMLongBench历史曝光，本轮是新冻结开发队列，不能称独立确认；0120还是深入研究过的病例。
- 1060为叙述型对象，0733小图文字无法可靠认证，均未知回退，没有删出分母。
- 0151原始幻灯片自身带答案，位于标注对象外，各臂共享；关系图未另加该答案。
- 特权参考页、人工节点/边、小样本、局部关系覆盖及图序列化方式限制解释范围。
  本轮未检验视觉对应监督训练后的权重，也不隔离额外输入长度的影响。
- 没有新训练、外部确认或全1091题增益，既有基线和评测资产不变。

## REPRODUCTION

仓库逐题结果：results/T056/arms/*/results.jsonl、judgments.jsonl、paired.json。
汇总、配对区间和实际账本来自以下CPU命令，不发模型请求：

```bash
/home/yzx/doct/artifacts/envs/mpdoc/bin/python scripts/t056_analyze.py analyze
/home/yzx/doct/artifacts/envs/mpdoc/bin/python scripts/t056_audit_completed.py complete
python3 -m json.tool research/results/T056/service_attempts_cost.json
```

全部输入封存及容量检查见results/T056/{selection,input_inventory,capacity_preflight,freeze,plan}.json。
大型payload、原始PNG、source标注/复核及生成/裁判wire位于`/home/yzx/doct/artifacts/T056`，由清单SHA绑定。
CPU单元检查12项通过；独立完成审计PASS，完整复放104逻辑结果及未修改standing评测器，
核对全部请求/响应SHA、提取、节点/边、模型身份、两次服务、逐字段usage和释放状态，新增模型调用0。
独审见results/T056/independent_completed_cpu_audit.json；来源复核见posthoc_binding_review.json及posthoc_binding_peer_review.json。
事后来源复核与准确率判分分开。决定见results/T056/decision.json。

## QUESTIONS

无未决请求或待批准操作。本轮按事前门完成并关闭当前配方。
