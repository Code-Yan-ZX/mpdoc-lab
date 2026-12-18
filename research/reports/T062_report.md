# T062：互补探索原型在接口门停止

- Status: DONE，预注册接口试跑与全部实际费用结清；正式效果 NOT_EVALUATED。
- Plan SHA256: 0f30cd27f11bddea3c1b07c1b9f347ed709741bb0853fd4f3cac485de8a64ae0。
- GPU2自有服务于2026-11-18 17:21:35至17:26:54（Asia/Shanghai）执行并释放，随后结清接口standing标签。

## SUMMARY

实现同Qwen3.5-9B、共同页池/索引/账本与预算上限的普通去重、固定关系分工、动态未确认关系分工三组。2题接口的6份输出均形成有效终答，但来源锚点为0，未通过事前接口门，因此16题正式比较没有启动。

本轮得到一个明确的实现诊断：**最终答案未知，不应导致已经观察到的局部对应关系也被丢弃。** 两道计数题都被表示为单个“最终数量”关系，26份真实观察全部unknown，账本始终为空；动态与固定组选页相同，重分配和提前合并未激活。当前无法估计提分或调用效率增量，也不足以否定用户假设。

## RESULTS

| 实际2题接口 | 有效终答 | standing正确 | 来源锚点 | 提前合并 | 逻辑调用 |
|---|---:|---:|---:|---:|---:|
| 普通去重 | 2 | 0/2 | 0 | 0 | 14 |
| 固定关系分工 | 2 | 0/2 | 0 | 0 | 14 |
| 动态关系分工 | 2 | 0/2 | 0 | 0 | 14 |

6份终答均为Not answerable，原standing gpt-6-luna标签全部为0。这两个历史曝光接口题用于检查接线，不作方法准确率或效应比较。正式0/16，配对统计及bootstrap均NOT_EVALUATED。原自动summary.json保留INCOMPLETE；interface_summary.json明确STOPPED_AT_INTERFACE及已执行输出全部结清。

## SOURCE MECHANISM REVIEW

独立复核32份wire、6份账本和12张实际原页，图像与原PDF重新渲染一致：

- 0304原页8的响应明确提到Figure 13、14属于Appendix G，原图和原生文本相符；由于总数量仍标unknown，整条记录被丢弃，后续查询没有使用线索。原页13可见A/B下Figure 5–8，原页14可见E/F/G下Figure 9–14，但未形成局部对象清单。这支持状态表示瓶颈，不证明模型已知道最终总数。
- 0152实际读到目录、章节标题、学习策略及FAQ，没有读具体样例问题页；还混有选页覆盖不足和原生文本全空，不能只归因于数量表示。

26份实际观察全部一开始就是unknown，不是大量supported事实被引文检查拒绝。另有一条数字页号被写成字符串，在固定/动态两组逻辑记录中被拒绝；它本身也为unknown。保留部分事实后仍需处理对象重复引用、真实归属及范围完整性，当前没有修订版效果。

来源复核为results/T062/source_review.json；next_iteration_design.json为DESIGN_ONLY_NOT_RUN。核心调整是分别记录对象存在、对象—章节归属和范围边界，再由未闭合关系改变取证任务。

## COST AND VALIDATION

32次实际生成全部收到响应，无未知。共享前缀和相同终答精确复用后，对三组计42次逻辑调用、60图次。物理输入69071、输出1301、总70372token；逻辑总91305token分别报告。standing实际2次请求、263token，支持6条标签；无自动重发或人工改分。

owner含加载/预热319.371秒，工作流319.720秒；请求耗时和108.911秒含并行，不等于walltime。完整抽取准备时延未单独计时，不能当零；共享准备为18PDF/916页，规模见preparation_inventory.json。未训练或扩大本版实验。

7项CPU边界测试通过。独立closeout审计PASS_PROTOCOL_STOP，21项通过、0失败：43公有/2私有指纹、全量raw生成与standing离线重放、46张wire图对12张原页、usage、每组每题7调用/10图次上限、22历史基线资产及原评估器均匹配。owner退出码0、无存活自有子进程，释放早于补充判分；未修改他人进程或旧结果。

## DEVIATIONS AND LIMITS

按事前接口门停止，没有删题、改提示或换接口重跑。工作流原始needs_attention状态保留；接口结算在释放后单独运行原裁判代码，始终在原100次和5小时预算内。

冻结协议“6个正式PDF原生文本为空”是文字错误：实际为正式5＋接口1；0318另有53/54页为空。10/16正式题被保守全文门阻止早停，本批至多4题具备早停可能；正式未运行，不能把覆盖限制写成测得零效应。初始至多4条固定关系，尚未动态新增遗漏关系；同题内两条路径顺序执行、案例并行，不报告路径并行加速。

字面来源及关键词检查不能认证语义充分性。GoT、AGoT、SIGHT和MultiSearch已有展开/去重/合并先例，近邻见literature_boundary.json。当前不宣称原创、稳定收益或SOTA，历史摘要底座661/1091保持原样。

## REPRODUCTION

仅CPU离线复算，不请求模型或裁判：

    cd /home/yzx/doct/mpdoc-lab
    /home/yzx/doct/artifacts/T057/venv/bin/python research/results/T062/interface_closeout.py
    /home/yzx/doct/artifacts/T057/venv/bin/python research/results/T062/closeout_audit.py

来源：results/T062/results.jsonl、judgments.jsonl、generation_requests.jsonl、judge_requests.jsonl、interface_summary.json、closeout_audit.json。大wire/页图位于/home/yzx/doct/artifacts/T062，索引包含路径及SHA256。原analyze入口会重写自动报告，阅读本结算报告时以接口结果为准。

## QUESTIONS

无。停止本版，保留全部失败和正式未执行分母。
