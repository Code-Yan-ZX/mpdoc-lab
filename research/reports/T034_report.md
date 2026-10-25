# T034：组合条件视觉证据绑定小试

2026-10-25（Asia/Shanghai）。结果：**本版没有观测到收益，停止扩量。**

- Status: DONE
- 生成代码提交：`eb8cf14a`；单次裁判恢复冻结：`19052cfa`；精确源码与输入以`freeze.json`、`grading_freeze.json`及恢复freeze为准。
- GPU0自有服务已释放；累计3595.386549秒（0.998718小时），低于4小时上限。
- 正式v2计划SHA256：`05d095394e3a7205f72b4d2306225bbea85892ff30f375e941ebeb0203eae082`。

## SUMMARY

56题小试分为开发8题、确认48题。确认集不筛选U、独立匹配I、联合约束J均为22/48（45.83%）。主比较J−I为1胜1负、净0；35份物理PDF聚类bootstrap的95%区间为[−6.00, +6.12]个百分点，题级精确McNemar参考p=1。原正确24题中J保住21题、损失3题，未达到保护门槛。源图复核没有认证出联合选择器修复真实条件错绑的病例。

全部56×3=168条正式终答和固定裁判评分已结清，0未决；确认集三臂各48条均成功完成终答抽取，分歧并非执行失败造成。没有在确认集调参或扩大到1091题。自有GPU服务已释放。

## 实现与同预算对照

冻结底座为SD + DocMemo页摘要，身份为T029 `s1c0p0/r1`，历史全量661/1091。保留其实际QA原图、物理页序和导航概述，本轮不重新检索。历史661不是本轮同期控制；U也是新增的两阶段结构化阅读控制。

共享Qwen3.5-9B视觉reader抽取问题操作数、条件、候选值、单位、页/对象/行列/bbox及逐字段匹配依据，随后由三个确定性选择器给出候选优先级：

| 臂 | 选择规则 |
|---|---|
| U，不筛选 | 保留所有候选 |
| I，独立匹配 | 各条件true加分、false减分，按操作数独立排序 |
| J，组合条件绑定 | 要求完整条件合取，检查原子来源一致性及重复/冲突；不完整候选作为fallback保留 |

**这是无训练的可执行约束原型，没有训练新的视觉匹配head。** J能拒绝显式冲突，但仍依赖reader提供的候选和来源标签。原始候选和原图始终保留，最终模型可以重读并覆盖选择建议，因此不声称强制忠实推理或真实视觉对应已经建立。

三臂共享同一份真实reader返回、全部原图和最后回答模板；final只改变选择mask，不暴露臂名或内部证书。每臂逻辑预算均为reader最多8192输出token + final最多8192，总上限16384；上下文131072，native thinking关闭，temperature=0.1、top_p=0.001、同题同seed。精确同题同payload复用一次实际响应，避免把模型随机差异当选择器效果。实际输入长度和输出用量略有差异，均另行记账，没有声称实际计算量逐token完全相等。

原`evaluation/evaluate_responses.py`、standing `gpt-6-luna`及其512输出、temperature=0、include NA、SDK retry=0契约保持不变。代理源图审阅只作机制归因，不修改正式裁判标签，也不冒充独立人类标注。

## 样本与干预覆盖

确认48题来自35份物理PDF，最多2题/PDF；旧错24、旧对24，各层均为single12/multi7/NA5。确认与开发8份PDF、T030/T031开发PDF按内容SHA隔离。确认中32题/26份PDF曾见T032，仅16题/9份PDF未见T032；因此这是历史分数富集的内部机制小试，不能估计全1091题总体准确率或全新数据泛化。旧错也不自动等于真实错绑。

选样使用问题侧数值表图、多条件线索和既有布局，历史分数仅用于固定分层；GT答案与证据页只用于判分和事后源图复核，未进入reader/selector/final。原请求恢复的185张原图字节及页序、全部实际wire和算法输入白名单通过独立核验。

确认reader合法36/48，12题无效时三臂统一空候选并重读原图；这些题保留在分母。全56题reader合法42、无效14，错误包括非法bbox、印刷页误当所供物理页、一次非正常结束和一次操作数数量越界。未循环重抽。

确认I/J选择mask实际不同15/48；另33题final payload完全一致，均共享实际响应且分数一致。13题三臂payload完全一致，其中12题来自reader失败。选择器作用范围有限，不能把48题都称为有效的联合绑定干预。

## RESULTS — 配对结果与保护题

| 确认指标 | U | I | J |
|---|---:|---:|---:|
| 全部48题正确数 | 22 | 22 | 22 |
| 旧正确24题保留 | 21 | 22 | 21 |
| 旧错误24题恢复 | 1 | 0 | 1 |
| single，24题 | 11 | 11 | 11 |
| multi，14题 | 5 | 6 | 5 |
| NA，10题 | 6 | 5 | 6 |
| 确认终答执行失败 | 0 | 0 | 0 |

| 比较 | 胜/负/平 | 净正确题 | 物理PDF簇95%区间，百分点 | 题级McNemar参考p |
|---|---:|---:|---|---:|
| J−I，主 | 1/1/46 | 0 | [−6.00, +6.12] | 1.0 |
| J−U，次 | 0/0/48 | 0 | [0, 0] | 1.0 |

bootstrap固定10000次、seed=20261025，以物理PDF为簇，保留同PDF的全部问题。J−U所有观察标签相同使经验区间退化为0，这不是总体等效、非劣或所有绑定方法无效的证明。题级p值不消除簇内相关性。

J的旧正确损失为0351、0998、0696；U相同，I只损失0998、0696。因此J对I多伤1题，对U没有独立收益。旧错中唯一恢复0440也被U恢复。历史标签是保护诊断，不是本轮同步重新运行的原始单次QA，不能单据旧24正确与当前22正确作严格因果比较。

## 原图机制复核

原图审阅覆盖全部J/I或J/U答案变化及三道预定开发病例。以下均保留固定裁判标签。

| 病例 | 原图及轨迹证据 | 对本版机制的判断 |
|---|---|---|
| confirm 0351，J相对I损失 | Jan 2018的Very值为27，25属于其他月份；另一页Total/Not too为17。reader把25错绑到Jan 2018且标true。I最终重读得27−17=10；J沿用25−17=8 | 内部自洽的错误标签通过联合约束，真实时间绑定未修复 |
| confirm 0440，J相对I获分 | Table 8只到第三步，没有题目问的第四步。J/U均按原题范围回答不可答；I将第四步换成第三步并计算2885。共享reader已错误重述条件 | 正确保留范围，但没有联合选择器修复数值绑定的证据；U同样成功 |
| dev 0120 | 原图U.S.30–49为72%、Germany为35%，差37个百分点；候选将德国写成71且遗漏35，操作数还把两国合在一起 | J无法从缺失候选恢复正确值，三臂均错 |
| dev 0547 | L1-only首行AP50为57.3，AP为35.8；reader没有57.3，却把另一行39.9标为AP50、L1-only并全部true | 错误列/配置标签通过AND，I/J请求相同，三臂均错 |
| dev 0214 | reader输出印刷页8，实际供图物理页10/7，被严格拒绝后各臂同回退 | 页定位接口失败，未形成匹配干预；题干年份范围对应另留未决解释 |
| dev 0642 | 图中Small=80M，reader遗漏容量条件并取错11B端/系列值；I与J/U仅舍入精度不同 | 仅输出精度变化，全部错误，没有绑定修复 |

因此源图认证的自然条件错绑修复为0、涉及PDF数为0。核心局限是**正确值缺失、问题条件漏抽或来源标签本身错误时，再对自报字段做合取并不能建立视觉对应**。最终模型重读有时反而越过错误候选救回答案（0351的I），因此不能只看选择器certificate宣称有效。

## 继续门与费用

预登记要求J−I净增至少3且PDF区间下限>0、J−U净增至少2、旧正确损失至多1且不多于I/U、至少两个不同PDF认证自然错绑修复，并且分母完整、预算守约。效果、保护和机制门均失败；完整性与预算门通过。最终决策为`stop_this_version_no_expansion`。

| 阶段 | 物理请求 | token | 说明 |
|---|---:|---:|---|
| 旧v1开发 | 21 | 171376 | 确认前接口修复，旧预测不入正式分母 |
| 正式v2生成 | 173 | 1457861 | 56 reader + 117 final，51个精确同payload别名覆盖168逻辑final |
| 生成研究合计 | 194 | 1629237 | 输入1489744、输出139493；usage全部已知 |
| 裁判研究合计 | 62 | 至少9419 | 61成功 + 1原连接失败；失败usage未知，不补0 |

GPU两次自有会话累计3595.386549秒（0.998718小时），其中v1为665.214036秒，均结算且只计一次，低于累计4小时上限；端口8034及所属服务进程已释放。请求耗时可以并行，不能相加当GPU占用。未重新测量历史摘要、检索和模型离线准备成本。

## DEVIATIONS

确认及判分前，v1开发发现固定type枚举错误拒绝age_group/condition/dataset。v2只放宽非空≤64字符串类型名，reader提示逐字不变，其余匹配函数AST及全部56题输入不变；27项机制/接线检查与独立预检通过后，同56题重新生成。旧21次请求、source、plan、raw与GPU费用完整保留，限额不重置。未按新正确率调算法。

## ANOMALIES

判分第21次请求遇APIConnectionError，无HTTP/usage，三条同预测逻辑标签保留null而非0。原始42事件和全部54条评分先归档；冻结并独立预检后，仅一次原payload显式恢复成功。51条此前有效标签逐字保留，仅3条null补齐，然后用未改的评分器完成其余题。研究物理账为61成功加原失败1，不能只报active journal的61。恢复入口不可再次执行。

reader无效14/56、确认12/48，均按既定回退保留在分母，终答失败为0。0214题干年份与图表对象的对应、0642一位小数的截断/舍入约定仅作局部解释未决，不改变固定裁判分数，也不影响对明显错值及错误配置的判断。

## 可复核交付

[预登记协议](/home/yzx/doct/mpdoc-lab/research/protocols/T034_compositional_binding.md) · [代码说明](/home/yzx/doct/mpdoc-lab/src/t034/README.md) · [确认分析](/home/yzx/doct/mpdoc-lab/research/results/T034/analysis_confirm.json) · [逐题配对](/home/yzx/doct/mpdoc-lab/research/results/T034/paired_confirm.csv) · [源图复核](/home/yzx/doct/mpdoc-lab/research/results/T034/source_review.json) · [独立终审](/home/yzx/doct/mpdoc-lab/research/results/T034/independent_review.json)。大图、压缩HTTP请求/响应和逐题trace位于`/home/yzx/doct/artifacts/T034`；仓库保留路径、SHA及请求账本。

[最终来源补充审计](/home/yzx/doct/mpdoc-lab/research/results/T034/final_source_metadata_audit.json)确认补齐机制元数据后统计与费用不变；[完成收据](/home/yzx/doct/mpdoc-lab/research/results/T034/completion.json)确认服务进程及端口释放；[交付索引](/home/yzx/doct/mpdoc-lab/research/results/T034/artifact_manifest.json)及[大文件逐项SHA索引](/home/yzx/doct/mpdoc-lab/research/results/T034/external_artifact_manifest.json)覆盖全部结果及外部原始数据。

只读重算，不产生模型/裁判请求：

```bash
/home/yzx/doct/artifacts/envs/mpdoc/bin/python -m src.t034.runner check --split all
/home/yzx/doct/artifacts/envs/mpdoc/bin/python -m src.t034.grade check --split all
/home/yzx/doct/artifacts/envs/mpdoc/bin/python -m src.t034.runtime status
/home/yzx/doct/artifacts/envs/mpdoc/bin/python -m src.t034.analysis --split confirm --mechanism-review research/results/T034/source_review.json --output /tmp/t034_recompute/analysis_confirm.json
```

上述analysis命令读取`plan.json`、各臂`results.jsonl`、`judgments.jsonl`、`readers/`、实际trace、生成/评分journal、`prior_attempts.json`、`judging_incidents.json`、`service_sessions.jsonl`和`source_review.json`，统一重算表中准确率、胜负、保护题、干预覆盖和费用。所有原始输入SHA都记录于输出`input_sha256`。独立复算可运行：

```bash
/home/yzx/doct/artifacts/envs/mpdoc/bin/python research/results/T034/audit_scripts/independent_review.py
/home/yzx/doct/artifacts/envs/mpdoc/bin/python research/results/T034/audit_scripts/final_source_metadata_audit.py --analysis-sha256 2d19f0c88d1c56a0f802d1750f102c740882cef8d23b4972b3d66e14887d7025 --source-review-sha256 020699a12a005de11b5b9ab5635c576b9a6cafff68341c8a35fe2e670bb3b039
```

独立脚本只读取本轮数据并更新独立审计回执，不发模型、裁判或GPU请求；最终审计记录输入一致、全部统计一致、源图队列6/6覆盖、旧核心科学资产未改。27项检查的准确命令和原始结果见`integration_checks.json`，v1修复前后原输入/函数AST一致性也在其中。

## OWN ANALYSIS

现有数据支持停止本版扩量；没有验证整个组合绑定方向无效，也没有证明已达到论文创新或训练方法效果。若以后重启，应单独检验从图像可靠地产生候选与来源对应的能力，而不是在本确认集继续改条件规则。

## QUESTIONS

无阻塞问题。本次授权的小试已完成，不自动训练或扩样。
