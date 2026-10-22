# T021：终答抽取修订与小规模执行验证

日期：2026-10-22。同raw重抽、变化答案重评及固定16次QA小试均已完成，GPU2已释放。原T021全部生成、判分、成本与冻结源码保持原字节。小试未确认通用的轮次/截断修复，未扩大重生成范围。

## SUMMARY

统一重抽四方法全部3473条已有输出，采用层级analysis隔离、保守末尾终答恢复及结构明确的JSON终答恢复。81条原失败恢复为可评终答，31条原成功因分析混入、重复/未闭合结构等被撤销；这112条逐字答案变化以原gpt-6-luna提示重新评分，其余3361条精确复用原有效判分。同raw修订新增生成0次。

81条恢复中26条经裁判判对；31条撤销中15条原先获分，三套全量正确数合计净增11。这是后处理修订，不是新方法效果，不以涨分选择解析规则。原诊断72题的成员、顺序和分层保持不变，追加版本映射，不重抽样。

## RESULTS

所有3473条评分已决，无未决或裁判截断。

| 方法 | 原全量正确/1091 | 修订全量正确/1091 | 原共同200 | 修订共同200 |
|---|---:|---:|---:|---:|
| SD | 627（57.47%） | 628（57.56%） | 116（58.00%） | 114（57.00%） |
| SDP | 661（60.59%） | 664（60.86%） | 107（53.50%） | 107（53.50%） |
| DocMemo | 637（58.39%） | 644（59.03%） | 121（60.50%） | 119（59.50%） |
| DocLens | — | — | 133（66.50%） | 133（66.50%） |

| 方法 | 复用旧判分 | 答案变化/新判分 | 恢复终答 | 撤销终答 | 修订后执行失败 |
|---|---:|---:|---:|---:|---:|
| SD | 1071 | 20 | 13 | 7 | 116 |
| SDP | 1073 | 18 | 15 | 3 | 101 |
| DocMemo | 1017 | 74 | 53 | 21 | 108 |
| DocLens | 200 | 0 | 0 | 0 | 1 |

来源：`revision_v2/analysis/{metrics_old,metrics_new,old_new_comparison,paired_common200}.json`及逐题`formal/*/{results,changes,scores}.jsonl`。原全量和共同200分母分别固定；不得把DocLens子集和其他方法全量直接排名。

| 方法及正式范围 | 修订可答题 | 修订不可答题 |
|---|---:|---:|
| SD，1091 | 495/847（58.44%） | 133/244（54.51%） |
| SDP，1091 | 532/847（62.81%） | 132/244（54.10%） |
| DocMemo，1091 | 538/847（63.52%） | 106/244（43.44%） |
| DocLens，200 | 98/155（63.23%） | 35/45（77.78%） |

## COSTS

重抽没有新生成或额外GPU服务。原生成字段、页数、调用和耗时逐条保留，不再次计费。重评新增112个实际gpt-6-luna请求，全部成功且usage已知：输入26088、输出5338 tokens；并发HTTP耗时和1742.993秒，裁判实际墙钟147.419秒，二者分开报告。旧9个裁判探针复用，无新增探针。小试的生成/GPU/裁判成本另外报告，不并入同raw修订。

## 有界小试与重生成边界

小试身份与16份载荷在生成前冻结；四个真实length case各新16k/32k同seed配对，两个正常stop对照仅32k，六个query边界case只在已算好的第二次选页上补一次原问题QA。最多16次新QA、360448输出tokens，未启动新全量生成。12题的旧QA载荷、图片和文本重建与原请求逐字一致；4对新请求仅max_tokens不同。

小试已完成，以下正确数均来自原gpt-6-luna/同提示词，不由执行agent自判：

| 小试组 | 新QA | 显式终答 | 正确 | 实际输出tokens |
|---|---:|---:|---:|---:|
| 4个旧length，新16k | 4 | 4/4 | 1/4 | 12338 |
| 同4题同seed，新32k | 4 | 2/4 | 0/4 | 68741 |
| 正常stop对照，32k | 2 | 2/2 | 2/2 | 2025 |
| query边界后补一次QA，16k | 6 | 4/6 | 2/6 | 6211 |

16次生成全部HTTP成功；16次容量检查全通过，最大prompt+输出预算96655<131072。实际输入275309、输出89315 tokens，均已知。GPU2独立会话实际占用1798.204秒（含加载和实验准备等待），运行并发3；会话结束后GPU2为17 MiB/0%，释放记录`pilot/runtime_completion.json`。小试判分精确复用4个历史同文本raw判分、2个同case同答别名，仅新增10个实际裁判请求：输入2471、输出299 tokens，HTTP耗时和39.568秒，0新探针、0未决。旧生成与旧判分成本不重复收费。

**未确认把输出上限统一提高到32k能修复截断。** 四个旧length在新16k下均已完整结束，而32k有两题反复分析至32768；不能只按旧length身份推断所需预算。即使新16k/32k配对使用同seed，动态批处理等因素仍可能造成输出不逐字相同，本次小样本不能证明预算的因果损害或准确率规律。

**未确认单纯增加轮数能修复导航后的事实回答。** 续读只检验缺少的一次阅读，六题中四题形成终答、两题仍继续query，裁判仅两题正确；不能声称完整循环控制器已修好。实际请求核查表明六个query case中3个重复原检索载荷、2个真实传入改写查询、1个update与原问题仅在首尾空白外逐字相同而不可区分；冻结plan的模型返回字段相等标志不能替代实际HTTP证据，附加核查不改plan或已发载荷。需要先在小样本核验真实query传递、有效新页/事实及停止条件，而不是批量重跑202条query样本。

逐题载荷、raw、finish及usage见`pilot/{plan,summary}.json`、`pilot/{requests,results}.jsonl`；真实检索输入见`pilot/query_propagation_audit.json`；小试判分与来源见`pilot/grading/{plan,summary}.json`及`scores.jsonl`。6个预留确认case未运行，未因开发小试结果自动扩样。

执行修复范围清单保留在`reuse_inventory_summary.json`、`unresolved_execution_inventory.jsonl`：3147条已有明确终答可以继续复用（不代表事实全对）；326条仍有执行/格式问题，分为194条明确导航、68条最终length、47条歧义格式、17条缺QA返回。它们是待处理路径，**不是已决定重跑326题**。先复用候选、选页、图片和raw，等待相应策略通过小试，再确定最小生成范围；当前不统一扩大32k、不混合补错题成绩、不扩全量。

## DEVIATIONS / ANOMALIES

正式新评分前的一版重抽草案误撤销了已有明确终答：对既有scratchpad错闭合兼容过窄，以及DocLens分析JSON损坏后的显式末尾prediction未恢复。该版尚无任何新评分，源码、freeze、全部草案输出/计划原样归档到`pregrade_structural_review_v0/`。补齐纯结构回归后重新冻结最终parser，SHA256为`b89e1749ff7e37bc72ac90c81f89242d99ad08fbf8aec11544bd31348c30c3dc`，此后未按新分修改规则。小试的两份离线预发布计划同样归档；12题身份与16载荷hash保持不变。

parser以栈隔离嵌套think/scratchpad，拒绝混合导航/重复终答/尾随分析；恢复未闭合scratchpad要求finish=stop和单一行首终答后缀。完整终答已闭合但整段finish=length的情况不简单等同答案截断。JSON词法恢复仅针对analysis字符串格式损坏而末尾仍明确唯一scalar终答字段的结构，不从分析中猜答案。20组回归及独立边界检查通过。失败仍计零，裁判原始分保留；不得从query、截断分析或空答案制造事实。

## REPRODUCIBILITY

协议：[T021_revision_v2.md](../protocols/T021_revision_v2.md)。完整原来源与3473条trace摘要绑定在`revision_v2/source_manifest.json`；终答规则冻结在`revision_v2/freeze.json`，独立核验见`audit.json`、`costs.json`、`report_inputs.json`。

```bash
TASK_PY=/home/yzx/doct/artifacts/envs/mpdoc/bin/python
python3 -B -m unittest src.t021_revision.test_response -v
"$TASK_PY" -m src.t021_revision.reextract prepare
"$TASK_PY" -m src.t021_revision.reextract extract
"$TASK_PY" -m src.t021_revision.score_revision prepare
"$TASK_PY" -m src.t021_revision.score_revision score --workers 12
"$TASK_PY" -m src.t021_revision.score_revision analyze
"$TASK_PY" -m src.t021_revision.audit_revision
"$TASK_PY" -m src.t021_revision.inventory
"$TASK_PY" -m src.t021_revision.audit_query_propagation
"$TASK_PY" -m src.t021_revision.pilot verify
"$TASK_PY" -m src.t021_revision.grade_pilot prepare
# 首次需运行pilot/grading/plan.json中绑定的frozen_judge_command；已完成则不会重复调用。
"$TASK_PY" -m src.t021_revision.grade_pilot finish
```

`score`仅首次为变化答案发新请求，已有有效或完整已落盘响应会精确复用；其他重抽/统计命令均为CPU核查。小试新raw与大载荷在`/home/yzx/doct/artifacts/T021_revision/pilot_v1/`，仓库保留固定载荷/物理请求hash与路径。
