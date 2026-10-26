# T042 repair Report — SLEUTH 启发融合已完成生成，裁判连接中断

- Status: **PARTIAL — INCOMPLETE_JUDGING_NO_EFFECT_ESTIMATE**
- Commit of code used: `8f25486e22d388713e44e83164afb09a8074d894`（`launch.json`）；冻结文件以 plan/freeze 的 SHA256 为准。
- Plan SHA256: `35dfd0d8bb2a2cfb490098726cb298815dfedd82bc38a81652f49e84b3a18e68`
- GPUs used / wall time: GPU 0，新会话 **5535.533862941898 秒**；加原版 **5853.19642984774 秒**，合计 **11388.730292789638 秒**（约 3.164 小时），低于共同 14400 秒上限；自有服务已释放。

## SUMMARY

独立修复小试的 2 个 interface + 16 个 formal、共 18 个物理 PDF 已全部生成 A/B/C 三臂：54 条结果、204 次真实生成调用，全部 HTTP 200，0 未结清生成、0 HTTP 500。所有三臂从头生成，不复用原 T042 答案。新服务关闭多模态缓存，原版发生缓存错误的路径本次未再报错。

standing gpt-6-luna 判分第 6 个物理请求遇到 `APIConnectionError`，没有 HTTP 状态或可确认的返回；按冻结协议停止，不自动重发未知请求。6 个请求均有本地终止记录，其中 5 个返回有效响应、1 个服务端处理结果未知。逻辑标签仅写入 8/54：7 个已结清、1 个未决，另 46 个尚未物化。**不计算部分准确率，不补 0，不更换裁判，不报告 A/B/C 效能、配对胜负或置信区间。**

全量真实 wire 审计通过 4598 项检查，确认 A 原 payload、B/C 图片映射、全部线索保留、筛图、预算、抽取器、原始响应来源和 22 个受保护基线资产一致。该结果证明适配机制实际运行，不证明 VQA 准确率提高，也不证明 SLEUTH 无效。

## RESULTS

技术数值由文末 R1 从 `results.jsonl`、生成/裁判/GPU 账本和 notes 复算；wire 来源由 R2 审核。完整性门的实际拒绝记录见 `analysis_gate_review.json`。

| 技术指标 | 观察值 | 来源 |
|---|---:|---|
| formal / interface 题数 | 16 / 2，均一题一个物理 PDF | `cases.jsonl`、`plan.json` |
| 三臂结果 / 预期结果 | 54 / 54 | `results.jsonl`、`generation_complete.json` |
| 物理生成 start / end / pending | 204 / 204 / 0 | `generation_requests.jsonl` |
| HTTP 200 / 500 | 204 / 0 | 同上 |
| 结构执行 success / failed | 49 / 5 | `results.jsonl`；不是正确性标签 |
| formal A / B / C 执行失败 | 1 / 1 / 3，各臂分母 16 | 同上 |
| interface 执行失败 | 0/6 | 同上；与 formal 分开 |
| C 逐页请求 / 合法结构化结果 | 75 / 73 | `notes/*_C.json`、`final_wire_review.json` |
| C 合法 CR / R / IR 分类 | 27 / 19 / 27 | 同上 |
| C 实际删图 / 保图 | 27 / 48；全部 75 页文字 notes 均进入最终输入 | 同上 |
| 物理裁判 dispatch / 有效响应 / 未知返回 | 6 / 5 / 1 | `judge_requests.jsonl` |
| 已物化逻辑标签 / 结清 / 未决 / 尚未物化 | 8 / 7 / 1 / 46 | `judgments.jsonl`；无部分分数汇总 |
| 原版 + 修复版物理生成请求 | 217 + 204 = 421，低于原 632 上限 | 两运行的生成账本 |
| 原版 / 修复版物理裁判请求 | 0 / 6；未知的一次也计入预算 | 两运行的裁判账本 |

以下成本覆盖全部 18 题，包含 interface、逐页调用和失败终答；不是仅 final 的开销。

| 臂 | 生成调用 | prompt tokens | completion tokens | total tokens | 请求耗时和，秒 | 最终输入图片总数 |
|---|---:|---:|---:|---:|---:|---:|
| A 原底座 QA | 18 | 169072 | 13924 | 182996 | 524.2222384870984 | 75 |
| B 普通逐页笔记 + 全部原图 | 93 | 357013 | 53654 | 410667 | 1950.7014033417217 | 75 |
| C 结构化线索 + 筛图 | 93 | 324616 | 73867 | 398483 | 2635.3064424819313 | 48 |
| 合计 | 204 | 850701 | 141445 | 992146 | 5110.230084310751 | 198 |

B/C 的新增调用数和输出上限一致，但实际 token、耗时和图像量不同，不能称为完全相同实际计算量。C 输入 token 较少、输出 token 较多，且耗时更长；没有完整准确率，不能给准确率—成本收益结论。已返回的 5 次裁判 usage 下界是 prompt **1192**、completion **130**、total **1322**；第 6 次 usage 未知，不能按 0 计算。

## DESIGN AND EVALUATION BOUNDARY

底座保持冻结的 SD + DocMemo 页摘要（T029_r2 `s1c0p0`），这次固定其既有导航输出，只研究 QA 输入的组织方式：

- A：原 QA payload，重新生成。
- B：逐页普通问题相关笔记 + 全部原图。
- C：每页一次调用提取结构化线索并给出 CR/R/IR 分类；仅完整合法、正常结束、页号匹配的 IR 结果删图；全部页的文字线索始终保留，解析问题保守保图。

三臂同 Qwen3.5-9B、原图片及顺序、原 per-case seed、thinking=false、最终输出上限 16384、原抽取器。B/C 每页上限 2048。standing judge 始终为原 `evaluation/evaluate_responses.py` 的 gpt-6-luna、512、temperature 0、add_notanswerable=True；没有用代理主观判分。

主比较 C−B 检验“结构化线索与筛图的组合”能否胜过普通额外阅读；C−A 衡量整套额外过程的净收益。即使未来 C−A 为正而 C−B 不为正，也不能把额外阅读收益称为 SLEUTH 机制收益。该设计尚未拆开结构化与筛图的单独作用。

这借鉴了 [SLEUTH 的线索提取与视觉筛选](https://arxiv.org/html/2511.22850v1#S3.SS3)，将两个逐页角色合并为一次调用，没有复现其完整检索、难度判断和策略路由，不能标为官方或完整复现。组合本身也不构成已经确立的新算法贡献。

## DEVIATIONS

1. 原 T042 的 48 formal 因 vLLM 缓存错误技术中止，未评准确率。原冻结源码、原始请求、失败及成本完整保留，见 `T042_report.md`。
2. 本修复版独立使用原固定哈希排序的前 2 interface + 16 formal。在看过原版执行状态、尚无原版准确率标签后，为剩余资源预算缩小规模；包含已发生异常的题，未按成功与否替换。因此它是内部开发前缀，不是独立未见确认集，也不是原 48 题计划完成。
3. 模型服务的变更为 `--mm-processor-cache-gb .25` → `0`，并增加任意 HTTP 500 保存后立即停止。其余冻结模型、输入、提示、输出上限、seed 和抽取器不变；A/B/C 全部从零重跑，不拼接旧新预测。
4. 生成完成，但第 6 个物理裁判请求连接失败。冻结的“不重发未知请求”规则生效；完整判分与效果分析未完成，不能将该状态写成方法通过或失败。没有为了给出结果而改变评分提示、重判已知答案、人工补标签或移除问题样本。
5. 原四小时累计 GPU 和绝对 deadline 未重置。8 小时窗口从原 plan 冻结的 2026-10-26 17:38:30.674793 +08 起算，到 2026-10-27 01:38:30.674793 +08；冻结前的准备不包含在这 8 小时内，不代表本次全部研究工作墙钟时间。

## ANOMALIES

- `mmlb-0185/C`、`mmlb-0784/B`、`mmlb-0784/C`：最终输出达到 16384，原抽取器记录 `unclosed_analysis_requires_stop`。
- `mmlb-0098/A`、`mmlb-0098/C`：`navigation_only`，固定流程没有额外 QA 轮次。以上 5 次是真实生成失败，按协议未来全分母评测计 0；本报告不生成准确率汇总。
- `mmlb-0207/C` 的页 8、9：结构化返回的页号不匹配，保守保留原图和原始 notes；没有静默改页号或选择性重跑。
- 物理裁判 request_id=6，对应 `mmlb-0185/B`：`APIConnectionError`，本地耗时 0.14758329605683684 秒，HTTP status/response/usage 均缺失；服务端是否处理未知。逻辑行 `unresolved_judge=true`、score=null 保留。其余正在执行的请求按冻结逻辑结清，未新发后续请求。
- 裁判工作流 returncode=1，后续 analysis 没有运行完成；不得把 46 个尚未物化标签称为 46 次裁判调用或 46 个错答。

## OWN ANALYSIS

现有固定评测适于回答“在同底座、输入、解码、抽取和裁判规则下，这个改动是否提高被判正确的概率”。它是可复核的受控比较，但自动裁判可能出错、反复使用开发数据可能过拟合，因此不能等同于每题事实真值或独立泛化验证。真实源认证修复数保持 **not_assessed / null**。

最终应以全分母 QA 准确率为主指标，并列 UNA、可答题、执行失败和实际成本；置信区间与配对胜负用来判断增益的不确定性。UNA 上升而可答题下降可能是拒答倾向变化，不能只报其中一项。裁判异常未知与生成执行失败是不同状态，前者不能直接记 0。

本次能够确认机制运行及来源一致性；**无法确认准确率、主比较、真实修复、SOTA 或融合有效/无效**。下一项应当是恢复同一批固定 54 个答案的完整 standing-judge 评估，并单独记录未知请求的处理策略、额外成本与修订；无需重生成答案、扩大样本或改提示。当前冻结运行不自动恢复、不新增推理/裁判/训练。

若之后获得完整探索信号，再考虑独立确认集与“C 的全部线索 + 全部原图”的附加消融，以区分结构化线索和删图；这些均未执行，不能提前作为研究结论。

## HISTORICAL BASELINE CONTEXT — NOT POOLED WITH THIS PILOT

以下为已有 T029_r2 同一受控本地配置的重数，不是新小试评分，也不是论文表格分数。来源 `research/results/T029_r2/judging_final/per_case_contributions.csv`；快照 `background_baseline_comparison.json`。

| 系统 / CSV 列 | 全部 1091 | UNA 244 | 可答 847 |
|---|---:|---:|---:|
| 当前底座 / `score:s1c0p0` | 661（60.59%） | 129（52.87%） | 532（62.81%） |
| SimpleDoc / `score:s0c0p0` | 621（56.92%） | 125（51.23%） | 496（58.56%） |
| DocMemo / `score:docmemo_native` | 652（59.76%） | 108（44.26%） | 544（64.23%） |

当前底座相对本地 DocMemo：UNA 多对 21，可答题少对 12，总计多对 9；这是点估计，不意味着稳定优势。这些本地受控流程不是作者所有原生迭代预算的完整复现。不能仅因与论文表格有差距就断定论文数据“虚高”。

R3 只读重数命令：

```bash
python3 - <<'PY'
import csv
from pathlib import Path
p = Path('research/results/T029_r2/judging_final/per_case_contributions.csv')
rows = list(csv.DictReader(p.open()))
for field in ('score:s1c0p0', 'score:s0c0p0', 'score:docmemo_native'):
    for group in ('ALL', 'NA', 'answerable'):
        subset = [r for r in rows if group == 'ALL' or (r['group'] == 'NA') == (group == 'NA')]
        print(field, group, sum(int(float(r[field])) for r in subset), len(subset))
PY
```

## REPRODUCTION AND AUDITS

从仓库根目录执行，均不调用模型或裁判：

- R1：`python3 research/results/T042_repair/audits/technical_closeout.py`；复算技术结果及成本，效能字段保持 null。回执为 `independent_statistics_review.json`。
- R2：以下命令核对真实输入输出、解析与冻结来源，仅在内存中替换审计的回执写入函数，避免覆盖原 `final_wire_review.json`；被审实验源码和文件不变。审计脚本按原字节归档。
- 科学解释边界复核：`scientific_interpretation_review.json`；完整性门拒绝复核：`analysis_gate_review.json`。
- 原版失败及 GPU 成本：`research/results/T042/technical_closeout.json`、`research/reports/T042_report.md`。
- 大文件仍在 `/home/yzx/doct/artifacts/T042_repair/`；原版在 `/home/yzx/doct/artifacts/T042/`，不混用。

```bash
/home/yzx/doct/artifacts/envs/mpdoc/bin/python - <<'PY'
import runpy
from src.t042_repair import runner
def report_only(path, value):
    assert path.name == 'final_wire_review.json'
    print('Read-only replay:', value['status'], value['check_count'])
runner.save = report_only
runpy.run_path('research/results/T042_repair/audits/final_wire_audit.py', run_name='__main__')
PY
```

## QUESTIONS

没有新增用户问题。当前唯一未完成项是全部答案的有效 standing-judge 判分；在明确恢复策略前保持技术中止，不将它误写为算法效果结论。
