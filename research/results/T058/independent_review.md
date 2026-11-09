# T058 独立复核

日期：2026-11-09。结论：**PASS_DESCRIPTIVE_REPLAY_WITH_SCOPE_LIMITS**。本轮只做标准库 CPU 重计和静态代码检查，0 模型、0 裁判、0 训练、0 GPU。未修改其他交付或既有标签。完整输入 SHA/bytes 与检查项见 independent_review.json。

## 独立重计结果

没有调用 t058_complementarity 的统计函数，直接读取 T045/T046/T049/T051 原 judgments；全量组直接读取 T029 最终审计版 per_case_contributions.csv 与 T053 原 judgments。

| 范围 | 独立复核 | 解释 |
|---|---|---|
| 160 正式题 | A90、C86、C2 92、DocLens112、DocPilot54、E70、F73、普通融合103、条件融合108 | 既有方法输出的 standing 正确数 |
| DocLens+A+C2 | 125/160 | 知道旧标签后逐题取优的候选联合；不是实际方法成绩 |
| 九法联合 | 134/160 | 同上；剩余26题没有一个现存输出被原标签判对 |
| 1091题 | T029 661、fixed10 671、ViSAR591 | 跨配置既有输出，不能归因于单一检索机制 |
| T029+fixed10 / 三法联合 | 779 / 811，各/1091 | hindsight union，未运行路由或融合 |
| ViSAR相对另两者联合独有 | 32题 | 有待源审的差异线索，不是32个可信机制修复 |
| T057 24正式题 | A13/B9/L18；B+L联合18、A+L联合19 | 额外的A标签优势仅0381，已有源文/参考冲突 |

DocLens 已知执行失败才切换成功备用的历史重放也一致：备用 C2 得114/160，F或任一T051融合得116/160。这允许继承**实际选中且字节未改变的旧终答**的原标签；没有产生新的科学输出。切换条件不读正确性，但整套规则在看过开发结果后提出，且备用方法本身有计算成本，必须同时披露。它不是冻结协议下的新实验或已证实泛化。

## 身份、契约及输入边界

- 九方法正式160题ID一致，无重复、无 unresolved 标签；已知执行失败均记0。逐条核对原标签的预测、分数、执行状态及记录PDF SHA与T058联合表相同。
- 九方法记录的 judge model、evaluator SHA、temperature、max_tokens、add_notanswerable 完全一致：gpt-6-luna、f1e11bc772ae031dbdef20325904b2442527747671d247dd9b532e909cd7ce21、0、512、true。相同契约并不消除语义相近终答判分不一致或参考答案错误。
- 额外比对 T045 原始 cases 与 T046/T048/T047 公开投影：全166题（含6接口）的 question、doc_id、PDF SHA和split一致。只导出身份结论，没有导出原参考答案。
- 1091题独立比对T029输出和T053公开输入的 question/doc_id，并检查T029资源manifest记录PDF SHA等于T053记录及T058联合表。使用T029最终CSV，未误用中断的旧判分流。
- input_manifest 中列出的已读文件 bytes/SHA、两份脚本的SHA及root索引的来源文件SHA全部匹配。没有重读原PDF/图像/wire；复用已有完成审计，不将元数据检查升级成新的全字节审计。

这些检查足以支持“相同问题/文档的既有输出互补性”描述。它们不支持等计算量因果结论、全量SOTA、独立确认或自动组合有效性。

## root失败索引

全部160行状态从原DocLens标签独立重建：112 standing正确、40正常终答standing错误、8已知执行失败；48错例中22题其他方法至少一个旧输出正确，其中13题A或C2正确，和交付一致。旧源审记录覆盖48错例中的18题，原引用文件SHA匹配。

初版索引正确保留“旧源审存在不等于根因已认证”。不同实验/对照的旧观察不能自动解释本次DocLens输入。最终版本另补T058历史运行局部诊断引用；下面的追加复核确认48条齐全，仍不能把目录/索引覆盖率当科学机制覆盖率。

## 主报告与最终索引追加复核

主报告 T058_report.md、followup_design.json 和最终版root索引的文字/元数据检查通过，状态 PASS_SCIENTIFIC_SCOPE_AND_NUMBERS。

- 5份新诊断文件共48条互不重复的历史病例，ID恰好等于全部48个DocLens standing错例；其中historical18明确为“新读B轨迹＋有边界的旧源事实”，没有伪称新看全部图片。最终索引中的48条引用及所列文件SHA一致。
- 125/134/779/811明确是hindsight候选联合；114的执行失败回退仍明确为事后旧输出重放。没有转写成组合算法新成绩。
- 主报告明确48例覆盖是历史轨迹和局部来源诊断，非48份全文标注或因果修复认证；原图被提供不等于模型内部正确使用，也不保证补图必修复。
- 第三方VectifyAI V2精确匹配14例，其中11例原DocLens为0，与导出元数据一致。报告明言它不是原作者官方勘误、不能据匹配认定模型答案正确、不改旧分数。
- 历史0495核对为T048 B运行，6有4票、5有3票、4有1票，最终5。与T057同题新运行分别保留，未将新运行候选数量代入旧病例。本文未给候选新增判分。
- TAR和数据库完整性归因有一手来源，并保留小PDF、自动读图误差、Chao超过100文档才触发及非无条件遗漏上界等限制。VideoHV式假设验证明确归为已有先例。
- 后续设计明确design_only、未冻结样本/阈值/预算、未启动生成或训练，不冒充已实施协议。

追加复核绑定的最终root索引脚本SHA见independent_review.json的final_script_sha256。本次更新保存了初版被替代的3项文件回执，防止把先前快照与最终版混同；没有重做已通过的全量互补重计或任何wire/PDF冷盘审计。

仅有非阻塞文字建议：源审表中的“候选4/8”“候选4/5”“候选5/7”表示候选编号，宜写成“第4和第8个候选”等，避免被当成票数比例。0426实际是2个候选提熊，另6个未提；0495的投票数如上。

## 无API副作用检查及非阻塞建议

静态读完两脚本：只有csv/hashlib/itertools/json/collections/pathlib标准库导入；没有模型、evaluator、网络客户端或动态eval/exec/import。工作函数由main guard调用，写入范围是T058结果目录。此次独审没有import或执行两份生成脚本，避免覆盖并行交付。

observable_execution_fallback_replays 的 selected_without_labels 字段仅能理解为“逐题切换谓词不使用标签”；不能理解为“规则发现/选择未查看标签”。README和summary limits已经披露posthoc，因此不是阻断问题。正文引用时保留“历史重放”即可。

## 核心数值的最小独立重算

以下只打印既有标签计数，不写文件、不调用模型：

```python
import csv, json
from pathlib import Path
root = Path('/home/yzx/doct/mpdoc-lab')
def rows(p):
    return [json.loads(x) for x in (root/p).read_text().splitlines() if x]
specs = [(a,'T045') for a in ('A_sd','C_hybrid','E_plain','F_context')]
specs += [('C2_zero_bm25_fallback','T046')]
specs += [(a,'T049') for a in ('B_doclens','D_docpilot')]
specs += [(a,'T051') for a in ('B_plain_arbitration','C_condition_arbitration')]
cache = {t: rows(f'research/results/{t}/judgments.jsonl') for _,t in specs}
m = {a: {x['sample_id']: x['score'] for x in cache[t]
         if x['arm']==a and x['split']=='formal'} for a,t in specs}
ids = set(next(iter(m.values())))
assert len(ids)==160 and all(set(v)==ids for v in m.values())
print('160 counts', {a:sum(v.values()) for a,v in m.items()})
print('B+A+C2 union',sum(any(m[a][s] for a in
      ('B_doclens','A_sd','C2_zero_bm25_fallback')) for s in ids))
print('nine union',sum(any(v[s] for v in m.values()) for s in ids))
with (root/'research/results/T029_r2/judging_final/per_case_contributions.csv').open() as f:
    old = {x['sample_id']:int(float(x['score:s1c0p0'])) for x in csv.DictReader(f)}
j = rows('research/results/T053/judgments.jsonl')
new = {a:{x['sample_id']:x['score'] for x in j if x['arm']==a}
       for a in ('fixed10','visar10')}
assert len(old)==1091 and all(set(v)==set(old) for v in new.values())
print('old+fixed union',sum(old[s] or new['fixed10'][s] for s in old))
print('three union',sum(old[s] or new['fixed10'][s] or new['visar10'][s] for s in old))
```

独审还全量检查了PDF/问题身份、输出标签绑定、各输入SHA、T057正式组和索引状态；上面仅是便于手工复算核心联合数的短程序，没有替代完整检查范围。
