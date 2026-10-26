# T042 Report — SLEUTH 融合小试技术中止

- Status: **PARTIAL — TECHNICAL_ABORT**
- Commit of code used: `33b0acd1`（`launch.json`）；最终冻结身份以 `plan.json` 的 59 个源文件 SHA256 为准。
- Plan SHA256: `8f01b6fb88035fe007c2fcec0bd286fd4e6245b71c0bbfd423f69b907be7285d`
- GPUs used / wall time: GPU 0，单次原版服务会话，**5853.19642984774 秒**；原进程组已释放。
- 审计范围：只核对技术字段、错误响应和文件哈希；不读取 GT 语义、不判模型答案对错、不调用模型或裁判。

## SUMMARY

原版 T042 因确认的 vLLM 多模态图片缓存一致性错误停止，保留冻结协议、源码、全部 wire 和原始结果。217 次生成请求均已结清，其中 HTTP 200 为 210 次、HTTP 500 为 7 次；不存在未结清 transport。原计划 150 条三臂结果只写入 56 条，其中执行成功 48 条、执行失败 8 条。这些是执行状态，不是正确性标签。

`mmlb-0022/C/final` 已收到 HTTP 200 并落盘 raw，随后在写入结果前停止；本报告不补抽取或补写该结果。其关联的 5 次逐页和 1 次终答调用全部计费。原版未进入裁判阶段，**0 次 judge；不报告准确率、C−B、C−A 或有效性结论**。

独立核算见 `research/results/T042/technical_closeout.json`，包含逐请求 wire 哈希、缺失/未启动任务清单、usage 下界、GPU 释放回执以及 59 个冻结源文件和 22 个受保护基线文件的现时哈希核对。后续修复版使用独立 `T042_repair` 目录，所有选中题的三臂全新生成，禁止与原版拼接。

## RESULTS

以下均由文末 **R1** 从原始账本复算；详细快照和逐文件核对在 `technical_closeout.json`。

| 技术指标 | 原版 T042 已观察值 | 原始来源 |
|---|---:|---|
| 生成请求 start / end / pending | 217 / 217 / 0 | `generation_requests.jsonl` |
| HTTP 200 / 500 | 210 / 7 | 同上 |
| final / page 请求 | 57 / 160 | 同上 |
| interface / formal 请求 | 12 / 205 | 同上 |
| A / B / C 请求 | 19 / 99 / 99 | 同上 |
| 已知 usage / 未知 usage 请求 | 210 / 7 | 同上；7 次 HTTP 500 均无 usage |
| prompt / completion / total token **已知下界** | 802778 / 144683 / 947461 | 同上；未知 usage 不作 0 |
| 已写结果 / 计划结果 | 56 / 150 | `results.jsonl`、`cases.jsonl`、`plan.json` |
| 执行 success / failed | 48 / 8 | `results.jsonl` 的 `execution_status` |
| interface / formal 结果 | 6 / 50 | 同上 |
| 已结清 final 但未落结果 | 1 | 两账本按 `sample_id/arm/final` 对齐 |
| 尚未启动 final / page | 93 / 322 | `cases.jsonl` 所定义 job 集减去 start 集 |
| 尚未写入结果 | 94：93 条 final 未启动，1 条 raw 已结清 | 同上 |
| GPU 已消耗 / 原上限 / 剩余额度，秒 | 5853.19642984774 / 14400 / 8546.80357015226 | `gpu_sessions.jsonl`、`plan.json` |
| judge 请求 | 0 | 无 judge 账本/完成标记，且 `technical_stop.json` 明确未启动裁判 |
| 冻结源文件 / 受保护基线现时哈希一致 | 59/59；22/22 | `plan.json`、`freeze.json`、`data_baseline_protection.json` |

执行状态的分臂分布为：A 17 success / 2 failed，B 17 / 2，C 14 / 4。18 个样本已经写入全部三臂结果，另 1 个样本写入 A/B；不能把这些执行状态换算成正确率，也不能把未启动结果全部标为失败。

`mmlb-0022/C` 的 6 次已结清调用尚未被 `results.jsonl` 汇总：`page_6`、`page_15`、`page_5`、`page_3`、`page_7`、`final`。其已知 usage 合计 prompt **26757**、completion **2505**、total **29262**；因此全实验费用必须从生成 journal 统计，而不能只加总结果行。该 final 的 raw 位于 `/home/yzx/doct/artifacts/T042/wire/mmlb-0022/C/final/response.bin`，SHA256 为 `e9ee3e064081177ecaf2e4cc4d54bd222e9e5696693498d2fe3c537694ad04f0`；仅确认其 HTTP 200、`finish_reason=stop`、raw 完整落盘，不推定抽取成功或回答正确。

原 plan 冻结 / 8 小时预算起算时间为 **2026-10-26 17:38:30.674793 +08:00**，GPU 服务实际启动为 **17:39:49.955260 +08:00**；原 8 小时绝对 deadline 仍是 **2026-10-27 01:38:30.674793 +08:00**。冻结前已开展准备工作，因此该 8 小时不代表本次聊天全部研究工作的墙钟时间。GPU 结束回执记录 `process_released=true`、`port_still_listening=false`、`remaining_group_members=[]`；结清审计再次检查原进程组无成员、原 runtime PID 不存在。后续其他实验复用同一端口不改变原会话释放事实。请求耗时之和不是 GPU 服务会话耗时，预算采用后者。

## DEVIATIONS

1. 原协议要求 2 个 interface 和 48 个 formal 全部三臂完成后判分。本次因技术混杂提前中止，未完成 150 条结果、未启动任何判分，状态保持 PARTIAL。
2. 原服务实际设置 `--mm-processor-cache-gb .25`；发生缓存一致性故障后停止，没有修改原配置继续跑，也没有补跑失败臂、补写末条 raw 或替换样本。HTTP/抽取失败原始记录全部保留。
3. 后续修复计划为独立 `T042_repair`：原固定排序前 2 interface + 16 formal，54 条三臂结果、最多 204 次生成，缓存设为 0，三臂全部重新生成。这一前缀规模是在已观察原版执行状态、尚无任何准确率标签后，因剩余资源预算确定的**新的内部开发子集**；并非原协议首次冻结时预注册的 18 题确认集。本报告只记录其分离原则，不审计或预告其运行结果。原版已耗 GPU 时间计入共同 4 小时额度，原 8 小时绝对截止时间不延长，不能把新旧预测拼成一个主比较。
4. 本次资源账本的 8 小时从原 plan 冻结起算；此前数据准备、协议及源码工作不计入这一计时窗口，不应将其表述为本次聊天全部研究工作的总墙钟预算。

## ANOMALIES

全部 7 次 HTTP 500 集中在 `mmlb-0147`：A/B/C 的 final，以及 B 的 `page_13`、`page_14`、`page_1`、`page_2`。其中 3 个 final 的 raw 错误明确含 `Expected a cached item for mm_hash=`；4 个单页错误 raw 为通用服务器错误，对应服务日志中的 P0/P1 缓存漂移告警。不能说 7 条 raw 都直接包含缓存断言。技术诊断保存在 `infrastructure_cache_failure_review.json`；服务日志断言行为 887、977、1102，漂移告警行为 978、981、984、987。

8 条执行失败的冻结抽取原因如下；只引用机器已有结构字段，不补人工判断：

| 结果 | 技术原因 |
|---|---|
| `mmlb-0185/C`、`mmlb-0784/B`、`mmlb-0784/C` | `finish_reason=length`；`unclosed_analysis_requires_stop`，3 条 |
| `mmlb-0098/A`、`mmlb-0098/C` | `navigation_only`，2 条 |
| `mmlb-0147/A`、`mmlb-0147/B`、`mmlb-0147/C` | final HTTP 500；`empty_response`，3 条 |

原协议的已知失败计 0 规则没有被撤销；本次未进行准确率汇总。B 的 4 次逐页 HTTP 500 与其 final HTTP 500 属于同一个结果，不能把 7 次 HTTP 500 当作 7 条独立 final 失败。

## OWN ANALYSIS

确认的结论是原服务出现多模态缓存一致性故障，故障受到请求历史和图片工作集影响，会混入三臂对比。已有 vLLM 源码与日志支持“缓存命中快照后发生 LRU 逐出，以及中止后发送端/接收端缓存漂移”的机制解释；没有捕获完整缓存内容和张量工作集，故不能将 `.25 GiB` 宣称为经实验唯一确认的根因，也不能推断所有成功 HTTP 200 的模型内容都已损坏。

这次技术中止不支持 SLEUTH 融合有效、无效或优于普通逐页阅读的研究结论。独立修复版在同一冻结排序前缀上对三臂一致重跑，才能避免选择性替换原失败；其子集规模是在观察技术执行后确定的，仍只能提供内部探索信号。原版仅作为执行和资源账本保留。

## REPRODUCTION

R1：在 `/home/yzx/doct/mpdoc-lab` 运行下列只读 Python；它只访问结构字段和哈希，不调用模型、GPU 或裁判。`analysis_cases.jsonl` 不解析，受保护资产只做字节哈希。

```bash
python3 - <<'PY'
import collections, hashlib, json
from pathlib import Path
p = Path('research/results/T042')
load = lambda n: json.loads((p / n).read_text())
rows = lambda n: [json.loads(s) for s in (p / n).read_text().splitlines()]
sha = lambda q: hashlib.sha256(Path(q).read_bytes()).hexdigest()
count = lambda xs, k: dict(collections.Counter(str(x.get(k)) for x in xs))
plan, frozen = load('plan.json'), load('freeze.json')
events, results, cases = rows('generation_requests.jsonl'), rows('results.jsonl'), rows('cases.jsonl')
starts = {x['job_id']: x for x in events if x['event'] == 'start'}
ends = {x['job_id']: x for x in events if x['event'] == 'end'}
assert len(events) == len(starts) + len(ends) and starts.keys() == ends.keys()
assert frozen['plan_sha256'] == sha(p / 'plan.json')
assert frozen['source_sha256'] == plan['source_sha256']
for job, s in starts.items():
    e = ends[job]
    assert s['request_sha256'] == e['request_sha256'] == sha(s['request_path'])
    assert e['response_sha256'] == sha(e['response_path'])
for file, expected_sha in plan['source_sha256'].items():
    assert sha(file) == expected_sha
protected = load('data_baseline_protection.json')
assert sha(protected['contract_path']) == protected['contract_sha256']
for x in protected['assets']:
    assert sha(x['path']) == x['sha256'] and Path(x['path']).stat().st_size == x['bytes']
expected = {f"{c['sample_id']}/{a}/final" for c in cases for a in plan['arms']}
expected |= {f"{c['sample_id']}/{a}/page_{n}" for c in cases for a in ['B', 'C'] for n in c['pages_for_qa']}
assert len(expected) == plan['max_generation_requests'] and starts.keys() <= expected
rkeys = {(x['sample_id'], x['arm']) for x in results}
unassociated = [x for x in ends.values() if (x['sample_id'], x['arm']) not in rkeys]
known = [x for x in ends.values() if x.get('usage')]
usage = lambda xs: {k: sum(x.get('usage', {}).get(k, 0) for x in xs) for k in ['prompt_tokens', 'completion_tokens', 'total_tokens']}
gpu = rows('gpu_sessions.jsonl')
gpu_end = [x for x in gpu if x['event'] == 'end']
spent = sum(x['seconds'] for x in gpu_end)
assert all(x['process_released'] and not x['port_still_listening'] and not x['remaining_group_members'] for x in gpu_end)
assert not any((p / n).exists() for n in ['generation_complete.json', 'judge_requests.jsonl', 'judgments.jsonl'])
assert load('technical_stop.json')['judging_not_started']
print('requests', len(starts), len(ends), 'status', count(ends.values(), 'status_code'))
print('stage/split/arm', *(count(ends.values(), k) for k in ['stage', 'split', 'arm']))
print('known/unknown usage', len(known), len(ends)-len(known), 'lower bound', usage(known))
print('results', len(results), 'planned', len(cases)*3, 'status', count(results, 'execution_status'))
print('result split', count(results, 'split'), 'per arm', {a: count([x for x in results if x['arm']==a], 'execution_status') for a in plan['arms']})
print('failure reasons', count([x['final_extraction'] for x in results if x['execution_status']=='failed'], 'reason'))
print('unmaterialized jobs', [x['job_id'] for x in unassociated], 'usage', usage(unassociated))
print('unstarted final/page', sum(j.endswith('/final') for j in expected-starts.keys()), sum('/page_' in j for j in expected-starts.keys()))
print('gpu spent/remaining', spent, plan['gpu_limit_seconds']-spent, 'judge', 0)
print('source/baseline hashes verified', len(plan['source_sha256']), len(protected['assets']))
PY
```

## QUESTIONS

无。本次原版已按技术中止结清；修复版研究结果另行报告。
