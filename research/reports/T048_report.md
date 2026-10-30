# T048 Report — 固定模型技术恢复：生成完成，判分中断

- Status: PARTIAL（2026-10-30；正式准确率尚不可计算）
- Commit of frozen recovery implementation: `2ef320c6`; actual launch source: `4cb91573`
- GPU 2; shared service 941311/943126, 105862.708 s total until original deadline release. The service remained running after the grading abort; this idle period is included, not method inference time.

## SUMMARY

T045 因操作者误触入口中断；本次以新进程、相同 BF16 Qwen3.5-9B 权重及原服务参数技术恢复 B/DocLens 与 D/DocPilot，继承所有完成记录，两个原 unknown 精确 payload 一对一补发。两臂各 166 条生成均完成，全量独立生成记录审计通过。正式 standing 判分在第二次新请求收到 HTTP 429 后按冻结规则中止，未对失败响应赋分，不能给出完整 160 题分数或排名。原实验与恢复的中断、未知成本和原 D 输入事前绑定缺口均保留。

## RESULTS

| metric | value | n | source file | command |
|---|---:|---:|---|---|
| B/D complete generation records | 166 / 166 | each | `research/results/T048/arms/*/results.jsonl` | `wc -l research/results/T048/arms/*/results.jsonl` |
| independent generation audit | PASS; 0 errors; 8140 wires | 332 results | `research/results/T048/generation_audit.json` | inspect JSON and verify bound SHA256 |
| physical generation requests | 2950 original + 2283 recovery = 5233 | all splits | `research/results/T048/generation_audit.json` | inspect `original_physical_http_calls`, `new_physical_http_calls` |
| known execution failures | B 8; D 32 | 160 formal per arm | `research/results/T048/arms/*/results.jsonl` | count `split == formal` and `execution_status == failed` |
| formally settled labels | B 44; D 44 | 160 formal per arm | `research/results/T048/judgments.jsonl` | count `split == formal` and `unresolved_judge == false` by arm |
| unresolved label | B mmlb-0992, HTTP 429 | 1 | `research/results/T048/judge_requests.jsonl`, `judgments.jsonl` | inspect request 2 and its matching judgment |

Original unknown requests are retained with unknown usage; the two received replacement responses do not retrospectively supply that usage. Formal B/D recorded prompt token subtotals are 12,987,915 / 18,727,191 and completion subtotals 1,877,505 / 896,297; usage is missing for 5 / 2 calls, so these are not complete totals.

## DEVIATIONS

T048 is a separately frozen continuation after the operator interruption, not the original uninterrupted T045 trial. The original prelaunch DocPilot content JSON coverage gap remains. The deadline expired without all labels; any later grading must be separately documented and cannot be described as completed within the old deadline. `T047` was frozen but never launched before its separate deadline; its original frozen inputs remain preserved. This session resumes after those deadlines.

## ANOMALIES

The T048 judge received an explicit rate-limit HTTP 429 on `B_doclens/mmlb-0992`; the actual wire and unresolved record remain in place, with no retry and no zero. Original known DocLens 256-image limit failures and DocPilot adapter failures remain known execution failures, rather than evidence about an unmodified paper implementation. The independent generation audit establishes record consistency, not answer correctness or evidence faithfulness.

## OWN ANALYSIS

Full generation is recoverable for scoring without another model inference. Any continuation must preserve all old labels and the 429 response, use the same standing evaluator and judge, explicitly account for one technical 429 replacement and all subsequent calls, and evaluate all 160 items per arm before reporting effects. All examples are previously exposed internal development data; no external SOTA claim follows.

## QUESTIONS

None. Grading continuation is being prepared under a new separate record in response to the user's instruction to continue.
