# T056 — 视觉条件与数值对应关系机制小试

- Status: RUNNING — 输入冻结，准备GPU0/8056；尚无正式QA效果。
- 原Qwen3.5-9B BF16 / standing gpt-6-luna；不训练新模块。
- Plan SHA: `181a2d6aa61f3bd11017cd6cdb98c2b2dad4efd44cc6000fd6a56c992829e067`。

## SUMMARY

按纯问题侧规则固定24正式物理PDF，另2接口。22正式题有源审关系对象、2未知回退；
认证对象不等于题目证据充分。A原页，B同页＋原子节点/坐标，G同节点＋几何边，
C同节点＋源认证边。C为oracle信息诊断，G也使用认证对象/节点，均不能当端到端方法。

## RESULTS

待真实生成、standing判分及逐题结算；当前不报告准确率。

## DEVIATIONS

首QA前发现若干PDF原生文字完全缺失，补充允许完整局部对象的人工原子节点及bbox，
所有B/G/C共享，第二位源审逐图复核；没有按效果换题、补目标答案或改变原图。

第一次CPU容量预检在0451/C超出64k余量而停止，0生成/裁判、未创建plan。
随后统一采用短opaque ID及列式JSON，未删节点/边/页。旧builder和失败事件保存于
artifacts/T056/preparation/build_before_compaction.py、results/T056/preparation_events.jsonl。
最终104请求容量预检通过，最大预估输入60611tokens，加4096输出与512预留低于65536。
实际服务usage将在结算时核对，不把CPU预估当实测费用。

## ANOMALIES

1060仅叙述对象，0733小图文字不清，均未知回退并保留24题分母。
0120虽然由新SHA规则选中，仍是深入曝光的历史病例，不称独立确认。
0151原始幻灯片自身带答案且各臂共享，关系图没有额外添加该答案。
源审开始时间部分缺失/仅记录最后组装区间，完整审阅耗时与代理tokens未知，不能计零。

## REPRODUCTION

输入冻结及CPU检查见results/T056/{selection,input_inventory,capacity_preflight,freeze,plan}.json。
纯CPU测试：

```bash
/home/yzx/doct/artifacts/envs/mpdoc/bin/python -m unittest src.t056.test_runtime src.t056.test_build -v
```

12项检查通过。最终准确率/费用重放命令将随完整结果补充。

## QUESTIONS

无；在授权范围内继续实际小试。
