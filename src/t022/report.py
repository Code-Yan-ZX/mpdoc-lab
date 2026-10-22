"""Render frozen-pilot results and the preregistered decision; no API calls."""
import json
from pathlib import Path
from src.t022.diagnostic import ROOT, sha

OUT=ROOT/'research/results/T022'
PILOT=OUT/'pilot'


def main():
    analysis=json.loads((PILOT/'analysis.json').read_text())
    audit=json.loads((PILOT/'audit.json').read_text())
    facts=json.loads((PILOT/'development_fact_review.json').read_text())
    freeze=json.loads((PILOT/'freeze.json').read_text())
    plan=json.loads((PILOT/'plan.json').read_text())
    assert audit['status']=='passed' and not audit['allow_partial']
    assert analysis['plan_sha256']==facts['plan_sha256']==freeze['plan_sha256']==sha(PILOT/'plan.json')
    result_rows=[json.loads(l) for l in (PILOT/'results.jsonl').read_text().splitlines()]
    conf=analysis['splits']['confirm']
    comparison=conf['primary_fact_first_minus_ordinary']['all']
    assert comparison['complete']
    terminal={arm:sum(r['execution_status']=='success' for r in result_rows
               if r['split']=='confirm' and r['arm']==arm)/24 for arm in ['ordinary','fact_first']}
    gates=dict(confirmation_positive_net=comparison['delta']>0,
        confirmation_exact_mcnemar_p_le_005=comparison['exact_mcnemar_p']<=.05,
        confirmation_NA_not_lower=conf['methods']['fact_first']['groups']['NA']['correct']>=conf['methods']['ordinary']['groups']['NA']['correct'],
        confirmation_original_correct_regressions_not_higher=len(conf['methods']['fact_first']['baseline_correct_regression_ids'])<=len(conf['methods']['ordinary']['baseline_correct_regression_ids']),
        confirmation_each_arm_terminal_rate_ge_095=all(v>=.95 for v in terminal.values()),
        all_six_dev_select_cases_reviewed=facts['summary']['reviewed_case_count']==6,
        at_least_two_B_new_necessary_fact_cases=facts['summary']['B_new_necessary_fact_case_count']>=2)
    decision=dict(version='T022_preregistered_decision_v1',plan_sha256=freeze['plan_sha256'],
        gates=gates,passed=all(gates.values()),failed_gates=[name for name,passed in gates.items() if not passed],
        confirmation_terminal_rates=terminal,
        B_exclusive_new_fact_cases=facts['summary']['B_exclusive_new_necessary_fact_case_ids'],
        no_full_expansion=True,fixed_baselines_rerun=False,
        note='Failure of this bounded configuration to pass confirmation does not prove every fact-first approach ineffective. No correctness decision is supplied by the report generator.')
    (PILOT/'decision.json').write_text(json.dumps(decision,ensure_ascii=False,indent=2)+'\n')
    costs=analysis['costs']
    aggregate={arm:{key:sum(costs['generation'][s][arm][key] for s in ['dev','confirm'])
        for key in ['physical_requests','prompt_tokens','completion_tokens','reading_pages','image_exposures','http_seconds']}
        for arm in ['ordinary','fact_first']}
    rows=[]
    for split,label in [('dev','开发12'),('confirm','确认24')]:
        block=analysis['splits'][split];paired=block['primary_fact_first_minus_ordinary']['all']
        a=block['methods']['ordinary']['groups']['all'];b=block['methods']['fact_first']['groups']['all']
        rows.append(f"| {label} | {a['correct']}/{a['expected_n']} | {b['correct']}/{b['expected_n']} | {paired['wins']}/{paired['losses']} | {paired['exact_mcnemar_p']:.3f} |")
    cost_rows=[]
    for arm,label in [('ordinary','普通补读'),('fact_first','先抽事实')]:
        c=aggregate[arm]
        cost_rows.append(f"| {label} | {c['physical_requests']} | {c['image_exposures']} | {c['prompt_tokens']:,} | {c['completion_tokens']:,} | {c['http_seconds']:.1f} |")
    ci=comparison['document_cluster_bootstrap95']
    text=f'''# T022：来源已核清、72题诊断完成，事实抽取小试未通过确认

日期：2026-10-22。固定T021-v2未重跑、未改成绩。完成来源核查、原72题原文复核，以及唯一方向的12题开发/24题确认配对实验；独立终审通过、72条判分全决、自建GPU2已释放。**本版先抽事实流程尚不能作为成立的创新点，不扩1091。**

## SDP究竟是什么

T021使用本仓库普通legacy agents/controller，55份冻结来源文件与用户公开旧项目固定提交`d4fc96c`在本仓库根提交的内容一致；有逐文件来源证据，仍不知道旧项目最早继承的官方基commit。带plus名称的另一入口未运行。官方SD、legacy SDP的QA核心、两个导航/QA提示和普通controller逐字相同；实际差异主要在候选缓存、agent重试、真正9页cap和静态摘要来源。公开旧项目声明max_iter4，T021实际3条聊天消息，通常2次检索/1次QA；不能移植旧配置的循环修复或成绩声明。详见[来源与资源报告](T022_SDP_provenance.md)。

另核出两份PDF身份异常，关联旧全量19题，原72内只涉及0846。旧成绩和分母均保留，小试在冻结前排除这两份资源；不以这些失败证明找页/阅读瓶颈，也不能把含异常的本地执行结果外推为已验证的标准资源基准。135PDF检查及0846实际9张输入图hash证据均已保存，未替换PDF。

## 72题诊断结论

保持原成员和顺序：27正确对照、15执行失败、8选页、8使用事实、2读事实、2找页、7NA误答、3unknown。每题原文、真实QA页、raw引用和四阶段结论均已补齐；执行失败的次级事实问题单列。阶段失败会重叠，不能相加。它是分层机制样本，不估计全1091错误分布。详见[72题报告](T022_diagnostic72.md)和`diagnostic/reviewed72.jsonl`。

## 唯一方向与公平对照

从原问题第一次候选rank取前3张从未进入原QA的原页，两组使用相同PNG、PDF文本、原导航摘要、seed和模型；A先普通补答，B先抽具体事实，两组再用逐字相同模板合并原QA raw与补读raw。每臂每题2调用、每调用4096输出上限，Qwen3.5-9B原生thinking关闭。策略效果只看B−A；对旧单次基线的变化混合了补读、合并与新输出约束，只作描述。

开发12题中6个漏选案例已看过；确认24题来自24份本轮没看过的PDF，内容hash与原72题零交集，排除T020/T021小试及预留case。按旧成绩分层、要求尚有未读候选，不代表自然1091分布，也不称整个历史开发过的数据集独立held-out。源码、提示、样本与通过条件均先冻结，烟测后未调整。

## 结果

以下正确性全部来自原`gpt-6-luna`及未修改evaluator/原提示/512/temperature0/add_notanswerable；复核者不判准确率。

| 集合 | A普通补读 | B先抽事实 | B相对A胜/负 | 双侧精确McNemar p |
|---|---:|---:|---:|---:|
{chr(10).join(rows)}

确认差值+{100*comparison['delta']:.2f}pp，文档聚类bootstrap95%CI [{100*ci[0]:.2f}, {100*ci[1]:.2f}]pp；p={comparison['exact_mcnemar_p']:.3f}，未通过预设p≤.05确认门。确认可答题A2/18、B3/18，NA为A5/6、B6/6。原正确9题中A退化5题、B退化3题；B仍有明显的正确题损伤。

同一确认集的**旧固定SDP描述性成绩为9/24**（可答6/18、NA3/6），B总分也9/24。新增流程没有提高这批旧结果的总正确数，且从可答正确转向更多NA正确；这不是把旧基线改成7/24，也不是同预算重跑SDP后的比较。

机制门核查覆盖全部6个预定开发漏选案例，不按终答成败挑例：B在4例拿到此前QA缺的必要事实，A也拿到同样4例；B独有新必要事实0例。另2例固定新增页仍缺续页/具体标题。部分B事实页归属错误，得到事实也不等于事实用对。因此可以确认共同补读确实补事实，尚不能确认这个事实抽取接口有稳定独立收益。详见`pilot/development_fact_review.json`。

全部预设门按原协议计算在`pilot/decision.json`：统计门失败，不扩全量；这不证明所有事实优先实现都无效。固定top3不测试自动选页，当前接口也与[SLEUTH原论文§3.3](https://arxiv.org/html/2511.22850v1#S3.SS3)已有结构化clue抽取重叠，不能包装成首次创新。[独立方法审查](T022_method_review.md)列出识别边界与一手工作。

## 实际成本与执行质量

| 两集合合计 | 新生成调用 | 图像暴露 | 输入tokens | 输出tokens | HTTP耗时之和/秒 |
|---|---:|---:|---:|---:|---:|
{chr(10).join(cost_rows)}

两臂相同调用/页数/输出上限，**实际输出和耗时不相等**，B输出约为A的{aggregate['fact_first']['completion_tokens']/aggregate['ordinary']['completion_tokens']:.2f}倍。总144新生成，实际输入749309、输出35400，usage全已知。一个B第一步length按协议原样交给第二步，未补跑；72/72最终终答有效、无生成失败。

72条评分行中14条精确复用旧有效判分（9个不同历史raw判分），其余58条由41个新实际裁判请求覆盖（17个同题同答别名）；0新探针、0未决、0重试。裁判实际输入6814、输出1172，HTTP耗时和1126.518秒。历史生成/判分不再次计费。GPU2/8047仅本任务单会话{audit['summary']['runtime']['occupied_seconds']:.3f}秒（{audit['summary']['runtime']['occupied_seconds']/60:.2f}分钟，含加载），已正常退出；GPU2=17MiB/0%，其他GPU未触碰。HTTP并发耗时之和不当GPU墙钟，也不虚构货币成本。

## 可复算与保留范围

```bash
TASK_PY=/home/yzx/doct/artifacts/envs/mpdoc/bin/python
"$TASK_PY" -m src.t022.diagnostic audit
"$TASK_PY" -m src.t022.grade analyze
"$TASK_PY" -B -m src.t022.audit
"$TASK_PY" -m src.t022.report
```

上述均CPU复核，不新增生成/裁判。`pilot/analysis.json`给出逐层分数、配对病例、bootstrap及实际成本；`audit.json`核18份旧结果/冻结文件、72诊断112条逐字引用、108张新原页图、144请求/容量检查、72次真实raw注入和判分重放。`pilot/freeze.json`的plan摘要为`28492df7…`；原run_freeze仍为`473f7865…`。原PDF/大请求响应保存在`/home/yzx/doct/artifacts/T022/`，仓库保留摘要、路径与逐题小工件。原T021全部输出/评分/源码及其他未提交工作未覆盖。
'''
    report=ROOT/'research/reports/T022_report.md'
    report.write_text(text)
    completion=dict(version='T022_completion_v1',status='completed',provenance_completed=True,
        diagnostic72_completed=True,paired_pilot_completed=True,independent_audit='passed',
        fixed_baselines_rerun=False,old_baseline_files_unchanged=True,
        new_generation_requests=144,new_judge_requests=41,unresolved_scores=0,
        method_confirmation_passed=decision['passed'],no_full_expansion=True,gpu_released=True,
        report=dict(path=str(report),sha256=sha(report)),
        inputs={str(p):sha(p) for p in [PILOT/'analysis.json',PILOT/'audit.json',PILOT/'decision.json',
                    PILOT/'development_fact_review.json',PILOT/'freeze.json']})
    (OUT/'completion.json').write_text(json.dumps(completion,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps(dict(gates=gates,passed=decision['passed'],report=str(report)),ensure_ascii=False,indent=2))


if __name__=='__main__':main()
