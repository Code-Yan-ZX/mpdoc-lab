"""Mechanical paired analysis; unknown labels never become zeros."""
from __future__ import annotations
import json
import random
from collections import Counter
from .common import ART,OUT,ROOT,save,rows,load_plan,digest


def interval(deltas,seed):
    if not deltas:return None
    rng=random.Random(seed)
    draws=sorted(sum(rng.choices(deltas,k=len(deltas)))/len(deltas)*100 for _ in range(10000))
    return [draws[249],draws[9749]]


def analyze():
    plan,ph=load_plan(private=True)
    public=rows(plan['public_cases_path'])
    by_case={}
    for case in public:
        if case['sample_id'] in by_case: raise ValueError('Duplicate public sample identity')
        by_case[case['sample_id']]=case
    cases=[c for c in public if c['split']=='formal']
    ids={c['sample_id'] for c in cases}
    truth={}
    for item in rows(plan['truth_path']):
        if item['sample_id'] in truth: raise ValueError('Duplicate private sample identity')
        truth[item['sample_id']]=item
    all_results={}
    for result in rows(OUT/'results.jsonl'):
        key=(result['sample_id'],result['arm'])
        if key in all_results: raise ValueError('Duplicate generation key: '+str(key))
        case=by_case.get(result['sample_id'])
        if case is None or result['arm'] not in plan['arms']:
            raise ValueError('Generation outside frozen case/arm identities')
        if (result.get('plan_sha256')!=ph or result.get('case_sha256')!=digest(case)
                or result.get('pdf_sha256')!=case['pdf_sha256'] or result.get('split')!=case['split']):
            raise ValueError('Generation source binding mismatch: '+str(key))
        all_results[key]=result
    all_labels={}
    for label in rows(OUT/'judgments.jsonl'):
        key=(label['sample_id'],label['arm'])
        if key in all_labels: raise ValueError('Duplicate judgment key: '+str(key))
        result=all_results.get(key)
        if result is None: raise ValueError('Judgment has no bound generation: '+str(key))
        if (label.get('plan_sha256')!=ph or label.get('generation_sha256')!=digest(result)
                or label.get('pdf_sha256')!=result['pdf_sha256'] or label.get('split')!=result['split']):
            raise ValueError('Judgment source binding mismatch: '+str(key))
        all_labels[key]=label
    results={k:v for k,v in all_results.items() if v['split']=='formal'}
    labels={k:v for k,v in all_labels.items() if v['split']=='formal'}
    def settled_label(key):
        label=labels.get(key)
        result=results.get(key)
        return (isinstance(label,dict) and isinstance(result,dict)
                and type(label.get('score')) is int and label['score'] in (0,1)
                and label.get('unresolved_judge') is False and result.get('outcome_known') is True)
    summary=dict(experiment='T061',plan_sha256=ph,n=len(ids),expected_results=len(ids)*len(plan['arms']),
        observed_results=len(results),observed_labels=len(labels),arms={},pairs=[],historic_exposure=True,
        limits=['exploratory 24-PDF pilot; no official-method or SOTA claim',
                'prompt JSON rather than prior vLLM grammar-constrained output',
                '10 simultaneous hypotheses; report all without selecting the best as confirmed',
                'baseline adapters have different call counts; use matched intervention controls for attribution'])
    if plan.get('diagnostic_parent_closeout_path'):
        from pathlib import Path
        summary['prior_technical_attempts']=json.loads(Path(plan['diagnostic_parent_closeout_path']).read_text())
    case_strata={}
    for c in cases:
        t=truth[c['sample_id']]['input']
        case_strata[c['sample_id']]=[c['question_group'],'unanswerable' if t.get('answer')=='Not answerable' else 'answerable',
            'multi' if len(t.get('evidence_pages',[]))>1 else 'single_or_no_annotation']
    for arm in plan['arms']:
        generated=[results[(s,arm)] for s in ids if (s,arm) in results]
        settled={s:labels[(s,arm)]['score'] for s in ids if settled_label((s,arm))}
        calls=[call for r in generated for call in r.get('logical_calls',[])]
        counts=dict(n=len(ids),generated=len(generated),settled=len(settled),correct=sum(settled.values()),
            accuracy=sum(settled.values())/len(ids) if len(settled)==len(ids) else None,
            known_failure=sum(r.get('known_execution_failure',False) for r in generated),
            generation_unknown=sum(not r.get('outcome_known',True) for r in generated),
            ungenerated=len(ids)-len(generated),logical_calls=len(calls),
            page_exposures=sum(len(c.get('images') or []) for c in calls),
            input_tokens=sum((c.get('usage') or {}).get('prompt_tokens',0) for c in calls),
            output_tokens=sum((c.get('usage') or {}).get('completion_tokens',0) for c in calls),
            unknown_usage=sum(not c.get('usage_valid') for c in calls),
            activated=sum(bool(r.get('mechanism',{}).get('activated',r.get('mechanism',{}).get('intervention_active'))) for r in generated),strata={})
        for stratum in sorted({v for vals in case_strata.values() for v in vals}):
            members=[s for s in ids if stratum in case_strata[s]]
            counts['strata'][stratum]=dict(n=len(members),settled=sum(s in settled for s in members),
                correct=sum(settled.get(s,0) for s in members))
        summary['arms'][arm]=counts
    for a,b in plan['pairs']:
        complete=all(settled_label((s,a)) and settled_label((s,b)) for s in ids)
        entry=dict(intervention=a,control=b,complete=complete,n=len(ids))
        if complete:
            deltas=[labels[(s,a)]['score']-labels[(s,b)]['score'] for s in sorted(ids)]
            entry.update(wins=deltas.count(1),losses=deltas.count(-1),net=sum(deltas),
                delta_pp=100*sum(deltas)/len(ids),pdf_paired_ci95=interval(deltas,plan['seed']))
        summary['pairs'].append(entry)
    events=rows(OUT/'generation_requests.jsonl')
    starts={e['request_id']:e for e in events if e['event']=='start'}
    ends={e['request_id']:e for e in events if e['event']=='end'}
    summary['physical_generation']=dict(starts=len(starts),ends=len(ends),
        unknown=sum(e.get('outcome')=='unknown' for e in ends.values())+len(set(starts)-set(ends)),
        http_status=dict(Counter(str(e.get('status_code')) for e in ends.values())))
    summary['complete']=len(results)==summary['expected_results'] and all(v['settled']==len(ids) for v in summary['arms'].values())
    save(OUT/'summary.json',summary)
    lines=['# T061：十个继承式创新原型的受控开发小试','',
        '已实现十项候选，每项保留匹配对照。五条基线是本地预算适配；DocAtlas官方harness未执行，DocPilot未使用课程训练策略，不能把本表称为完整官方复现或SOTA。',
        '',f"固定正式集 {len(ids)} 个不同PDF；生成 {len(results)}/{summary['expected_results']}；标签 {len(labels)}/{summary['expected_results']}。",
        '未结算的裁判项不填0、不报告部分准确率。已知执行失败按原合同记0。','',
        '| 条件 | 已生成 | 已结算 | 正确 | 准确率 | 已知失败 | 逻辑调用 |',
        '|---|---:|---:|---:|---:|---:|---:|']
    for arm,v in summary['arms'].items():
        score=f"{100*v['accuracy']:.2f}%" if v['accuracy'] is not None else '未结算'
        lines.append(f"| {arm} | {v['generated']} | {v['settled']} | {v['correct'] if v['settled']==len(ids) else '—'} | {score} | {v['known_failure']} | {v['logical_calls']} |")
    lines.extend(['','| 创新对照 | 救回 | 损失 | 净差 | 95%配对区间(pp) |','|---|---:|---:|---:|---|'])
    for p in summary['pairs']:
        lines.append(f"| {p['intervention']} − {p['control']} | {p.get('wins','—')} | {p.get('losses','—')} | {p.get('net','—')} | {p.get('pdf_paired_ci95','未结算')} |")
    lines.extend(['','## 复现与局限','',
        '统一入口：`bash scripts/t061_launch.sh`；分析：`python -m src.t061.analyze`。协议见 `research/protocols/T061_ten_ideas.md`，冻结输入和代码见 `research/results/T061/plan.json`，完整逐题结果与请求账本保留。',
        '', '所有样本均为已历史曝光的MMLongBench开发数据。没有以旧正确性选题；十项探索同时报告，未进行外部确认。',
        '机器迁移使原Python环境与评测凭据缺失；本批使用新建隔离环境与Transformers SDPA，和旧vLLM性能/格式有差异。',
        '原T060因按48GB卡等待实际24GB资源而到期，无GPU QA/训练；本轮不覆盖或重命名其结果。',
        'T061首版本9次HTTP400、0正式结果，两个服务均释放；R2仅修复多模态消息格式/HTTP错误分类及启动代理，算法/提示/成员不变。首版本成本和原wire保留，见results/T061/diagnostic_closeout.json；本表R2结果位于results/T061_r2。',
        '程序引用匹配只证明字面出现，不能证明语义、完整枚举或条件适用。计数和计算的错误会按原裁判保留。'])
    (ROOT/'research/reports/T061_report.md').write_text('\n'.join(lines)+'\n')
    print(json.dumps(dict(complete=summary['complete'],results=len(results),labels=len(labels))))


if __name__=='__main__':analyze()
