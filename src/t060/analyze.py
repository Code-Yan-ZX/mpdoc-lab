"""Offline fixed-denominator summaries and paired exploratory comparisons."""
from __future__ import annotations

import json
from collections import Counter, defaultdict

from .common import ART, OUT, ROOT, digest, load_plan, rows, save, sha


def costs(records):
    calls=[call for r in records for call in r.get('logical_calls',[])]
    local=[r for r in records if r['arm'].startswith('i5_')]
    usage_units=[r.get('usage') for r in local] if local else [c.get('usage') for c in calls]
    result={'backend':'local_transformers' if local else 'local_vllm_http',
            'logical_requests':len(local) if local else len(calls),
            'cache_replayed_calls':sum(bool(c.get('cached')) for c in calls)}
    for field in ['prompt_tokens','completion_tokens','total_tokens']:
        values=[u.get(field) if isinstance(u,dict) else None for u in usage_units]
        good=[v for v in values if type(v) is int and v>=0]
        result[field+'_known_subtotal']=sum(good)
        result[field+'_unknown_calls']=len(values)-len(good)
        result[field]=sum(good) if len(values)==len(good) else None
    result['image_instances']=sum(len(c.get('images') or []) for c in calls)
    result['image_pixels_known_subtotal']=sum(i['pixels'] for c in calls for i in c.get('images') or [])
    result['unknown_image_calls']=sum(c.get('images') is None for c in calls)
    # Local transformer inference has a different physical execution unit.
    if local:
        result['local_generate_calls']=len(local)
        result['local_usage_known_subtotal']={f:result[f+'_known_subtotal']
                                            for f in ['prompt_tokens','completion_tokens','total_tokens']}
    return result


def analyze():
    import numpy as np
    plan,ph=load_plan(private=True)
    cases=[c for c in rows(plan['public_cases_path']) if c['split']=='formal']
    results=rows(OUT/'results.jsonl');labels=rows(OUT/'judgments.jsonl')
    ri={(r['sample_id'],r['arm']):r for r in results}
    li={(r['sample_id'],r['arm']):r for r in labels}
    if len(ri)!=len(results) or len(li)!=len(labels):raise ValueError('Duplicate result/label')
    for key,label in li.items():
        if key not in ri or label['generation_sha256']!=digest(ri[key]):
            raise ValueError('Label/input identity mismatch')
    arms=plan['arms']+plan['training_arms']
    summary={'experiment':'T060','plan_sha256':ph,'formal_n':len(cases),'historic_exposure':True,
             'arms':{},'comparisons':{},'question_groups':dict(Counter(c['question_group'] for c in cases)),
             'scientific_scope':'Exploratory development batch; partial/training/synthetic outcomes kept separate.'}
    expected={c['sample_id'] for c in cases}
    for arm in arms:
        generated=[ri[(sid,arm)] for sid in expected if (sid,arm) in ri]
        graded=[li[(sid,arm)] for sid in expected if (sid,arm) in li]
        settled=[r for r in graded if type(r.get('score')) is int and not r.get('unresolved_judge')]
        complete=len(settled)==len(cases)
        mechanism=Counter()
        for row in generated:
            for k,v in row.get('mechanism',{}).items():
                if isinstance(v,bool):mechanism[k]+=int(v)
        summary['arms'][arm]={'expected':len(cases),'generated':len(generated),'settled':len(settled),
             'complete':complete,'correct':sum(r['score'] for r in settled) if complete else None,
             'accuracy':sum(r['score'] for r in settled)/len(cases) if complete else None,
             'valid_answers':sum(r.get('valid',False) for r in generated),
             'known_failures':sum(r.get('known_execution_failure',False) for r in generated),
             'unknown_generation':sum(not r.get('outcome_known',True) for r in generated),
             'errors':dict(Counter(r.get('error',{}).get('type') for r in generated if r.get('error'))),
             'mechanism_true_counts':dict(mechanism),'cost':costs(generated)}
    rng=np.random.default_rng(plan['seed'])
    for lhs,rhs in plan['pairs']:
        name=lhs+' - '+rhs
        if not summary['arms'][lhs]['complete'] or not summary['arms'][rhs]['complete']:
            summary['comparisons'][name]={'complete':False};continue
        delta=np.array([li[(c['sample_id'],lhs)]['score']-li[(c['sample_id'],rhs)]['score'] for c in cases])
        boot=delta[rng.integers(0,len(delta),(10000,len(delta)))].mean(axis=1)*100
        summary['comparisons'][name]={'complete':True,'n':len(delta),'wins':int(sum(delta==1)),
              'losses':int(sum(delta==-1)),'net_correct':int(sum(delta)),
              'delta_pp':float(delta.mean()*100),'paired_pdf_bootstrap_95ci_pp':np.quantile(boot,[.025,.975]).tolist(),
              'exploratory_multiple_comparisons':True}
    starts={e['request_id']:e for e in rows(OUT/'generation_requests.jsonl') if e['event']=='start'}
    ends={e['request_id']:e for e in rows(OUT/'generation_requests.jsonl') if e['event']=='end'}
    physical_usage={}
    for field in ['prompt_tokens','completion_tokens','total_tokens']:
        values=[(e.get('usage') or {}).get(field) if isinstance(e.get('usage'),dict) else None for e in ends.values()]
        good=[v for v in values if type(v) is int and v>=0]
        physical_usage[field+'_known_subtotal']=sum(good)
        physical_usage[field+'_unknown_requests']=len(values)-len(good)+len(set(starts)-set(ends))
        physical_usage[field]=sum(good) if len(good)==len(starts) else None
    summary['physical_generation']={'requests':len(starts),'received':sum(e['outcome']=='received' for e in ends.values()),
             'unknown':len(set(starts)-set(ends))+sum(e['outcome']=='unknown' for e in ends.values()),
             'usage':physical_usage,
             'usage_missing_requests':sum(not isinstance(e.get('usage'),dict) or
                  any(type(e['usage'].get(f)) is not int or e['usage'][f]<0
                      for f in ['prompt_tokens','completion_tokens','total_tokens']) for e in ends.values())}
    judge_events=rows(OUT/'judge_requests.jsonl')
    summary['physical_judge_requests']=sum(e['event']=='start' for e in judge_events)
    synthetic=rows(ART/'vision/synthetic_results.jsonl')
    summary['synthetic']={condition:{'pairs':len([r for r in synthetic if r['condition']==condition]),
         'correct_both':sum(r['correct_both'] for r in synthetic if r['condition']==condition),
         'mapping_consistent':sum(r['mapping_consistent'] for r in synthetic if r['condition']==condition)}
         for condition in ['base','answer','equivariance']}
    summary['all_natural_arms_settled']=all(v['complete'] for v in summary['arms'].values())
    save(OUT/'summary.json',summary)
    lines=['# T060：八方向批量开发实验','',
           '同Qwen3.5-9B；自然题使用原standing gpt-6-luna/add_notanswerable。40个不同PDF为历史曝光的本次开发留出。',
           '各方向独立对照，不合并成一个新算法；预算、训练与合成迁移限制必须结合逐项结果判断。','',
           '| arm | 正确/固定分母 | 有效终答 | 已知失败 | 状态 |','|---|---|---|---|---|']
    for arm,stat in summary['arms'].items():
        score=str(stat['correct'])+'/40' if stat['complete'] else '未结清'
        lines.append(f"| {arm} | {score} | {stat['valid_answers']} | {stat['known_failures']} | {'complete' if stat['complete'] else 'incomplete'} |")
    lines+=['','配对结果、区间、全部成本与机制计数见 results/T060/summary.json；逐题见results.jsonl和judgments.jsonl。',
            '','## 实现限制','',
            '- i2为候选区分启发式，尚未训练校准动作价值；i4权重为模型报告的未校准plausibility。',
            '- i3选择头和i5成对训练采用程序合成数据；合成表现与自然QA分别报告。',
            '- i6无真实来源更正时可为noop；i7相关性校准用不穷尽证据页代理；i8不提供全文完备性证明。',
            '- 页数/图像上限对照记录实际token与像素；不同页面宽高比可能产生不同实际视觉成本。',
            '- 小样本机制不激活或置信区间跨零不等于否定整个研究方向，不自动扩全量。','',
            '## 复现','', '`bash scripts/t060_launch.sh`。代码、plan、原始wire、训练adapter与分阶段运行状态均有独立落盘。']
    (ROOT/'research/reports/T060_report.md').write_text('\n'.join(lines)+'\n')
    print(json.dumps({'summary':str(OUT/'summary.json'),'all_settled':summary['all_natural_arms_settled']}),flush=True)
    return summary


if __name__=='__main__':analyze()
