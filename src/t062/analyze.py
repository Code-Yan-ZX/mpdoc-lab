"""Offline fixed-cohort metrics, paired bootstrap and actual cost accounting."""
from __future__ import annotations

import csv
import json
from collections import Counter

from .common import OUT, ROOT, digest, load_plan, rows, save


def cost(results):
    calls=[c for r in results for c in r.get('logical_calls',[])]
    summary=dict(logical_calls=len(calls),images=sum(len(c.get('images') or []) for c in calls),
                 pixels=sum(i['pixels'] for c in calls for i in (c.get('images') or [])))
    for field in ('prompt_tokens','completion_tokens','total_tokens'):
        values=[(c.get('usage') or {}).get(field) if c.get('usage_valid') else None for c in calls]
        known=[v for v in values if type(v) is int]
        summary[field]=sum(known) if len(known)==len(values) else None
        summary[field+'_unknown']=len(values)-len(known)
    return summary


def analyze():
    import numpy as np
    plan,ph=load_plan(private=True)
    cases=rows(plan['public_cases_path'])
    formal=[c for c in cases if c['split']=='formal']
    results=rows(OUT/'results.jsonl'); labels=rows(OUT/'judgments.jsonl')
    ri={(r['sample_id'],r['arm']):r for r in results}; li={(r['sample_id'],r['arm']):r for r in labels}
    if len(ri)!=len(results) or len(li)!=len(labels):raise ValueError('Duplicate output identity')
    for key,l in li.items():
        if l['generation_sha256']!=digest(ri[key]):raise ValueError('Label generation identity changed')
    stats=dict(experiment='T062',plan_sha256=ph,formal_n=len(formal),historical_exposure=True,arms={},comparisons={})
    for arm in plan['arms']:
        records=[ri[(c['sample_id'],arm)] for c in formal if (c['sample_id'],arm) in ri]
        graded=[li[(c['sample_id'],arm)] for c in formal if (c['sample_id'],arm) in li]
        complete=len(graded)==len(formal) and all(type(l.get('score')) is int and not l.get('unresolved_judge') for l in graded)
        anchors=sum(r.get('mechanism',{}).get('anchored_relations',0) for r in records)
        reads=sum(1 for r in records for c in r.get('logical_calls',[]) if c['stage']=='shared_read' or '_round' in c['stage'])
        stats['arms'][arm]=dict(generated=len(records),settled=sum(type(l.get('score')) is int for l in graded),
            complete=complete,correct=sum(l['score'] for l in graded) if complete else None,
            failures=sum(r.get('known_execution_failure',False) for r in records),
            unknown=sum(not r.get('outcome_known',True) for r in records),
            early_merge=sum(r.get('mechanism',{}).get('early_merge',False) for r in records),
            merge_eligible=sum(r.get('mechanism',{}).get('merge_eligible',False) for r in records),
            changed_fixed_assignment=sum(any(h.get('target') is not None and
                h['target']['id'] != r['mechanism']['plan']['relations'][(h['round']*2+h['branch']) % len(r['mechanism']['plan']['relations'])]['id']
                for h in r.get('mechanism',{}).get('history',[])) for r in records) if arm=='dynamic' else 0,
            anchored_relations=anchors,page_observation_calls=reads,
            anchored_relations_per_observation_call=anchors/reads if reads else None,
            rejected_anchors=dict(Counter(b['reason'] for r in records for b in r.get('mechanism',{}).get('rejected',[]))),
            cost=cost(records))
    rng=np.random.default_rng(plan['seed'])
    for lhs,rhs in [('dynamic','dedup'),('dynamic','static'),('static','dedup')]:
        comparison=dict(complete=stats['arms'][lhs]['complete'] and stats['arms'][rhs]['complete'])
        if comparison['complete']:
            delta=np.array([li[(c['sample_id'],lhs)]['score']-li[(c['sample_id'],rhs)]['score'] for c in formal])
            boot=delta[rng.integers(0,len(delta),(10000,len(delta)))].mean(axis=1)*100
            comparison.update(wins=int((delta==1).sum()),losses=int((delta==-1).sum()),net=int(delta.sum()),
                delta_pp=float(delta.mean()*100),paired_pdf_bootstrap_95ci_pp=np.quantile(boot,[.025,.975]).tolist())
        stats['comparisons'][lhs+' - '+rhs]=comparison
    events=rows(OUT/'generation_requests.jsonl')
    starts={e['request_id']:e for e in events if e['event']=='start'}
    ends={e['request_id']:e for e in events if e['event']=='end'}
    stats['physical_generation']=dict(requests=len(starts),received=sum(e['outcome']=='received' for e in ends.values()),
        unknown=len(set(starts)-set(ends))+sum(e['outcome']=='unknown' for e in ends.values()),
        seconds=sum(e.get('seconds',0) for e in ends.values()),usage={})
    for field in ('prompt_tokens','completion_tokens','total_tokens'):
        values=[(e.get('usage') or {}).get(field) for e in ends.values()]
        good=[v for v in values if type(v) is int]
        stats['physical_generation']['usage'][field]=sum(good) if len(good)==len(starts) else None
    je=rows(OUT/'judge_requests.jsonl')
    stats['physical_judge_requests']=sum(e['event']=='start' for e in je)
    stats['all_results']=len(results);stats['all_labels']=len(labels)
    all_labels_known=all(l.get('unresolved_judge') is False and type(l.get('score')) is int and l['score'] in (0,1) for l in labels)
    judge_pending={e['request_id'] for e in je if e['event']=='start'}-{e['request_id'] for e in je if e['event']=='end'}
    stats['status']='COMPLETE' if len(results)==len(cases)*3 and len(labels)==len(results) and all_labels_known and not judge_pending and all(a['complete'] for a in stats['arms'].values()) else 'INCOMPLETE'
    save(OUT/'summary.json',stats)
    table=[]
    for case in cases:
        row=dict(sample_id=case['sample_id'],split=case['split'],doc_id=case['doc_id'],question=case['question'])
        for arm in plan['arms']:
            key=case['sample_id'],arm;r=ri.get(key,{})
            row[arm+'_score']=li.get(key,{}).get('score');row[arm+'_answer']=r.get('answer')
            row[arm+'_pages']=r.get('mechanism',{}).get('read_pages')
            row[arm+'_early']=r.get('mechanism',{}).get('early_merge')
        table.append(row)
    with (OUT/'paired.csv').open('w') as f:
        writer=csv.DictWriter(f,fieldnames=list(table[0]));writer.writeheader();writer.writerows(table)
    lines=['# T062 未确认关系驱动互补探索开发小试','',
        '同Qwen3.5-9B与原standing gpt-6-luna；16个不同PDF、历史曝光开发样本。','',
        '| 策略 | 正确/16 | 已知失败 | 提前合并 | 逻辑调用 | 输入token |','|---|---|---|---|---|---|']
    for arm,s in stats['arms'].items():
        lines.append(f"| {arm} | {s['correct'] if s['complete'] else '未结清'}/16 | {s['failures']} | {s['early_merge']} | {s['cost']['logical_calls']} | {s['cost']['prompt_tokens']} |")
    lines+=['','配对结果：']
    for name,c in stats['comparisons'].items():
        lines.append(f"- {name}: {json.dumps(c,ensure_ascii=False)}")
    lines+=['','来源锚点只表示字面引文来自指定物理页，不证明对应关系正确或语义充分。完整机制复核另存source_review.json。',
        '三组共享问题规划、账本、来源检查和最终原页复核；dynamic联合改变关系调度与合并时机。本轮不是完整SimpleDoc端到端对比，未训练、不自动扩1091。',
        '','复算：`python -m src.t062.analyze`。协议、逐题结果、raw wire和成本见research/results/T062及artifacts/T062。']
    (ROOT/'research/reports/T062_report.md').write_text('\n'.join(lines)+'\n')
    print(json.dumps(stats),flush=True)
    return stats


if __name__=='__main__':analyze()
