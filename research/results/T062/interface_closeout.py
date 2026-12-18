"""CPU-only closeout of the preregistered interface stop; no network or GPU."""
from collections import Counter
import json
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[3]))

from src.t062.analyze import cost
from src.t062.common import ART, OUT, PLAN, ROOT, load_plan, rows, save, sha


def closeout():
    plan,ph=load_plan(private=True)
    results=rows(OUT/'results.jsonl');labels=rows(OUT/'judgments.jsonl')
    gate=json.loads((OUT/'smoke_gate.json').read_text())
    workflow=json.loads((OUT/'workflow_state.json').read_text())
    release=json.loads((ART/'services/reader/server_released.json').read_text())
    if gate['pass'] or any(r['split']!='smoke' for r in results):
        raise ValueError('This closeout is exclusively for a stopped interface')
    if len(results)!=6 or len(labels)!=6 or any(l.get('unresolved_judge') or type(l.get('score')) is not int for l in labels):
        raise ValueError('All six actually executed interface outputs must be settled')
    events=rows(OUT/'generation_requests.jsonl')
    starts={e['request_id']:e for e in events if e['event']=='start'}
    ends={e['request_id']:e for e in events if e['event']=='end'}
    if set(starts)!=set(ends) or any(e['outcome']!='received' for e in ends.values()):
        raise ValueError('Physical generation unsettled')
    valid_usage=all(isinstance(e.get('usage'),dict) and
        all(type(e['usage'].get(k)) is int and e['usage'][k]>=0 for k in ('prompt_tokens','completion_tokens','total_tokens')) and
        e['usage']['total_tokens']==e['usage']['prompt_tokens']+e['usage']['completion_tokens'] for e in ends.values())
    stats=dict(experiment='T062',plan_sha256=ph,status='STOPPED_AT_INTERFACE',
        executed_outputs_settled=True,effectiveness='NOT_EVALUATED',formal_cases_executed=0,formal_cases_planned=16,
        smoke_cases=2,generated_results=len(results),settled_labels=len(labels),known_execution_failures=0,
        physical_generation=len(starts),physical_received=len(ends),physical_unknown=0,
        physical_judge_requests=sum(e['event']=='start' for e in rows(OUT/'judge_requests.jsonl')),
        usage_valid=valid_usage,physical_usage={k:sum(e['usage'][k] for e in ends.values()) if valid_usage else None
          for k in ('prompt_tokens','completion_tokens','total_tokens')},
        owner_seconds=release['elapsed_seconds'],workflow_seconds=workflow['finished_unix']-workflow['started_unix'],
        request_seconds_sum=sum(e['seconds'] for e in ends.values()),
        release_verified=release['plan_sha256']==ph and release['released'] is True,
        gate=gate,arms={},comparisons_evaluated=False)
    for arm in plan['arms']:
        records=[r for r in results if r['arm']==arm]
        stats['arms'][arm]=dict(interface_correct=sum(l['score'] for l in labels if l['arm']==arm),
            interface_n=2,valid=sum(r['valid'] for r in records),early_merge=sum(r['mechanism']['early_merge'] for r in records),
            accepted_records=sum(len(r['mechanism']['observations']) for r in records),cost=cost(records))
    lookup={(r['sample_id'],r['arm']):r for r in results}
    stats['dynamic_static_same_page_trajectory']=all(
        lookup[(sid,'dynamic')]['mechanism']['read_pages']==lookup[(sid,'static')]['mechanism']['read_pages']
        for sid in {r['sample_id'] for r in results})
    stats['observation_statuses']=dict(Counter(
        o.get('status') for r in results for h in r['mechanism']['history']
        for o in h['parsed'].get('observations',[]) if isinstance(o,dict)))
    save(OUT/'interface_summary.json',stats)
    print(json.dumps(stats,ensure_ascii=False))
    return stats


if __name__=='__main__':closeout()
