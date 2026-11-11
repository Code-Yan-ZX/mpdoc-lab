#!/usr/bin/env python3
"""Validate the two interface cases and exact source-image wires before formal QA."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.t059.source import image_inventory, load_case, rows
from src.t059.study import digest, read_spec

OUT = ROOT / 'research/results/T059'


def run():
    p = OUT / 'plan.json'
    raw = p.read_bytes(); ph = hashlib.sha256(raw).hexdigest(); plan = json.loads(raw)
    cases = plan['samples']['interface']
    expected = {(sid, arm) for sid in cases for arm in ('B', 'C', 'D')}
    if len(cases) != 2 or len(set(cases)) != 2:
        raise ValueError('Expected two distinct interface cases')
    raw_results = [x for x in rows(OUT/'results.jsonl') if x['split']=='interface']
    results = {(r['sample_id'],r['arm']): r for r in raw_results}
    if len(raw_results) != 6 or set(results) != expected or any(r['plan_sha256'] != ph for r in raw_results):
        raise ValueError('Interface results incomplete or foreign')
    events = rows(OUT/'generation_requests.jsonl')
    starts = {r['request_id']:r for r in events if r['event']=='start'}
    ends = {r['request_id']:r for r in events if r['event']=='end'}
    if len(events)!=20 or len(starts)!=10 or len(ends)!=10 or starts.keys()!=ends.keys():
        raise ValueError('Interface should have exactly ten settled calls')
    if any(s['plan_sha256']!=ph or ends[k].get('outcome')!='received' or ends[k].get('status_code')!=200
           for k,s in starts.items()):
        raise ValueError('Interface has foreign, failed or unknown calls')
    checks=[]
    for sid in cases:
        source=load_case(sid); pages=source['page_pool']
        for arm in ('B','C','D'):
            r=results[sid,arm]; final=starts[r['final_request_id']]
            if (final['sample_id'],final['arm'],final['stage'])!=(sid,arm,'final'):
                raise ValueError('Final request identity mismatch')
            payload=read_spec(final['request'],True)
            if digest(payload)!=final['payload_sha256']: raise ValueError('Final request changed')
            sent=image_inventory([x for m in payload['messages'] if isinstance(m['content'],list) for x in m['content']])
            selection=r.get('selection')
            if arm=='B':
                expected_images=[image_inventory(x['parts'])[0] for x in pages]
            else:
                if not isinstance(selection,dict) or type(selection.get('page')) is not int or type(selection.get('fallback')) is not bool:
                    raise ValueError('Selection missing')
                matching=[x for x in pages if x['page']==selection['page']]
                if len(matching)!=1: raise ValueError('Selected page not in historical source pool')
                planner=starts[selection['request_id']]
                if (planner['sample_id'],planner['arm'],planner['stage'])!=(sid,arm,'plan'):
                    raise ValueError('Planner request mismatch')
                if digest(read_spec(planner['request'],True))!=planner['payload_sha256']:
                    raise ValueError('Planner request changed')
                expected_images=image_inventory(matching[0]['parts'])
            if sent!=expected_images or final['images']!=sent: raise ValueError('Actual images do not match selected source')
            checks.append(dict(sample_id=sid,arm=arm,status=r['execution_status'],
                               selected_page=selection['page'] if selection else None,
                               fallback=selection['fallback'] if selection else None,
                               image_count=len(sent),image_pixels=sum(x['pixels'] for x in sent),
                               final_request_id=r['final_request_id']))
    ok=sum(x['status']=='success' for x in checks)
    result=dict(experiment='T059',plan_sha256=ph,passed=ok>=5,valid_final=ok,required=5,
                physical_http_received=10,checks=checks,judge_scores_read=False,unix=time.time())
    target=OUT/'interface_gate.json'
    if target.exists(): raise ValueError('Interface gate already exists; preserve original')
    with target.open('x') as f: json.dump(result,f,ensure_ascii=False,sort_keys=True,indent=2); f.write('\n')
    print(json.dumps(result,ensure_ascii=False))
    if not result['passed']: raise SystemExit('Interface format gate failed; formal blocked')


if __name__=='__main__':
    parser=argparse.ArgumentParser(); parser.add_argument('--execute',action='store_true'); args=parser.parse_args()
    if not args.execute: raise SystemExit('Pass --execute to seal the interface gate')
    run()
