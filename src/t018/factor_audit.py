"""Audit every physical generation and its single-factor input before claims."""
import base64
import copy
import hashlib
import json
from pathlib import Path

from src.t018.study import ROOT,OUT,read,write,sha
from src.t018.cohort import cohort_for
from modules.step03_target_page_qa import postprocess_answer


def main():
    frozen={(r['factor'],r['sample_id'],r['arm']):r for r in read(OUT/'ablation/frozen_payloads.jsonl')}
    events=read(OUT/'generation_requests.jsonl') if (OUT/'generation_requests.jsonl').exists() else []
    starts={r['request_id']:r for r in events if r['event']=='request_start'}
    ends={r['request_id']:r for r in events if r['event']=='request_end'}
    assert len(starts)==sum(r['event']=='request_start' for r in events)<=400
    assert len(ends)==sum(r['event']=='request_end' for r in events)
    assert set(starts)==set(ends)
    assert set(starts)==set(range(1,len(starts)+1))
    for rid,r in starts.items():
        payload=copy.deepcopy(r['payload'])
        assets={a['sha256']:a for a in r['assets']}
        if not r['label'].startswith('capacity'):
            name,sid,arm=r['label'].split(':')
            expected=copy.deepcopy(frozen[name.replace('_rep',''),sid,arm]['payload'])
            if name.endswith('_rep'):expected['seed']+=10000
            assert expected==payload
        for m in payload['messages']:
            if not isinstance(m['content'],list):continue
            for part in m['content']:
                if part.get('type')=='image_url':
                    digest=part['image_url']['url'].removeprefix('sha256:')
                    asset=assets[digest];assert sha(asset['path'])==digest
                    part['image_url']['url']='data:image/png;base64,'+base64.b64encode(Path(asset['path']).read_bytes()).decode()
        assert hashlib.sha256(json.dumps(payload,sort_keys=True,ensure_ascii=False).encode()).hexdigest()==r['payload_sha256']
        assert r['sdk_max_retries']==0
    arm_stats={};rows_checked=0
    for p in sorted((OUT/'ablation').glob('*_generated.jsonl')):
        name=p.name.removesuffix('_generated.jsonl');factor=name.replace('_rep','')
        cohort=cohort_for(factor,name.endswith('_rep'));allowed={r['sample_id']:r for r in cohort}
        generated=read(p);index={(r['sample_id'],r['arm']):r for r in generated}
        assert len(index)==len(generated)
        for r in generated:
            assert r['input']==allowed[r['sample_id']]['input']
            label=f'{name}:{r["sample_id"]}:{r["arm"]}'
            reqs=[s for s in starts.values() if s['label']==label]
            responses=[ends[s['request_id']] for s in reqs if ends[s['request_id']]['success']]
            if responses:
                first=responses[0]['response']
                assert r['raw_qa_response']==first['choices'][0]['message']['content']
                answer,kind=postprocess_answer(r['raw_qa_response']) if r['raw_qa_response'] else (None,'no_response')
                assert json.loads(json.dumps(answer))==r['final_answer'] and kind==r['response_type']
            else:assert r['error']
            rows_checked+=1
        for arm in ('old','new'):
            vals=[r for r in generated if r['arm']==arm]
            successful=[e for e in ends.values() if e['success'] and e['label'].startswith(name+':') and e['label'].endswith(':'+arm)]
            arm_stats[name+'_'+arm]=dict(rows=len(vals),expected_rows=len(cohort),
                completed=len(vals)==len(cohort),source_failures=sum(bool(r['error']) for r in vals),
                physical_success_requests=len(successful),length=sum(
                    e['response']['choices'][0]['finish_reason']=='length' for e in successful),
                input_tokens=sum((e['response'].get('usage') or {}).get('prompt_tokens',0) for e in successful),
                output_tokens=sum((e['response'].get('usage') or {}).get('completion_tokens',0) for e in successful),
                finish_reasons=[e['response']['choices'][0]['finish_reason'] for e in successful])
    write(OUT/'ablation/physical_audit.json',dict(passed=True,physical_generation_requests=len(starts),
        physical_failed_requests=sum(not e['success'] and not e.get('client_terminated_by_executor') for e in ends.values()),
        physical_requests_cancelled_for_budget_forecast=sum(bool(e.get('client_terminated_by_executor')) for e in ends.values()),
        generated_rows_checked=rows_checked,
        arm_stats=arm_stats,all_actual_payloads_match_prefrozen_inputs=True,all_qa_outputs_original_postprocessor=True,
        no_untracked_sdk_retries=True,all_original_png_hashes_match=True))
    print(json.dumps(read(OUT/'ablation/physical_audit.json'),ensure_ascii=False,indent=2))


if __name__=='__main__':main()
