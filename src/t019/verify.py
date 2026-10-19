"""Offline audit of immutable inputs, exact wire archives, score text and budgets."""
import gzip
import hashlib
import json
from collections import Counter
from src.t019.common import *
from src.t019.response import analyze,contract_checks
from src.t019.analyze import budget
from src.t018.study import valid

def main():
    checks={};assert contract_checks();checks['extraction_contract_cases']=len(contract_checks())
    for r in read(OUT/'preexisting_untracked.json'):assert Path(r['path']).exists() and sha(r['path'])==r['sha256']
    checks['preexisting_untracked_preserved']=len(read(OUT/'preexisting_untracked.json'))
    frozen=read(OUT/'experiment_freeze.json')
    for path,h in frozen['file_sha256'].items():assert sha(ROOT/path)==h,path
    checks['frozen_sources_and_inputs']=len(frozen['file_sha256'])
    formal={(r['sample_id'],r['arm']):r for r in read(OUT/'frozen_requests.jsonl')};assert len(formal)==320
    for sid in {r[0] for r in formal}:
        arms=[formal[sid,a] for a in 'ABCD'];common=[]
        for r in arms:
            p=dict(r['payload']);p.pop('max_tokens');p.pop('chat_template_kwargs');common.append(p)
        assert all(p==common[0] for p in common)
        assert arms[0]['thinking']==arms[1]['thinking']==False and arms[2]['thinking']==arms[3]['thinking']==True
        assert arms[0]['budget']==arms[2]['budget']==2048 and arms[1]['budget']==arms[3]['budget']==frozen['large_budget']
    checks['four_arm_unique_differences']=80
    raw={};all_labels={}
    for kind in ['generation','judge']:
        events=read(OUT/f'{kind}_requests.jsonl');starts={r['request_id']:r for r in events if r['event']=='request_start'};ends={r['request_id']:r for r in events if r['event']=='request_end'}
        assert len(starts)==sum(r['event']=='request_start' for r in events)
        assert starts.keys()==ends.keys(),'Request without recorded end'
        for rid,start in starts.items():
            assert sha(start['wire_gzip'])==start['wire_gzip_sha256']
            body=gzip.decompress(Path(start['wire_gzip']).read_bytes());assert hashlib.sha256(body).hexdigest()==start['wire_sha256']
            wire=json.loads(body)
            if kind=='generation':
                from src.t019.io import decode_payload
                assert wire==decode_payload(start['payload'])
                if start['label'].startswith('formal:'):
                    _,sid,arm,*attempt=start['label'].split(':');assert start['payload']==formal[sid,arm]['payload']
                    if ends[rid]['success']:raw[sid,arm]=ends[rid]
            else:
                assert wire==start['payload'];assert wire['model']=='gpt-6-luna' and wire['temperature']==0 and wire['max_tokens']==512
            all_labels[start['label']]=start
        checks[kind+'_audited_requests']=len(starts)
    generated=read(OUT/'generated.jsonl');assert len(generated)==len(raw)==320
    for row in generated:
        source=raw[row['sample_id'],row['arm']];c=source['response']['choices'][0]
        assert row['raw_content']==c['message']['content'] and row['usage']==source['response']['usage']
        obs=analyze(row['raw_content'],row['thinking'],row['finish_reason'])
        for key,val in obs.items():assert row[key]==json.loads(json.dumps(val)),(row['sample_id'],row['arm'],key)
    checks['raw_and_extraction_rows']=320
    for mode in ['original','corrected']:
        rows=read(OUT/f'scores/{mode}.jsonl');assert len(rows)==320
        for row in rows:
            gen=next(r for r in generated if r['sample_id']==row['sample_id'] and r['arm']==row['arm'])
            expected=str((gen['final_answer'] if mode=='original' else gen['corrected_answer']) or '')
            assert row['judge_text']==expected
            source=row.get('reused_from')
            if source:
                p=ROOT/source['path'];assert sha(p)==source['sha256'],source
                s=read(p)[source['row_index']]
                assert valid(s) and s['score']==row['score'] and str(s['predicted_answer'] or '')==expected
                assert s['sample_id']==row['sample_id'] and s['ground_truth']==row['ground_truth']
            else:
                attempts=[s for label,s in all_labels.items() if label.startswith(f'{mode}:{row["sample_id"]}:{row["arm"]}:')]
                assert attempts
                for s in attempts:
                    text=s['payload']['messages'][0]['content']
                    assert f'Predicted Answer: {expected}\nGround Truth Answer: {row["ground_truth"]}\n' in text
        checks[mode+'_score_rows']=len(rows)
        checks[mode+'_unresolved_scores']=sum(not valid(r) for r in rows)
    b=budget();assert b['own_gpu_service_seconds']<=14400
    checks['budgets']=b;checks['passed']=True;write(OUT/'verification.json',checks)
    print(json.dumps(checks,ensure_ascii=False))
if __name__=='__main__':main()
