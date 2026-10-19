"""Post hoc minimal delimiter recovery, same320 raws; frozen main remains untouched."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from src.t019.common import *
from src.t019.response import analyze
from src.t019.judge import wrapper,fingerprint,MODEL_NAME
from src.t018.study import valid
from evaluation.evaluate_responses import process_item,load_ground_truth

def prepare():
    target=OUT/'repair_v1_inputs.jsonl';assert not target.exists()
    rows=read(OUT/'generated.jsonl');assert len(rows)==320
    derived=[]
    for r in rows:
        raw=r['raw_content'];answer=r['corrected_answer'];reason='unchanged_strict_v0'
        if not r['thinking'] and raw.lstrip().startswith('<scratchpad>') and '<think>' not in raw and '</think>' in raw:
            before,tail=raw.rsplit('</think>',1)
            if before.rfind('<scratchpad>')>before.rfind('</scratchpad>'):
                candidate=analyze(tail,False)['corrected_answer']
                if candidate:answer=candidate;reason='recover_final_after_mismatched_visible_scratchpad_end'
        derived.append(dict(sample_id=r['sample_id'],arm=r['arm'],input=r['input'],request_id=r['request_id'],raw_content_sha256=hashlib.sha256(raw.encode()).hexdigest(),strict_v0_answer=r['corrected_answer'],repaired_answer=answer,changed=answer!=r['corrected_answer'],reason=reason))
    assert sum(r['changed'] for r in derived)<=14
    write(target,derived)
    write(OUT/'repair_v1_freeze.json',dict(unix=time.time(),post_hoc=True,new_generation=0,changed=sum(r['changed'] for r in derived),main_unchanged=True,inputs_sha256=sha(target),raw_generated_sha256=sha(OUT/'generated.jsonl'),code_sha256=sha(Path(__file__)),protocol_sha256=sha(ROOT/'research/protocols/T019_delimiter_repair.md'),before_any_v1_labels=True,judge_count_at_freeze=count('judge')))
    print('changed',sum(r['changed'] for r in derived),flush=True)

def score():
    freeze=read(OUT/'repair_v1_freeze.json');assert sha(Path(__file__))==freeze['code_sha256'] and sha(OUT/'generated.jsonl')==freeze['raw_generated_sha256'] and sha(OUT/'repair_v1_inputs.jsonl')==freeze['inputs_sha256']
    assert read(OUT/'pipeline_completion.json')['completed'],'Finish frozen main and strict_v0 first'
    paths=[OUT/'scores/original.jsonl',OUT/'scores/corrected.jsonl'];cache={}
    for p in paths:
        h=sha(p)
        for i,r in enumerate(read(p)):
            if valid(r):cache.setdefault(fingerprint(r['sample_id'],r,r['predicted_answer']),[]).append((str(p.relative_to(ROOT)),i,h,r))
    rows=read(OUT/'repair_v1_inputs.jsonl');path=OUT/'scores/repair_v1.jsonl';prior=read(path) if path.exists() else [];done={(r['sample_id'],r['arm']) for r in prior};jobs=[r for r in rows if (r['sample_id'],r['arm']) not in done]
    def cached(r):return cache.get(fingerprint(r['sample_id'],r,r['repaired_answer']),[])
    minimum=sum(len({s[3]['score'] for s in cached(r)})!=1 for r in jobs)
    assert count('judge')+minimum<=700,'Insufficient remaining budget for optional repair_v1 scoring'
    exact,dq=load_ground_truth(str(ROOT/'data/MMLongBench/samples.json'))
    def work(r):
        sources=cached(r);labels={s[3]['score'] for s in sources}
        meta=dict(sample_id=r['sample_id'],arm=r['arm'],mode='repair_v1',input=r['input'],doc_id=r['input']['doc_id'],question=r['input']['question'],evidence_pages=r['input']['evidence_pages'],ground_truth=r['input']['answer'],predicted_answer=r['repaired_answer'],judge_text=r['repaired_answer'],judge_model=MODEL_NAME,judge_max_tokens=512,judge_temperature=0,add_notanswerable=True,source_generation_request_id=r['request_id'],raw_content_sha256=r['raw_content_sha256'],postprocessing_changed=r['changed'],post_hoc=True)
        if len(labels)==1:
            p,i,h,s=sources[0];out=dict(s,**meta,reused_from=dict(path=p,row_index=i,sha256=h),new_judge_requests=0)
        else:
            for attempt in range(2):
                s=process_item(dict(input=r['input'],final_answer=r['repaired_answer']),wrapper(f'repair_v1:{r["sample_id"]}:{r["arm"]}:{attempt}'),MODEL_NAME,exact,dq,512,0.,True)
                assert s and s['ground_truth']==r['input']['answer'] and str(s['predicted_answer'] or '')==r['repaired_answer']
                out=dict(s,**meta,new_judge_requests=attempt+1)
                append(OUT/'repair_v1_score_attempts.jsonl',out)
                if valid(out):break
        append(path,out);return out
    with ThreadPoolExecutor(max_workers=4) as pool:results=list(pool.map(work,jobs))
    allscores=read(path);assert len(allscores)==320
    summary={}
    for a in 'ABCD':
        subset=[r for r in allscores if r['arm']==a];inputs=[r for r in rows if r['arm']==a]
        correct=lambda x:sum(r['score']==1 and not r.get('error') for r in x)
        na=[r for r in subset if r['ground_truth']=='Not answerable'];aa=[r for r in subset if r['ground_truth']!='Not answerable']
        summary[a]=dict(n=80,changed=sum(r['changed'] for r in inputs),correct=correct(subset),answerable_correct=correct(aa),na_correct=correct(na),empty=sum(not r['judge_text'].strip() for r in subset),empty_na_credit=sum(not r['judge_text'].strip() and r['score']==1 for r in na),unresolved=sum(not valid(r) for r in subset),reused=sum('reused_from' in r for r in subset))
    write(OUT/'repair_v1_summary.json',dict(post_hoc=True,new_generation=0,arms=summary,judge_count_at_end=count('judge'),minimum_new_calls_planned=minimum))
    print(json.dumps(summary,ensure_ascii=False),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['prepare','score']);a=p.parse_args()
    prepare() if a.action=='prepare' else score()
