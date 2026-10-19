"""Capacity gate, immutable 2x2 freeze, then balanced fresh generation."""
import argparse
from concurrent.futures import ThreadPoolExecutor,as_completed
import copy
import hashlib
import json
import subprocess
import time
from src.t019.common import *
from src.t019.io import call,tokenize
from src.t019.response import analyze
from src.t019.runtime import used

def payload(row,thinking,budget):
    p=copy.deepcopy(row['base_payload']);p['chat_template_kwargs']={'enable_thinking':thinking};p['max_tokens']=budget
    return p

def checked_call(label,p):
    end=call(label,p)
    if not end['success']:
        end=call(label+':retry1',p)
    assert end['success'],f'{label}: unresolved generation transport'
    c=end['response']['choices'][0]
    assert c['message'].get('content') is not None,'Missing content: stop field mapping audit'
    assert c.get('finish_reason') is not None and end['response'].get('usage'),'Missing finish/usage'
    return end

def capacity():
    assert read(OUT/'toggle_gate.json')['passed']
    rows=read(OUT/'capacity_cohort.jsonl');results=[]
    for budget in [8192,16384]:
        jobs=[(row,t) for row in rows for t in [False,True]]
        def work(job):
            row,t=job;label=f'capacity:{budget}:{row["preflight_label"]}:{t}'
            p=payload(row,t,budget)
            tok=tokenize(label.replace(':','_'),p)
            assert tok['count']+budget<=65536,'Capacity input would lower output cap'
            end=checked_call(label,p);c=end['response']['choices'][0]
            assert end['response']['usage']['prompt_tokens']==tok['count'],'tokenize/actual usage mismatch'
            return dict(label=label,budget=budget,thinking=t,sample_id=row['sample_id'],request_id=end['request_id'],seconds=end['seconds'],tokenize=tok,usage=end['response']['usage'],finish_reason=c['finish_reason'],**analyze(c['message']['content'],t,c['finish_reason']))
        with ThreadPoolExecutor(max_workers=4) as pool:
            current=list(pool.map(work,jobs))
        results+=current
        write(OUT/'capacity_results.jsonl',results)
        enough=all(r['response_complete'] and not r['thinking_unfinished'] for r in current)
        if enough or budget==16384:
            write(OUT/'capacity_gate.json',dict(unix=time.time(),large_budget=budget,preflight_sufficient=enough,rule='first 8192 then fixed same inputs 16384 if any incomplete; no further extension',results_sha256=sha(OUT/'capacity_results.jsonl'),formal_scores_seen=False,generation_requests=count('generation')))
            print(json.dumps(dict(large_budget=budget,sufficient=enough,requests=count('generation'))),flush=True)
            break

def freeze():
    assert not (OUT/'experiment_freeze.json').exists(),'Already frozen'
    assert read(OUT/'image_audit.json')['passed']
    rows=read(OUT/'cohort.jsonl');large=read(OUT/'capacity_gate.json')['large_budget']
    tokens=[]
    def check(job):
        row,t=job;p=payload(row,t,large)
        tok=tokenize(row['sample_id']+'_'+str(t),p)
        assert tok['count']+large<=65536,'Formal input has insufficient context; stop, do not replace sample'
        return dict(sample_id=row['sample_id'],thinking=t,input_sha256=row['input_sha256'],remaining=65536-tok['count'],**tok)
    with ThreadPoolExecutor(max_workers=2) as pool:tokens=list(pool.map(check,[(r,t) for r in rows for t in [False,True]]))
    write(OUT/'formal_capacity.jsonl',tokens)
    frozen=[]
    for r in rows:
        for arm,t,b in [('A',False,2048),('B',False,large),('C',True,2048),('D',True,large)]:
            p=payload(r,t,b)
            assert digest(p['messages'])==r['input_sha256']
            frozen.append(dict(sample_id=r['sample_id'],arm=arm,thinking=t,budget=b,payload=p,payload_sha256=digest(p),input_sha256=r['input_sha256'],assets=r['assets']))
    write(OUT/'frozen_requests.jsonl',frozen)
    paths=['research/protocols/T019_thinking_budget.md','research/results/T019/cohort.jsonl','research/results/T019/cohort_freeze.json','research/results/T019/selection_length_audit.json','research/results/T019/toggle_gate.json','research/results/T019/judge_probes.json','research/results/T019/extraction_contract_cases.json','research/results/T019/server.json','research/results/T019/image_audit.json','research/results/T019/capacity_gate.json','research/results/T019/formal_capacity.jsonl','research/results/T019/frozen_requests.jsonl','modules/step03_target_page_qa.py','evaluation/evaluate_responses.py','prompts/doc_qa_prompt.txt']+[str(p.relative_to(ROOT)) for p in sorted((ROOT/'src/t019').glob('*.py'))]
    write(OUT/'experiment_freeze.json',dict(unix=time.time(),large_budget=large,n=80,arms=['A','B','C','D'],main_comparisons=['D-C','D-B'],file_sha256={p:sha(ROOT/p) for p in paths},model_files=read(OUT/'history_audit.json')['model_files'],git_commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),formal_scores_seen=False,minimum_remaining_context=min(r['remaining'] for r in tokens),generation_requests=count('generation'),judge_requests=count('judge')))
    print(json.dumps(dict(frozen=True,large_budget=large,context_min=min(r['remaining'] for r in tokens))),flush=True)

def generate(smoke=False):
    freeze=read(OUT/'experiment_freeze.json')
    for p,h in freeze['file_sha256'].items():assert sha(ROOT/p)==h,('Frozen source/input changed',p)
    rows=read(OUT/'cohort.jsonl');byid={r['sample_id']:r for r in rows}
    requests=read(OUT/'frozen_requests.jsonl')
    path=OUT/'generated.jsonl';existing=read(path) if path.exists() else []
    done={(r['sample_id'],r['arm']) for r in existing};assert len(done)==len(existing)
    jobs=sorted(requests,key=lambda r:(next(i for i,x in enumerate(rows) if x['sample_id']==r['sample_id']),hashlib.sha256(('T019:arm:'+r['sample_id']+r['arm']).encode()).hexdigest()))
    if smoke:jobs=[r for r in jobs if r['sample_id'] in {x['sample_id'] for x in rows[:2]}]
    else:assert read(OUT/'smoke_gate.json')['passed'] and read(OUT/'resource_projection.json')['fits']
    jobs=[r for r in jobs if (r['sample_id'],r['arm']) not in done]
    assert count('generation')+len(jobs)<=400
    tok={(r['sample_id'],r['thinking']):r for r in read(OUT/'formal_capacity.jsonl')}
    start=time.time()
    def work(req):
        r=byid[req['sample_id']];end=checked_call('formal:'+r['sample_id']+':'+req['arm'],req['payload']);c=end['response']['choices'][0];u=end['response']['usage']
        assert u['prompt_tokens']==tok[r['sample_id'],req['thinking']]['count'],'Actual prompt tokens differ from frozen tokenize'
        assert req['budget']<=65536-u['prompt_tokens']
        result=dict(sample_id=r['sample_id'],arm=req['arm'],thinking=req['thinking'],budget=req['budget'],input=r['input'],original_index=r['original_index'],request_id=end['request_id'],input_sha256=r['input_sha256'],payload_sha256=req['payload_sha256'],usage=u,seconds=end['seconds'],finish_reason=c['finish_reason'],raw_content=c['message']['content'],error=None,**analyze(c['message']['content'],req['thinking'],c['finish_reason']))
        with LOCK:append(path,result)
        print(json.dumps(dict(event='formal_done',sample_id=r['sample_id'],arm=req['arm'],request_id=end['request_id'],finish=c['finish_reason'],tokens=u['completion_tokens'])),flush=True)
        return result
    with ThreadPoolExecutor(max_workers=4) as pool:results=list(pool.map(work,jobs))
    if smoke:
        total=read(path);smoke_ids={r['sample_id'] for r in rows[:2]};sm=[r for r in total if r['sample_id'] in smoke_ids]
        assert len(sm)==8
        enabled=[r for r in sm if r['thinking']]
        disabled=[r for r in sm if not r['thinking']]
        passed=all('</think>' not in r['raw_content'] and '<think>' not in r['raw_content'] for r in disabled) and all('</think>' in r['raw_content'] or r['finish_reason']=='length' for r in enabled)
        write(OUT/'smoke_gate.json',dict(passed=passed,n=8,smoke_ids=sorted(smoke_ids),scores_seen=False,wall_seconds=time.time()-start,completion_tokens=sum(r['usage']['completion_tokens'] for r in sm)))
        # Preflight-based mode-specific estimate; hard service watchdog remains the absolute bound.
        wall=time.time()-start;throughput=sum(r['usage']['completion_tokens'] for r in sm)/wall
        capacity=read(OUT/'capacity_results.jsonl')
        large=freeze['large_budget']
        observations={t:[r['usage']['completion_tokens'] for r in capacity if r['budget']==large and r['thinking']==t]+[r['usage']['completion_tokens'] for r in sm if r['thinking']==t] for t in [False,True]}
        per_mode={t:max(2048,sum(observations[t])/len(observations[t]))*1.5 for t in [False,True]}
        remaining_requests=[r for r in requests if (r['sample_id'],r['arm']) not in {(x['sample_id'],x['arm']) for x in total}]
        remaining_tokens=sum(min(r['budget'],per_mode[r['thinking']]) for r in remaining_requests)
        remaining_max_tokens=sum(r['budget'] for r in remaining_requests)
        projected=remaining_tokens/throughput*1.2+180
        server=read(OUT/'server.json');available=14400-used()-(time.time()-server['launched_unix'])
        write(OUT/'resource_projection.json',dict(fits=projected<available,throughput_tokens_per_second=throughput,remaining_max_completion_tokens=remaining_max_tokens,estimated_completion_tokens=remaining_tokens,per_mode_projection_cap=per_mode,estimate_note='1.5x observed per-mode mean (floor2048), clipped by each request cap; then1.2x time, not an absolute worst-case bound. Four-hour watchdog enforces absolute budget.',projected_remaining_seconds=projected,available_seconds=available,margin=1.2,cleanup_seconds=180,formal_scores_seen=False))
        assert passed,'Smoke input/switch mapping unresolved'
    else:assert len(read(path))==320
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['capacity','freeze','smoke','generate']);a=p.parse_args()
    if a.action=='capacity':capacity()
    elif a.action=='freeze':freeze()
    else:generate(a.action=='smoke')
