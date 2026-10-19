"""Offline reproducible paired results, format diagnostics and physical-request costs."""
import json
from collections import Counter
import hashlib
import numpy as np
from src.t019.common import *
from src.t019.runtime import used
from src.t018.runtime import owned
from src.t018.study import valid

def budget():
    totals={}
    for kind,cap in [('generation',400),('judge',700)]:
        path=OUT/f'{kind}_requests.jsonl';ev=read(path) if path.exists() else []
        starts=[r for r in ev if r['event']=='request_start'];ends=[r for r in ev if r['event']=='request_end']
        oks=[r for r in ends if r['success']]
        usages=[r['response'].get('usage') or {} for r in oks]
        totals[kind]=dict(requests=len(starts),cap=cap,remaining=cap-len(starts),successes=len(oks),failures=sum(not r['success'] for r in ends),missing_ends=len(starts)-len(ends),prompt_tokens=sum(u.get('prompt_tokens',0) for u in usages),completion_tokens=sum(u.get('completion_tokens',0) for u in usages),sum_request_latency_seconds=sum(r['seconds'] for r in ends),currency_cost=None,currency_cost_status='Unknown: no verified local GPU rate or relay invoice/unit tariff. Static legacy wrapper price is not billing evidence.',sdk_max_retries=0)
        assert len(starts)<=cap
    record=read(OUT/'server.json') if (OUT/'server.json').exists() else None
    live=bool(record and owned(record));secs=used()+(time.time()-record['launched_unix'] if live else 0)
    totals.update(own_gpu_service_seconds=secs,gpu_limit_seconds=14400,gpu_max_concurrent=1,gpu_live=live,relay_internal_retries='not observable',client_attempts_accounted_before_send=True,unix=time.time())
    write(OUT/'budget.json',totals)
    return totals

def compare(left,right,cohort,draws):
    docs=sorted({r['input']['doc_id'] for r in cohort});index={d:i for i,d in enumerate(docs)}
    n=np.zeros(len(docs),dtype=int);delta=np.zeros(len(docs),dtype=int);transitions=Counter();rows=[]
    for r in cohort:
        sid=r['sample_id'];a=int(left[sid]['score']==1 and not left[sid].get('error'));b=int(right[sid]['score']==1 and not right[sid].get('error'))
        label='win' if a>b else 'loss' if a<b else 'both_correct' if a else 'both_wrong';transitions[label]+=1
        n[index[r['input']['doc_id']]]+=1;delta[index[r['input']['doc_id']]]+=a-b
        rows.append(dict(sample_id=sid,doc_id=r['input']['doc_id'],left=a,right=b,difference=a-b,transition=label))
    boot=delta[draws].sum(axis=1)/n[draws].sum(axis=1)*100
    return dict(n=len(cohort),documents=len(docs),difference_pp=float(delta.sum()/len(cohort)*100),ci95_document_paired_percentile=np.percentile(boot,[2.5,97.5]).tolist(),**transitions),rows

def main():
    costs=budget();cohort=read(OUT/'cohort.jsonl');gen=read(OUT/'generated.jsonl');assert len(gen)==320
    sid_rows={r['sample_id']:r for r in cohort}
    scores={m:{(r['sample_id'],r['arm']):r for r in read(OUT/f'scores/{m}.jsonl')} for m in ['original','corrected'] if (OUT/f'scores/{m}.jsonl').exists()}
    for m,s in scores.items():assert len(s)==320
    allrows=[];metrics={}
    bool_fields=['final_complete','response_complete','query_update_complete','empty_answer','thinking_unfinished','no_final_answer','extraction_from_thinking','extraction_from_scratchpad','extraction_from_analysis','extraction_unclosed_tag','extraction_has_analysis_markup','raw_fallback','nonlength_incomplete','length_complete','corrected_differs']
    for arm in ['A','B','C','D']:
        rows=[r for r in gen if r['arm']==arm]
        out=dict(n=80,budget=rows[0]['budget'],thinking=rows[0]['thinking'],finish_reasons=dict(Counter(r['finish_reason'] for r in rows)),**{k:sum(bool(r[k]) for r in rows) for k in bool_fields})
        outputs=[r['usage']['completion_tokens'] for r in rows];latencies=[r['seconds'] for r in rows]
        out['cost']=dict(generation_requests=80,prompt_tokens=sum(r['usage']['prompt_tokens'] for r in rows),completion_tokens=sum(outputs),completion_tokens_mean=float(np.mean(outputs)),completion_tokens_p50=float(np.median(outputs)),completion_tokens_p95=float(np.percentile(outputs,95)),latency_seconds_mean=float(np.mean(latencies)),latency_seconds_p50=float(np.median(latencies)),latency_seconds_p95=float(np.percentile(latencies,95)),currency_cost=None)
        out['scores']={}
        for mode,s in scores.items():
            count_correct=lambda subset:sum(s[r['sample_id'],arm]['score']==1 and not s[r['sample_id'],arm].get('error') for r in subset)
            stat={}
            groups=dict(overall=rows,answerable=[r for r in rows if r['input']['answer']!='Not answerable'],notanswerable=[r for r in rows if r['input']['answer']=='Not answerable'],length=[r for r in rows if r['finish_reason']=='length'],nonlength=[r for r in rows if r['finish_reason']!='length'],complete=[r for r in rows if r['final_complete']],incomplete=[r for r in rows if not r['final_complete']])
            for key in ['A_single','A_multi','NA','low','middle','high']:
                groups[key]=[r for r in rows if key in [sid_rows[r['sample_id']]['group'],sid_rows[r['sample_id']]['length_stratum']]]
            for key,subset in groups.items():
                c=count_correct(subset);stat[key]=dict(n=len(subset),correct=c,accuracy=c/len(subset) if subset else None)
            stat['unresolved_judge_errors']=sum(not valid(s[r['sample_id'],arm]) for r in rows)
            stat['reused']=sum('reused_from' in s[r['sample_id'],arm] for r in rows)
            out['scores'][mode]=stat
        metrics[arm]=out
        for r in rows:
            per=dict(r,group=sid_rows[r['sample_id']]['group'],length_stratum=sid_rows[r['sample_id']]['length_stratum'])
            for m,s in scores.items():per[m+'_score']=s[r['sample_id'],arm]['score'];per[m+'_judge_valid']=valid(s[r['sample_id'],arm])
            allrows.append(per)
    write(OUT/'per_question.jsonl',allrows)
    docs=sorted({r['input']['doc_id'] for r in cohort});rng=np.random.default_rng(20261019);draws=rng.integers(0,len(docs),size=(100000,len(docs)))
    pairs={}
    for mode,s in scores.items():
        pairs[mode]={}
        for left,right,primary in [('D','C',True),('D','B',True),('B','A',False),('C','A',False),('D','A',False),('C','B',False)]:
            a={r['sample_id']:s[r['sample_id'],left] for r in cohort};b={r['sample_id']:s[r['sample_id'],right] for r in cohort}
            summary,transition=compare(a,b,cohort,draws);summary['primary']=primary
            pairs[mode][left+'-'+right]=summary
            write(OUT/f'paired/{mode}_{left}-{right}.jsonl',transition)
    write(OUT/'metrics.json',dict(arms=metrics,paired=pairs,bootstrap=dict(seed=20261019,replicates=100000,cluster='document',interval='percentile 2.5/97.5',development_only=True),budget=costs))
    cases=[]
    for arm in ['A','B','C','D']:
        rows=[r for r in allrows if r['arm']==arm]
        for category in ['extraction_from_thinking','extraction_from_scratchpad','extraction_from_analysis','extraction_unclosed_tag','thinking_unfinished','empty_answer','length_complete','nonlength_incomplete','query_update_complete']:
            eligible=[r for r in rows if r[category]]
            if not eligible:continue
            r=min(eligible,key=lambda r:hashlib.sha256(('T019:case:'+arm+':'+r['sample_id']).encode()).hexdigest())
            raw=r['raw_content'];start=r['extraction_start'] or 0
            cases.append(dict(category=category,sample_id=r['sample_id'],arm=arm,request_id=r['request_id'],finish_reason=r['finish_reason'],completion_tokens=r['usage']['completion_tokens'],original_score=r.get('original_score'),corrected_score=r.get('corrected_score'),final_complete=r['final_complete'],response_complete=r['response_complete'],extraction_tag=r['extraction_tag'],extraction_start=start,final_start=r['final_start'],extraction_span_context=raw[max(0,start-120):start+380],raw_tail=raw[-700:],judge_text=r['judge_text'],corrected_answer=r['corrected_answer'],raw_sha256=hashlib.sha256(raw.encode()).hexdigest()))
    write(OUT/'representative_cases.json',cases)
    print(json.dumps(dict(arms={a:dict(score=m['scores'],length=m['finish_reasons'],complete=m['final_complete'],think_unfinished=m['thinking_unfinished'],misextract=m['extraction_from_thinking'],tokens=m['cost']['completion_tokens']) for a,m in metrics.items()},paired=pairs,budget=costs),ensure_ascii=False))
if __name__=='__main__':main()
