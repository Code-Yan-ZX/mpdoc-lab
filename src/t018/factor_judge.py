"""Same original gpt-6-luna evaluator, shared hard request ledger, exact reuse."""
import argparse
from concurrent.futures import ThreadPoolExecutor,as_completed
import json
import time

from src.t018.study import ROOT,OUT,read,write,sha,fp,pred,valid
from src.t018.judge import Journal,make_client,wrapper,snapshot,MODEL,LOCK
from evaluation.evaluate_responses import load_ground_truth,process_item


def main(factor,rep,workers):
    name=factor+('_rep' if rep else '')
    paths=list((OUT/'scores').glob('*.jsonl'))+list((OUT/'ablation/scores').glob('*.jsonl'))
    cache={}
    for p in sorted(paths):
        for i,r in enumerate(read(p)):
            if valid(r):cache.setdefault(fp(r),(str(p.relative_to(ROOT)),i,sha(p),r))
    journal=Journal()
    exact,dq=load_ground_truth(str(ROOT/'data/MMLongBench/samples.json'))
    with make_client() as client:
        for arm in ('old','new'):
            label=name+'_'+arm
            items=read(OUT/f'ablation/inputs/{label}.jsonl')
            out=OUT/f'ablation/scores/{label}.jsonl';out.parent.mkdir(parents=True,exist_ok=True)
            rows=read(out) if out.exists() else []
            done={r['sample_id']:r for r in rows};assert len(done)==len(rows)
            for item in items:
                if item['sample_id'] in done:assert fp(done[item['sample_id']])==fp(item)
            pending=[r for r in items if r['sample_id'] not in done]
            estimate=sum(fp(r) not in cache and not isinstance(r.get('error'),str) for r in pending)
            snapshot(journal,'before_judge_'+label,estimate)
            def work(item):
                metadata=dict(sample_id=item['sample_id'],original_index=item['original_index'],system=label,
                    doc_id=item['input']['doc_id'],question=item['input']['question'],
                    evidence_pages=item['input']['evidence_pages'],ground_truth=item['input']['answer'],
                    predicted_answer=pred(item),is_notanswerable_gt=item['input']['answer']=='Not answerable',
                    judge_model=MODEL)
                cached=cache.get(fp(item))
                source_failure=isinstance(item.get('error'),str)
                if cached and not source_failure:
                    path,index,digest,prior=cached
                    return dict(prior,**{**metadata,'reused_from':dict(path=path,row_index=index,sha256=digest),
                        'new_judge_requests':0,'source_generation_failure':False})
                for attempt in range(1,4):
                    result=process_item(item,wrapper(client,journal,f'{label}:{item["sample_id"]}:attempt{attempt}'),
                        MODEL,exact,dq,512,0.,True)
                    row=dict(result,**metadata,source_generation_failure=source_failure,
                        judge_attempts=0 if source_failure else attempt,judge_max_tokens=512)
                    with LOCK:
                        with (OUT/f'ablation/{label}_score_attempts.jsonl').open('a') as h:
                            h.write(json.dumps(row,ensure_ascii=False)+'\n')
                    if source_failure or valid(row):break
                return row
            with out.open('a') as h,ThreadPoolExecutor(max_workers=workers) as pool:
                for row in pool.map(work,pending):
                    h.write(json.dumps(row,ensure_ascii=False)+'\n');h.flush();done[row['sample_id']]=row
            assert len(done)==len(items)
            for i,r in enumerate(read(out)):
                if valid(r):cache.setdefault(fp(r),(str(out.relative_to(ROOT)),i,sha(out),r))
            snapshot(journal,'after_judge_'+label)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('factor',choices=['P1','P2']);p.add_argument('--rep',action='store_true');p.add_argument('--workers',type=int,default=16);a=p.parse_args()
    main(a.factor,a.rep,a.workers)
