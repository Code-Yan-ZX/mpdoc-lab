"""Pure-file reproducibility entry: zero HTTP, model loads, GPU/process-state checks."""
import json
import numpy as np
from src.t019.common import *
from src.t019.analyze import compare

def main():
    cohort=read(OUT/'cohort.jsonl');m=read(OUT/'metrics.json');docs=sorted({r['input']['doc_id'] for r in cohort})
    draws=np.random.default_rng(20261019).integers(0,len(docs),size=(100000,len(docs)))
    result={}
    for mode in ['original','corrected','repair_v1']:
        rows=read(OUT/f'scores/{mode}.jsonl');assert len(rows)==320
        counts={a:sum(r['score']==1 and not r.get('error') for r in rows if r['arm']==a) for a in 'ABCD'}
        target=read(OUT/'repair_v1_metrics.json') if mode=='repair_v1' else m
        for a,c in counts.items():
            expected=target['arms'][a]['correct'] if mode=='repair_v1' else target['arms'][a]['scores'][mode]['overall']['correct']
            assert c==expected
        pairs={}
        for left,right in [('D','C'),('D','B')]:
            a={r['sample_id']:r for r in rows if r['arm']==left};b={r['sample_id']:r for r in rows if r['arm']==right}
            summary,_=compare(a,b,cohort,draws)
            stored=target['paired'][left+'-'+right] if mode=='repair_v1' else target['paired'][mode][left+'-'+right]
            for k,v in summary.items():assert v==stored[k],(mode,k)
            pairs[left+'-'+right]=summary
        result[mode]=dict(correct=counts,paired=pairs)
    for p,h in read(OUT/'experiment_freeze.json')['file_sha256'].items():assert sha(ROOT/p)==h
    for kind,cap in [('generation',400),('judge',700)]:
        events=read(OUT/f'{kind}_requests.jsonl');starts=[r for r in events if r['event']=='request_start'];ends=[r for r in events if r['event']=='request_end']
        assert len(starts)==len(ends)<=cap
        result[kind+'_actual_requests']=len(starts)
    sessions=read(OUT/'server_sessions.jsonl');seconds=sum(r['occupied_seconds'] for r in sessions);assert seconds<=14400
    result.update(own_service_seconds=seconds,passed=True,external_requests=0,independent_generalization=False)
    print(json.dumps(result,ensure_ascii=False))
if __name__=='__main__':main()
