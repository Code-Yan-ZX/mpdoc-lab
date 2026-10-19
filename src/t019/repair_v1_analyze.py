"""Offline same-raw repair statistics; never changes primary original contrasts."""
import numpy as np
from src.t019.common import *
from src.t019.analyze import compare

def main():
    cohort=read(OUT/'cohort.jsonl');scores=read(OUT/'scores/repair_v1.jsonl');assert len(scores)==320
    docs=sorted({r['input']['doc_id'] for r in cohort});draws=np.random.default_rng(20261019).integers(0,len(docs),size=(100000,len(docs)))
    pairs={}
    for left,right in [('D','C'),('D','B')]:
        a={r['sample_id']:r for r in scores if r['arm']==left};b={r['sample_id']:r for r in scores if r['arm']==right}
        summary,rows=compare(a,b,cohort,draws);summary.update(post_hoc=True,primary=False,scope='same-raw postprocessing diagnosis; not a replacement main effect')
        pairs[left+'-'+right]=summary;write(OUT/f'paired/repair_v1_{left}-{right}.jsonl',rows)
    write(OUT/'repair_v1_metrics.json',dict(arms=read(OUT/'repair_v1_summary.json')['arms'],paired=pairs,post_hoc=True,new_generation=0,statistics_source='frozen src.t019.analyze.compare; same58-doc draws/100000/seed20261019'))
if __name__=='__main__':main()
