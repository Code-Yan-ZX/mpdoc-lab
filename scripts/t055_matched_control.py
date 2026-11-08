"""Pre-label registered, CPU-only matched-architecture control for T055."""
import argparse
import json
from pathlib import Path
import sys
import time

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from src.t055.study import OUT,ROOT,PAIRS,SUBSETS,fit_model,predict,SEED
from src.t053.common import rows,save,sha,digest


def register():
    path=OUT/'matched_control_plan.json'
    if path.exists():raise RuntimeError('Supplement already registered')
    if rows(OUT/'judgments.jsonl') or rows(OUT/'judge_requests.jsonl'):
        raise RuntimeError('Supplement must be registered before first judge request')
    protocol=ROOT/'research/protocols/T055_matched_control_addendum.md'
    save(path,dict(unix=time.time(),original_plan_sha256=sha(OUT/'plan.json'),
         source_sha256=sha(__file__),protocol_sha256=sha(protocol),labels_available_at_registration=0,
         extra_generation_requests=0,extra_judge_requests=0))


def watch():
    plan=json.loads((OUT/'matched_control_plan.json').read_text())
    if sha(__file__)!=plan['source_sha256'] or sha(OUT/'plan.json')!=plan['original_plan_sha256']:
        raise RuntimeError('Supplement source or parent changed')
    deadline=json.loads((OUT/'plan.json').read_text())['deadline_unix']
    while not (OUT/'models.json').exists():
        if time.time()>=deadline or (OUT/'workflow_abort.json').exists():raise RuntimeError('Parent stopped before model fitting')
        time.sleep(.2)
    models=json.loads((OUT/'models.json').read_text())
    features=rows(OUT/'features.jsonl')
    labels={(r['sample_id'],r['arm']):r['score'] for r in rows(OUT/'judgments.jsonl') if r['split']=='train'}
    if len(labels)!=280:raise RuntimeError('Need complete train labels')
    xp=[];target=[]
    for f in features:
        if f['split']!='train':continue
        u=[predict(models['single'],x) for x in f['singles']]
        for arm in PAIRS:
            i,j=SUBSETS[arm];xp.append(f['pairs'][arm])
            target.append(labels[f['sample_id'],arm]-max(u[i],u[j]))
    residual=fit_model(xp,target);pred=[]
    for f in features:
        if f['split']!='heldout':continue
        u=[predict(models['single'],x) for x in f['singles']]
        scores={}
        for arm in PAIRS:
            i,j=SUBSETS[arm]
            scores[arm]=max(u[i],u[j])+predict(residual,f['pairs'][arm],(-1,1))
        pred.append(dict(sample_id=f['sample_id'],selected=max(PAIRS,key=lambda a:scores[a]),scores=scores))
    save(OUT/'matched_control_models.json',residual)
    save(OUT/'matched_control_predictions.json',pred)
    sealed=time.time()
    heldout_ids={f['sample_id'] for f in features if f['split']=='heldout'}
    started=[e for e in rows(OUT/'generation_requests.jsonl') if e['event']=='start' and e['sample_id'] in heldout_ids]
    if started:raise RuntimeError('Supplement missed pre-heldout-generation seal')
    save(OUT/'matched_control_seal.json',dict(unix=sealed,predictions_sha256=sha(OUT/'matched_control_predictions.json'),
         models_sha256=sha(OUT/'matched_control_models.json'),heldout_requests_before_seal=0,
         parent_prediction_seal_exists=(OUT/'prediction_seal.json').exists()))


def analyze():
    import numpy as np
    seal=json.loads((OUT/'matched_control_seal.json').read_text())
    if sha(OUT/'matched_control_predictions.json')!=seal['predictions_sha256']:raise RuntimeError('Predictions changed')
    pred=json.loads((OUT/'matched_control_predictions.json').read_text())
    labels={(r['sample_id'],r['arm']):r['score'] for r in rows(OUT/'judgments.jsonl') if r['split']=='heldout'}
    paired=json.loads((OUT/'paired.json').read_text());j={r['sample_id']:r['J'] for r in paired}
    if len(pred)!=24 or len(labels)!=168:raise RuntimeError('Incomplete heldout')
    scores=[labels[r['sample_id'],r['selected']] for r in pred]
    d=np.array([j[r['sample_id']]-s for r,s in zip(pred,scores)],float)
    boot=d[np.random.default_rng(SEED).integers(0,24,size=(20000,24))].mean(1)*100
    save(OUT/'matched_control_summary.json',dict(correct_V=sum(scores),correct_J=sum(j.values()),n=24,
         wins=int((d>0).sum()),losses=int((d<0).sum()),net=int(d.sum()),delta_pp=float(d.mean()*100),
         bootstrap95_pp=np.quantile(boot,[.025,.975]).tolist(),registered_before_first_label=True,
         heldout_generation_after_seal=True,extra_model_calls=0))


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('mode',choices=['register','watch','analyze'])
    p.add_argument('--execute',action='store_true',required=True);a=p.parse_args()
    try:globals()[a.mode]()
    except BaseException as exc:
        if a.mode=='watch':save(OUT/'matched_control_abort.json',dict(unix=time.time(),error=repr(exc)))
        raise


if __name__=='__main__':main()
