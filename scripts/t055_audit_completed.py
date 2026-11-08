"""CPU-only replay of completed T055 request, answer, judge and selection receipts."""
import argparse
from collections import Counter
import contextlib
import gzip
import hashlib
import json
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from src.t053.common import rows,sha,digest,save
from src.t053.judge import Journal,load_inputs,validate_label
from src.t055.study import ART,OUT,SUBSETS,PAIRS,fit_model,selectors,check_manifest


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--execute',action='store_true',required=True);p.parse_args()
    plan,ph,cases,generated=load_inputs(OUT)
    check_manifest(plan)
    ev=rows(OUT/'generation_requests.jsonl')
    starts={r['request_id']:r for r in ev if r['event']=='start'}
    ends={r['request_id']:r for r in ev if r['event']=='end'}
    assert len(starts)==len(ends)==462 and len(ev)==924 and set(starts)==set(ends)
    assert len(generated)==462
    by_request={r['request_id']:r for r in generated};usage=Counter()
    for rid,start in starts.items():
        end=ends[rid];result=by_request[rid]
        assert start['plan_sha256']==end['plan_sha256']==result['plan_sha256']==ph
        assert start['sample_id']==end['sample_id']==result['sample_id']
        assert start['arm']==end['arm']==result['arm']
        assert start['pages']==result['pages_for_qa'] and start['image_sha256']==result['image_sha256']
        for spec in [start['request'],end['response']]:assert sha(spec['path'])==spec['sha256']
        with gzip.open(start['request']['path'],'rt') as f:request=json.load(f)
        with gzip.open(end['response']['path'],'rt') as f:response=json.load(f)
        assert digest(request)==start['payload_sha256']==end['payload_sha256']==result['payload_sha256']
        assert digest(response)==end['response']['decoded_sha256']
        assert end['status_code']==200 and end['outcome']=='received'
        assert request['seed']==cases[result['sample_id']]['seed']
        for k,v in plan['generation'].items():assert request[k]==v
        assert response['choices'][0]['message']['content']==result['raw_final_response']
        assert response.get('usage')==result['usage']==end['usage']
        images=[part for part in request['messages'][0]['content'] if part['type']=='image_url']
        assert len(images)==len(start['pages'])
        import base64
        actual=[hashlib.sha256(base64.b64decode(part['image_url']['url'].split(',',1)[1])).hexdigest() for part in images]
        assert actual==start['image_sha256']
        for k,v in (result['usage'] or {}).items():
            if type(v)==int:usage[k]+=v
    journal=Journal(plan,ph,art=ART,out=OUT,min_interval=2)
    labels=rows(OUT/'judgments.jsonl');g={(r['sample_id'],r['arm']):r for r in generated}
    assert len(labels)==448 and len({(r['sample_id'],r['arm']) for r in labels})==448
    # Full standing-evaluator replay uses recorded replies only; it creates no client.
    with (OUT/'logs/cpu_judge_replay.log').open('w') as log,contextlib.redirect_stdout(log):
        for label in labels:
            result=g[label['sample_id'],label['arm']]
            validate_label(label,result,cases[result['sample_id']],ph,journal)
    seal=json.loads((OUT/'prediction_seal.json').read_text())
    prefix=b''.join((OUT/'judgments.jsonl').read_bytes().splitlines(keepends=True)[:280])
    assert hashlib.sha256(prefix).hexdigest()==seal['train_labels_sha256']
    assert sha(OUT/'models.json')==seal['models_sha256']
    assert sha(OUT/'predictions.jsonl')==seal['predictions_sha256']
    feature=rows(OUT/'features.jsonl');fmap={r['sample_id']:r for r in feature}
    train_y={(r['sample_id'],r['arm']):r['score'] for r in labels if r['split']=='train'}
    xs=[];ys=[];xp=[];yp=[];yg=[]
    for f in feature:
        if f['split']!='train':continue
        sid=f['sample_id']
        for i in range(3):xs.append(f['singles'][i]);ys.append(train_y[sid,'s'+str(i)])
        for arm in PAIRS:
            i,j=SUBSETS[arm];xp.append(f['pairs'][arm]);yp.append(train_y[sid,arm])
            yg.append(train_y[sid,arm]-max(train_y[sid,'s'+str(i)],train_y[sid,'s'+str(j)]))
    models=dict(single=fit_model(xs,ys),utility=fit_model(xp,yp),gain=fit_model(xp,yg))
    assert models==json.loads((OUT/'models.json').read_text())
    predictions=rows(OUT/'predictions.jsonl')
    for r in predictions:
        chosen,scores=selectors(fmap[r['sample_id']],models)
        assert chosen==r['selected'] and scores==r['selection_scores']
    heldout_ids={r['sample_id'] for r in feature if r['split']=='heldout'}
    earliest=min(e['unix'] for e in starts.values() if e['sample_id'] in heldout_ids)
    assert earliest>seal['unix']
    supplement=json.loads((OUT/'matched_control_plan.json').read_text())
    assert supplement['unix']<min(e['unix'] for e in journal.starts.values())
    ss=json.loads((OUT/'matched_control_seal.json').read_text())
    assert earliest>ss['unix']
    assert sha(OUT/'matched_control_predictions.json')==ss['predictions_sha256']
    assert sha(OUT/'matched_control_models.json')==ss['models_sha256']
    released=json.loads((ART/'server_released.json').read_text())
    assert released['release_reason']=='generation_complete'
    assert len(starts)<=plan['max_generation_requests'] and len(journal.starts)<=plan['max_judge_requests']
    assert max(r['unix'] for r in labels)<plan['deadline_unix']
    summary=json.loads((OUT/'summary.json').read_text())
    assert dict(usage)==summary['generation_usage']
    result=dict(status='PASS',physical_generation=462,logical_labels=448,
                physical_judge_requests=len(journal.starts),new_model_calls=0,
                complete_request_response_image_hash_checks=True,standing_judge_full_cpu_replay=True,
                train_only_refit_exact=True,heldout_prediction_seals_precede_generation=True,
                supplement_registered_before_first_judge_request=True,
                service_released=True,service_seconds=released['elapsed_seconds'],
                all_generation_usage=dict(usage),source_audit_completed=False)
    save(OUT/'completed_cpu_audit.json',result);print(json.dumps(result))


if __name__=='__main__':main()
