"""Verify source immutability, literal prefix answers, judge identities and costs."""
import hashlib
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from src.t016.diagnose import rows, fingerprint, prefix_rows, save


def main():
    directory=ROOT/'research/results/T016'
    for filename,expected_hash in json.loads((directory/'sources.json').read_text()).items():
        assert hashlib.sha256(Path(filename).read_bytes()).hexdigest()==expected_hash,filename
    ids=set(json.loads((directory/'manifest.json').read_text())['selected_sample_ids'])
    assert len(ids)==80
    all_traces={policy:{r['sample_id']:r for r in rows(ROOT/f'research/results/T015/{policy}_traces.jsonl')}
                for policy in ('fixed','operator','generic')}
    actual_new,judged_total=0,0
    for policy,traces in all_traces.items():
        endpoints={}
        for sid in ids:
            for arm,pred in prefix_rows(traces[sid]):
                endpoints.setdefault(arm,{})[sid]=pred
        for arm,expected in endpoints.items():
            preds=rows(directory/f'{arm}_predictions.jsonl')
            evs=rows(directory/f'{arm}_eval_gpt6luna.jsonl')
            assert len(preds)==len(evs)==80
            assert {p['sample_id'] for p in preds}==ids
            assert {r['sample_id'] for r in evs}==ids
            by={r['sample_id']:r for r in evs}
            for pred in preds:
                sid=pred['sample_id']
                assert pred==expected[sid],(arm,sid,'literal prefix mismatch')
                assert fingerprint(pred)==fingerprint(by[sid]),(arm,sid,'judge prediction mismatch')
                assert by[sid]['judge_model']=='gpt-6-luna'
                assert by[sid]['score'] in (0,1) and not by[sid].get('error')
            meta=json.loads((directory/f'{arm}_eval_gpt6luna.meta.json').read_text())
            assert meta['input_sha256']==hashlib.sha256((directory/f'{arm}_predictions.jsonl').read_bytes()).hexdigest()
            assert meta['evaluator_sha256']==hashlib.sha256((ROOT/'evaluation/evaluate_responses.py').read_bytes()).hexdigest()
            assert meta['completed']==80 and meta['unresolved_judge_errors']==0
            actual_new+=80-meta['reused']
            judged_total+=80
    for sid in ids:
        assert all(all_traces[policy][sid]['rounds'][0]['qa']['raw']==all_traces['fixed'][sid]['rounds'][0]['qa']['raw']
                   for policy in ('operator','generic'))
    assert actual_new==96 and judged_total==1200
    legacy=json.loads((directory/'legacy_audit.json').read_text())
    assert legacy['n']==1091 and legacy['retrieval_read_counts']=={'2/1':1091}
    smoke=json.loads((directory/'adapter_smoke.json').read_text())
    assert smoke['no_network'] and smoke['stub_model'] and len(smoke['checks'])==5
    result=dict(status='PASS',n_questions=80,endpoints=15,judged_predictions=judged_total,
        newly_judged_unique_predictions=actual_new,exact_reuse_records=judged_total-actual_new,
        source_hashes_unchanged=True,prefix_prediction_and_cost_equality=True,
        judge_identity_answer_and_source_hashes=True,unresolved_judge_errors=0,
        generation_calls=0,gpu_servers_started=0,
        limitations=['No new-runner real-model inference or 5/8-round quality observations.',
                     'Page annotation overlap is a diagnostic proxy, not verified evidence completeness.'])
    save(directory/'completion_audit.json',result)
    print(json.dumps(result,indent=2))


if __name__=='__main__':
    main()
