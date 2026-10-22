"""Independent CPU-only selection, wire-inventory and realized-cost checks."""
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT/'research/results/T023'
ART = Path('/home/yzx/doct/artifacts/T023')

def rows(path):
    path=Path(path)
    return [json.loads(v) for v in path.read_text().splitlines() if v.strip()] if path.exists() else []

def main():
    plan=json.loads((OUT/'plan.json').read_text());cases=plan['cases']
    source=rows(ROOT/'research/results/T021/cohort.jsonl')
    excluded=set(plan['selection']['excluded_pdf_identity_anomalies'])
    priority=lambda r:hashlib.sha256(('T023-summary-source-20261022|'+r['sample_id']).encode()).hexdigest()
    selected=[];docs=set()
    for group,count in [('multi',25),('NA',20),('single',35)]:
        pool=sorted((r for r in source if r['group']==group and r['input']['doc_id'] not in excluded),key=priority)
        taken=0
        for row in pool:
            if row['input']['doc_id'] in docs:continue
            selected.append(row);docs.add(row['input']['doc_id']);taken+=1
            if taken==count:break
        assert taken==count
    selected.sort(key=priority)
    assert [r['sample_id'] for r in selected]==[r['sample_id'] for r in cases]
    assert all(all(case[k]==row[k] for k in row) for case,row in zip(cases,selected))
    referenced=set();stage_costs={};coverage={};outcomes={}
    for arm in ['local','official']:
        events=rows(OUT/'arms'/arm/'requests.jsonl')
        starts={r['request_id']:r for r in events if r['event']=='start'}
        ends={r['request_id']:r for r in events if r['event']=='end'}
        assert len(starts)==sum(r['event']=='start' for r in events)
        assert starts.keys()==ends.keys()
        stage_costs[arm]={}
        for stage in ['retrieval','qa']:
            values=[r for r in ends.values() if r['stage']==stage]
            stage_costs[arm][stage]={'calls':len(values),
                'prompt_tokens':sum((r.get('usage') or {}).get('prompt_tokens',0) for r in values),
                'completion_tokens':sum((r.get('usage') or {}).get('completion_tokens',0) for r in values),
                'image_exposures':sum(r['image_count'] for r in values),
                'length_choices':sum(c.get('finish_reason')=='length' for r in values for c in r.get('choices',[])),
                'unknown_usage':sum(not r.get('usage') for r in values)}
        for r in starts.values():referenced.add(Path(r['request_path']).resolve())
        for r in ends.values():referenced.add(Path(r['response_path']).resolve())
        results={r['sample_id']:r for r in rows(OUT/'arms'/arm/'results.jsonl')}
        assert set(results)=={r['sample_id'] for r in cases}
        outcomes[arm]={'execution_status':dict(Counter(r['execution_status'] for r in results.values())),
                       'stage_calls':dict(Counter(str(r['stage_calls']) for r in results.values())),
                       'final_finish_reason':dict(Counter(r['final_finish_reason'] for r in results.values()))}
        covered=[];any_evidence=[];annotations_missing_from_candidates=[]
        for case in cases:
            if case['input']['answer']=='Not answerable':continue
            sid=case['sample_id'];ev={p for p in case['input']['evidence_pages'] if type(p)is int and p>0}
            pages=set(results[sid]['pages_for_qa'])
            if ev and ev<=pages:covered.append(sid)
            if ev&pages:any_evidence.append(sid)
            if ev-set(case['candidate_pages']):annotations_missing_from_candidates.append(sid)
        coverage[arm]={'all_annotated_evidence_selected_ids':covered,'any_annotated_evidence_selected_ids':any_evidence,
                       'annotated_evidence_missing_from_candidates_ids':annotations_missing_from_candidates,
                       'interpretation':'Descriptive annotation overlap only; does not prove evidence necessity, answerability, or a causal selection mechanism.'}
    actual={p.resolve() for p in (ART/'wire').rglob('*.json.gz')}
    assert actual==referenced,{'unreferenced':list(map(str,actual-referenced)),'missing':list(map(str,referenced-actual))}
    output={'version':'T023_supplement_v1','source_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            'passed':True,'model_or_judge_calls':0,'metadata_selection_reproduced':True,
            'case_pairs':len(cases),'documents':len(docs),'strata':dict(Counter(r['group'] for r in cases)),
            'wire_files':len(actual),'wire_inventory_equals_ledger':True,'stage_costs':stage_costs,'outcomes':outcomes,'annotation_overlap_descriptive':coverage}
    (OUT/'supplement.json').write_text(json.dumps(output,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps({k:output[k] for k in ['passed','case_pairs','wire_files','metadata_selection_reproduced','wire_inventory_equals_ledger']}))

if __name__=='__main__':main()
