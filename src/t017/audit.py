"""T017 structural/identity/budget gates; accuracy is never judged here."""
from __future__ import annotations
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import hashlib
import importlib.util
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from src.t014.common import read_rows,identity,sha256,write_json
from src.t017.engine import candidate_pool,parse_state,parse_selection,parse_final
from src.t017.prompts import grounding_prompt,selection_prompt,final_prompt


def render_hash(item):
    import fitz
    doc,page=item
    with fitz.open(ROOT/'data/MMLongBench/documents'/doc) as pdf:
        data=pdf.load_page(page-1).get_pixmap(dpi=150).tobytes('png')
    return doc,page,hashlib.sha256(data).hexdigest()


def audit(directory,rerender=False,frozen_source_dir=None):
    state_parser,selection_parser,final_parser=parse_state,parse_selection,parse_final
    if frozen_source_dir:
        # Historical source snapshots must be parsed with their actual arithmetic
        # gate, even when a later, uniformly applied local correctness fix exists.
        frozen_engine=frozen_source_dir/'src/t017/engine.py'
        spec=importlib.util.spec_from_file_location('src.t017._frozen_audit_engine',frozen_engine)
        module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
        state_parser,selection_parser,final_parser=module.parse_state,module.parse_selection,module.parse_final
    config=json.loads((directory/'config.json').read_text())
    expected=set(config['selected_sample_ids'])
    cohort={r['sample_id']:r for r in read_rows(ROOT/'research/results/T017/cohort.jsonl')}
    traces=read_rows(directory/'traces.jsonl')
    keys=[(r['sample_id'],r['policy']) for r in traces]
    assert len(keys)==len(set(keys))
    assert set(keys)=={(sid,p) for sid in expected for p in ['generic','constraint']}
    images={}; details=[]; errors=[]
    summary_cache={}
    for trace in traces:
        sid=trace['sample_id']; row=cohort[sid]
        assert not trace.get('error'),trace.get('error')
        assert identity(trace)==identity(row)
        assert trace['baseline_answer']==row['baseline_answer']
        assert trace['initial_pages']==row['initial_pages']
        assert trace['pdf_sha256']==row['pdf_sha256']
        assert trace['summary_sha256']==row['summary_sha256']
        assert trace['config_sha256']==sha256(directory/'config.json')
        for path,digest in config['source_sha256'].items():
            source=(frozen_source_dir/path) if frozen_source_dir else (ROOT/path)
            assert sha256(source)==digest,f'Frozen source changed: {path}'
        doc=row['input']['doc_id']
        summary_path=Path('/home/yzx/doct/artifacts/mmlb/qwen35_9b/summaries')/f'{doc}.json'
        assert sha256(summary_path)==row['summary_sha256']
        if doc not in summary_cache:
            values=json.loads(summary_path.read_text())['pages']
            summary_cache[doc]={int(p):str(v.get('summary','') if isinstance(v,dict) else v) for p,v in values.items() if str(p).isdigit() and 1<=int(p)<=row['page_count']}
        visited=set(row['initial_pages']);previous=None;expected_calls=[]
        for step in trace['rounds']:
            assert step['read_pages_before']==sorted(visited)
            assert step['grounding']['pages']==sorted(visited)
            assert step['grounding']['prompt']==grounding_prompt(trace['policy'],row['input']['question'],row['baseline_answer'],sorted(visited),previous,step['round'])
            assert step['state']==state_parser(step['grounding']['raw'],sorted(visited),previous)
            expected_calls.append(step['grounding'])
            previous=step['state']
            assert step['query']==(step['state']['next_query'].strip() or row['input']['question'])
            pool=candidate_pool(step['query'],summary_cache[doc],row['page_count'],row['candidate_pages'],sorted(visited))
            assert step['candidate_pool']==pool,'Query not passed to real retrieval'
            if 'selection' not in step: continue
            allowed={v['page'] for v in pool['displayed']}
            selected=step['selected_pages']
            assert 0<len(selected)<=2 and len(selected)==len(set(selected))
            assert not visited.intersection(selected) and set(selected)<=allowed
            assert all(1<=p<=row['page_count'] for p in selected)
            assert step['selected_page_read_mapping']
            assert {v['page'] for v in step['selected_page_read_mapping']}==set(selected)
            selection_input=json.loads(step['selection']['prompt'].split('\nInput: ',1)[1])
            assert selection_input['next_query']==step['query']
            assert step['selection']['prompt']==selection_prompt(row['input']['question'],step['query'],step['state'],sorted(visited),pool['displayed'],2)
            assert step['selection_result']==selection_parser(step['selection']['raw'],pool['displayed'],2)
            expected_calls.append(step['selection'])
            assert all(f['page'] in visited and f['quote'] for f in step['state']['facts'])
            visited.update(selected)
            assert step['read_pages_after']==sorted(visited)
        assert trace['final_pages']==sorted(visited)
        assert trace['new_pages']==sorted(visited-set(row['initial_pages']))
        assert trace['final_call']['pages']==trace['final_pages']
        assert trace['final_call']['prompt']==final_prompt(row['input']['question'],row['baseline_answer'],trace['final_pages'],trace['new_pages'],previous,trace['stop_reason'])
        assert trace['final']==final_parser(trace['final_call']['raw'],trace['final_pages'],trace['new_pages'],row['baseline_answer'])
        expected_calls.append(trace['final_call'])
        assert trace['calls']==expected_calls
        if trace['completed_rounds']<2:
            assert trace['stop_reason'] in ['candidate_pool_exhausted','all_document_pages_read']
        assert len(trace['new_pages'])<=4 and len(visited)<=13
        assert trace['completed_rounds']==sum('selection' in s for s in trace['rounds'])<=2
        assert len(trace['calls'])<=5
        for call in trace['calls']:
            assert call['usage'] is not None and call['finish_reason'] is not None
            assert call['pages']==[m['page'] for m in call['image_mapping']]
            assert call['pages']==sorted(set(call['pages']))
            assert call['max_tokens']==config['tokens'][call['stage']]
            for image in call['image_mapping']:
                key=(doc,image['page'])
                if key in images: assert images[key]==image['sha256']
                images[key]=image['sha256']
                image_path=Path('/home/yzx/doct/artifacts/pagecache/dpi150')/Path(doc).stem/f"page_{image['page']:04d}.png"
                assert sha256(image_path)==image['sha256']
        final=trace['final']
        assert all(f['page'] in visited and f['quote'] for f in final['facts'])
        if trace['revised']:
            assert final['parse_valid'] and final['new_page_support']
            calculation=final.get('calculation_check',{})
            assert not calculation.get('provided') or calculation.get('valid') is True
            assert trace['final_answer']==final['proposed_answer']
        else: assert trace['final_answer']==row['baseline_answer'],'Non-revised baseline mutated'
        details.append(dict(sample_id=sid,policy=trace['policy'],calls=len(trace['calls']),
            rounds=trace['completed_rounds'],initial_pages=len(row['initial_pages']),new_pages=len(trace['new_pages']),
            final_schema_valid=final['parse_valid'],intermediate_valid=all(c['parse_valid'] for c in trace['calls'] if c['stage']!='final'),
            length_calls=sum(c['finish_reason']=='length' for c in trace['calls']),revised=trace['revised']))
    pdf_checked=0
    if rerender:
        with ProcessPoolExecutor(max_workers=8) as pool:
            for doc,page,digest in pool.map(render_hash,sorted(images)):
                assert images[doc,page]==digest,f'Original PDF/image mismatch: {doc}/{page}'
                pdf_checked+=1
    total=len(traces); calls=sum(len(t['calls']) for t in traces)
    final_invalid=sum(not d['final_schema_valid'] for d in details)
    middle=[c for t in traces for c in t['calls'] if c['stage']!='final']
    intermediate_invalid=sum(not c['parse_valid'] for c in middle)
    length=sum(d['length_calls'] for d in details)
    rejected=[f for t in traces for s in t['rounds'] for f in s['state']['rejected_facts']]
    rejected += [f for t in traces for f in t['final']['rejected_facts']]
    unread_citations=sum(f['reason']=='citation_not_in_read_pages' for f in rejected)
    invalid_supports=sum('invalid_supporting_pages' in t['final']['parser_notes'] for t in traces)
    per_policy={}
    for policy in ['generic','constraint']:
        subset=[t for t in traces if t['policy']==policy]
        scalls=[c for t in subset for c in t['calls']]
        smiddle=[c for c in scalls if c['stage']!='final']
        final_rate=sum(not t['final']['parse_valid'] for t in subset)/len(subset)
        middle_rate=sum(not c['parse_valid'] for c in smiddle)/len(smiddle)
        length_rate=sum(c['finish_reason']=='length' for c in scalls)/len(scalls)
        per_policy[policy]=dict(final_invalid_pct=100*final_rate,intermediate_invalid_pct=100*middle_rate,
            length_pct=100*length_rate,passed=final_rate<=.05 and middle_rate<=.10 and length_rate<=.05)
    quality=dict(n_traces=total,final_invalid=final_invalid,final_invalid_pct=100*final_invalid/total,
        intermediate_invalid=intermediate_invalid,intermediate_invalid_pct=100*intermediate_invalid/len(middle),
        length_calls=length,length_pct=100*length/calls,
        rejected_fact_reasons=dict(Counter(f['reason'] for f in rejected)),raw_unread_citations=unread_citations,
        invalid_supporting_pages=invalid_supports,per_policy=per_policy,
        revision_rejected_without_new_support=sum('revision_rejected_without_new_page_fact_and_support_citation' in t['final']['parser_notes'] for t in traces),
        passed=all(p['passed'] for p in per_policy.values()) and unread_citations==0 and invalid_supports==0)
    result=dict(status='complete',directory=str(directory),n_traces=total,n_samples=len(expected),
        structural_passed=True,quality=quality,unique_images=len(images),original_pdf_rerendered=pdf_checked,
        identities_queries_budgets_and_image_hashes_verified=True,details=details,
        sources={str(directory/'traces.jsonl'):sha256(directory/'traces.jsonl'),str(directory/'config.json'):sha256(directory/'config.json')},
        limitations=['Quotes are model-reported; structural filtering is not semantic verification.',
                    'No accuracy judgment occurs in this audit.'])
    temporary=directory/'audit.pending.json'
    write_json(temporary,result)
    temporary.replace(directory/'audit.json')
    print(json.dumps({k:v for k,v in result.items() if k not in ['details','sources']},ensure_ascii=False))
    return result


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--directory',type=Path,default=ROOT/'research/results/T017/study')
    parser.add_argument('--rerender',action='store_true')
    parser.add_argument('--frozen-source-dir',type=Path)
    args=parser.parse_args();audit(args.directory,args.rerender,args.frozen_source_dir)
