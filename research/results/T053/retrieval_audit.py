"""Read-only CPU replay of T053 retrieval provenance, tensors, caps and cost."""
import hashlib
import json
import math
import os
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT))
from src.t053.selector import sha,tensor_digest
OUT=ROOT/'research/results/T053'

def rows(path):
    return [json.loads(s) for s in Path(path).read_text().splitlines() if s.strip()]

def main():
    if os.environ.get('CUDA_VISIBLE_DEVICES',''):
        raise RuntimeError('CPU audit requires CUDA_VISIBLE_DEVICES=')
    import torch
    torch.set_num_threads(4)
    inv=json.loads((OUT/'retrieval_inventory.json').read_text())
    data=rows(OUT/'retrieval.jsonl')
    source=rows(inv['source_inputs_path'])
    by_id={c['sample_id']:c for c in source}
    assert len(data)==len(by_id)==1091
    assert len({r['sample_id'] for r in data})==1091
    assert {r['sample_id'] for r in data}==by_id.keys()
    assert len({r['doc_id'] for r in data})==135
    freeze=json.loads((OUT/'retrieval_freeze.json').read_text())
    assert freeze['inventory_sha256']==sha(OUT/'retrieval_inventory.json')
    for path,expected in freeze['source_sha256'].items():assert sha(path)==expected,path
    accepted_freeze_hashes={sha(OUT/'retrieval_freeze.json')}
    continuation=None
    if (OUT/'retrieval_continuation_receipt.json').exists():
        continuation=json.loads((OUT/'retrieval_continuation_receipt.json').read_text())
        original=json.loads(Path(continuation['original_freeze_archive']).read_text())
        assert sha(continuation['original_freeze_archive'])==continuation['original_freeze_sha256']
        accepted_freeze_hashes.add(continuation['original_freeze_sha256'])
        assert {k for k in original if original[k]!=freeze[k]}=={'max_gpu_seconds'}
        assert original['max_gpu_seconds']==2700 and freeze['max_gpu_seconds']==10800
        assert original['source_sha256']==freeze['source_sha256']
        prefix=Path(continuation['original_output_prefix_path'])
        assert sha(prefix)==continuation['original_output_prefix_sha256']
        assert (OUT/'retrieval.jsonl').read_bytes().startswith(prefix.read_bytes())
        prior_queries=json.loads(Path(continuation['query_prefix_manifest_path']).read_text())
        assert len(prior_queries)==continuation['existing_query_tensor_files']
        for path,expected in prior_queries.items():assert sha(path)==expected,path
    for doc in inv['documents_detail'].values():
        assert sha(doc['pdf_path'])==doc['pdf_sha256']
        assert sha(doc['embedding_path'])==doc['embedding_sha256']
    query_checked=set()
    for row in data:
        sid=row['sample_id'];c=by_id[sid];n=row['total_pages']
        assert row['freeze_sha256'] in accepted_freeze_hashes
        for key in ('dataset_index','doc_id','question'):assert row[key]==c[key],(sid,key)
        assert row['model_inventory_sha256']==inv['model_inventory_sha256']
        for stem in ('fixed','visar'):
            ranked=row[stem+'_ranked_pages'];scores=row[stem+'_ranked_scores']
            assert sorted(ranked)==list(range(1,n+1)) and len(scores)==n
            assert all(math.isfinite(v) for v in scores)
            assert scores==sorted(scores,reverse=True)
            for cap in (5,10):
                expected=ranked[:cap] if stem=='fixed' else ranked[:row['k_star']][:cap]
                assert row['arms'][stem+str(cap)]['pages']==expected
                assert len(expected)<=cap and len(expected)==len(set(expected)) and expected
        qpath=Path(row['query_cache_path'])
        if qpath not in query_checked:
            receipt=json.loads(qpath.with_suffix('.json').read_text())
            assert sha(qpath)==receipt['file_sha256']==row['query_cache_file_sha256']
            q=torch.load(qpath,map_location='cpu',weights_only=True)
            assert tensor_digest(q)==receipt['tensor_sha256']==row['query_embedding_sha256']
            assert receipt['question_sha256']==row['question_sha256']
            assert receipt['processor_input_sha256']==row['processor_input_sha256']
            query_checked.add(qpath)
        assert sha(row['intermediate_path'])==row['intermediate_file_sha256']
        t=torch.load(row['intermediate_path'],map_location='cpu',weights_only=True)
        m=t['similarity_matrix'];ws=t['patch_weights']
        assert list(m.shape)==[n,n] and bool(torch.isfinite(m).all())
        assert tensor_digest(m)==row['similarity_matrix_sha256']
        assert [m[p-1,p-1].item() for p in row['visar_ranked_pages']]==row['visar_ranked_scores']
        assert len(ws)==n
        for w,s in zip(ws,row['patch_weight_summary']):
            assert bool(torch.isfinite(w).all()) and len(w)==s['count']
            assert int((w>0).sum())==s['positive']
            assert w.min().item()==s['minimum'] and w.max().item()==s['maximum']
            assert abs(w.float().mean().item()-s['mean'])<1e-6
    sessions=[]
    for p in (OUT/'retrieval_smoke_sessions.jsonl',OUT/'retrieval_sessions.jsonl'):
        events=rows(p)
        starts={e['session_id']:e for e in events if e['event']=='start'}
        ends={e['session_id']:e for e in events if e['event']=='end'}
        assert starts.keys()==ends.keys()
        for event in ends.values():
            if event['status']!='complete':
                assert continuation and event['session_id']==continuation['old_session_id']
                assert event['status']=='error' and continuation['old_stop_reason']=='GPU time budget exhausted'
        sessions.extend(ends.values())
    summary=json.loads((OUT/'retrieval_summary.json').read_text())
    assert summary['cases']==1091 and summary['output_sha256']==sha(OUT/'retrieval.jsonl')
    result=dict(passed=True,cases=1091,documents=135,query_tensor_files=len(query_checked),
        intermediate_tensors_checked=len(data),frozen_sources_unchanged=True,
        original_PDF_and_page_cache_hashes_unchanged=135,
        cumulative_gpu_session_seconds=sum(e['seconds'] for e in sessions),
        actual_new_query_encodings=sum(e['new_query_encodings'] for e in sessions),
        actual_case_selections=sum(e['new_case_selections'] for e in sessions),
        peak_allocated_bytes=max(e['peak_allocated_bytes'] for e in sessions),
        peak_reserved_bytes=max(e['peak_reserved_bytes'] for e in sessions),
        sessions=len(sessions),QA_calls=0,judge_calls=0,
        time_budget_stops=sum(e['status']!='complete' for e in sessions),
        frozen_configuration_versions=len(accepted_freeze_hashes),
        source_sha256=sha(__file__),retrieval_output_sha256=sha(OUT/'retrieval.jsonl'))
    assert result['actual_new_query_encodings']==1090
    assert result['actual_case_selections']==1093
    (OUT/'retrieval_final_audit.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result))

if __name__=='__main__':main()
