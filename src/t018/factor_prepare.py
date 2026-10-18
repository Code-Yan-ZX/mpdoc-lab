"""Freeze two input-defined validation cohorts, with document-separated discovery."""
from collections import Counter
import hashlib
import json
from pathlib import Path

import pymupdf

from src.t018.study import ROOT,OUT,read,write,sha
from src.t018.history import old_pages,final_pages,LEG_SUM,OFF_SUM


def rank(prefix,row):
    return hashlib.sha256((prefix+row['sample_id']).encode()).hexdigest()


def main():
    dest=OUT/'ablation'
    if (dest/'manifest.json').exists():raise RuntimeError('Ablation cohorts already frozen')
    assert read(OUT/'gate.json')['pass_to_attribution']
    assert read(OUT/'independent_audit.json')['passed']
    discovery_docs=set(read(OUT/'history/audit.json')['discovery_documents'])
    raw_matches={r['sample_id']:r for r in read(OUT/'history/official_raw_matches.jsonl')}
    rows=read(OUT/'inputs/official.jsonl')
    eligible=[]
    for row in rows:
        sid=row['sample_id']; raw=raw_matches[sid]['chosen']
        if row['input']['doc_id'] in discovery_docs or not raw or not raw['qa_final_matches_saved']:continue
        with pymupdf.open(ROOT/'data/MMLongBench/documents'/row['input']['doc_id']) as pdf:total=len(pdf)
        old,new=old_pages(raw['raw']),final_pages(raw['raw'])
        old_render=sorted(set(p for p in old if 1<=p<=total))
        new_render=sorted(set(p for p in new if 1<=p<=total))
        if max(len(old_render),len(new_render))>13 or not new_render:continue
        item=dict(sample_id=sid,original_index=row['original_index'],source_index=row['source_index'],
            input=row['input'],document_summary=row['document_summary'],retrieval_raw=raw,
            pdf_sha256=sha(ROOT/'data/MMLongBench/documents'/row['input']['doc_id']),
            pdf_pages=total,old_pages=old,new_pages=new,old_rendered=old_render,new_rendered=new_render)
        eligible.append(item)
    changed=[r for r in eligible if r['old_pages']!=r['new_pages']]
    assert len(changed)==49
    unchanged=[r for r in eligible if r['old_pages']==r['new_pages']]
    controls=sorted(unchanged,key=lambda r:rank('T018:P1:control:',r))[:31]
    p1=sorted([dict(r,subgroup='parser_changed') for r in changed]+
              [dict(r,subgroup='parser_unchanged_negative_control') for r in controls],
              key=lambda r:rank('T018:P1:execution:',r))
    p2_pool=[r for r in unchanged if len(r['old_pages'])==len(set(r['old_pages']))
        and all(1<=p<=r['pdf_pages'] for p in r['old_pages'])
        and 2<=len(r['old_pages'])<=13 and r['old_pages']!=sorted(r['old_pages'])]
    p2=sorted(p2_pool,key=lambda r:rank('T018:P2:',r))[:80]
    assert len(p1)==len(p2)==80
    for factor,cohort in [('P1',p1),('P2',p2)]:
        assert not {r['input']['doc_id'] for r in cohort}&discovery_docs
        write(dest/f'{factor}_cohort.jsonl',cohort)
    p2_rep=sorted(p2,key=lambda r:rank('T018:P2:rep:',r))[:32]
    meta=dict(protocol='research/protocols/T018_factors.md',protocol_sha256=sha(ROOT/'research/protocols/T018_factors.md'),
        discovery_documents=sorted(discovery_docs),P1=dict(n=80,changed=49,negative_controls=31,
            documents=len({r['input']['doc_id'] for r in p1}),sha256=sha(dest/'P1_cohort.jsonl'),
            smoke_ids=[r['sample_id'] for r in p1[:2]],replication_ids=[r['sample_id'] for r in p1]),
        P2=dict(n=80,pool=len(p2_pool),documents=len({r['input']['doc_id'] for r in p2}),
            sha256=sha(dest/'P2_cohort.jsonl'),smoke_ids=[r['sample_id'] for r in p2[:2]],
            replication_ids=[r['sample_id'] for r in p2_rep]),
        source_hashes={p:sha(ROOT/p) for p in ['modules/step03_target_page_qa.py','prompts/doc_qa_prompt.txt',
            'agent/reasoning_agent.py','modules/step02_page_retrieval.py']},
        common_generation=dict(model='Qwen3.5-9B',served_model='docmemo-model',context_limit=65536,
            image_dpi=150,max_images=13,max_tokens=2048,temperature=.1,top_p=.001,
            repetition_penalty=1.05,enable_thinking_override=None,seed_base=20261018,
            repetition_seed_base=20271018,retry_max=1),
        score_selection_used=False,development_only=True)
    write(dest/'manifest.json',meta)
    # Preserve current summary cache hashes and character counts as observations,
    # not a historical density attribution.
    summary_rows=[]
    for name,root in [('legacy',LEG_SUM),('official',OFF_SUM)]:
        for p in sorted(root.glob('*.json')):
            pages=read(p).get('pages',{})
            summary_rows.append(dict(system=name,path=str(p),sha256=sha(p),
                page_characters={k:len(v.get('summary','')) for k,v in pages.items() if isinstance(v,dict)}))
    write(OUT/'history/summary_cache_snapshot.jsonl',summary_rows)
    print(json.dumps(meta,ensure_ascii=False,indent=2))


if __name__=='__main__':main()
