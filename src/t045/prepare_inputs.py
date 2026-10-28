"""Prepare source-only rankings and paired equal-character navigation cards."""
from __future__ import annotations
import json
import time
from pathlib import Path
from src.t045.common import ROOT,ART,OUT,rows,save,sha,immutable
from src.t045.retrieval import load_native_index,load_t029_visual_scores,make_pool,rank,source_card_details,RULES_SHA256,CARD_RULES_SHA256

def main():
    began=time.monotonic();cases=rows(ART/'cases.jsonl');cache={};bindings={};stats=[]
    manifest=ROOT/'research/results/T029/resource_manifest.json';mh=sha(manifest)
    for case in cases:
        if case['pdf_sha256'] not in cache:
            index=load_native_index(case['pdf_path'],case['pdf_sha256'])
            # PDF aliases retain their own path; the extracted text is equivalent.
            cache[case['pdf_sha256']]=index
        index=dict(cache[case['pdf_sha256']],pdf_path=case['pdf_path'])
        q,doc=case['input']['question'],case['input']['doc_id']
        visual=load_t029_visual_scores(q,doc,len(index['pages']),pdf_path=case['pdf_path'],
            resource_manifest_path=manifest,expected_manifest_sha256=mh)
        pool=make_pool(q,doc,index,visual);ranking=rank(q,doc,pool,page_budget=8)
        ranking['hybrid_pages']=ranking['rrf_ranked_pages']
        path=ART/'rankings'/(case['sample_id']+'.json');immutable(path,ranking);bindings[str(path)]=sha(path)
        sourcepath=ART/'native'/(case['sample_id']+'.json');immutable(sourcepath,index);bindings[str(sourcepath)]=sha(sourcepath)
        texts={p['page_1based']:p['text'] for p in index['pages']}
        candidates=ranking['rrf_ranked_pages'][:30]
        different=0
        values={}
        for arm,dependency in [('E_plain',False),('F_context',True)]:
            details={str(p):source_card_details(q,texts[p],1200,dependency) for p in candidates}
            values[arm]=details
            body=dict(sample_id=case['sample_id'],question_sha256=case['question_sha256'],
                pdf_sha256=case['pdf_sha256'],candidate_pages=candidates,
                cards={p:value['text'] for p,value in details.items()},details=details,
                rules_sha256=CARD_RULES_SHA256)
            path=ART/'cards'/arm/(case['sample_id']+'.json');immutable(path,body);bindings[str(path)]=sha(path)
        for p in map(str,candidates):
            if len(values['E_plain'][p]['text'])!=len(values['F_context'][p]['text']):
                raise ValueError('Paired page character budgets differ')
            different+=values['E_plain'][p]['text']!=values['F_context'][p]['text']
        stats.append(dict(sample_id=case['sample_id'],split=case['split'],pages=len(texts),
            candidate_pages=len(candidates),different_cards=different,
            both_empty_pages=sum(not texts[p] for p in candidates)))
    receipt=dict(samples=len(cases),documents=len(cache),seconds=time.monotonic()-began,resources=bindings,
        retrieval_rules_sha256=RULES_SHA256,card_rules_sha256=CARD_RULES_SHA256,stats=stats,
        new_model_or_encoder_calls=0,historical_encoding_cost='reused; historical cost not zero and not fully attributed here')
    immutable(OUT/'input_preparation.json',receipt)
    print(json.dumps({k:v for k,v in receipt.items() if k not in ('resources','stats')}),flush=True)

if __name__=='__main__':main()
