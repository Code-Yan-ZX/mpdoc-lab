"""Score-blind cohort, native text index and immutable experimental manifest."""
from __future__ import annotations
import argparse
import json
import time
from collections import Counter, defaultdict
from .common import ART, OUT, ROOT, PLAN, MODEL, PYTHON, append, save, sha, digest, rows

SEED = 20261113061
PAIRS = [('r1_minimax','r1_sum'),('r2_quota','r2_rrf'),('r3_scope','r3_open'),
         ('r4_closure','r4_neighbor'),('r5_context','r5_zoom'),('r6_adaptive','r6_fixed'),
         ('r7_witness','r7_vote'),('r8_union','r8_language'),('r9_typed','r9_language'),
         ('r10_transaction','r10_append')]
BASELINES = ['b_simpledoc','b_docmemo','b_doclens','b_docatlas_protocol','b_docpilot_prompt']


def group(q):
    import re
    if re.search(r'how many|list|number of|which.*(?:are|were|have)',q,re.I): return 'set'
    if re.search(r'ratio|difference|percent|average|sum|revenue|income|rate|increase|decrease|how much',q,re.I): return 'numeric'
    return 'general'


def prepare():
    import fitz
    if PLAN.exists() or (ART/'public_cases.jsonl').exists(): raise FileExistsError('Prepared inputs already exist')
    samples_path=ROOT/'data/MMLongBench/samples.json'
    candidates_path=ROOT/'research/results/T029/official_actual_candidates.json'
    samples=json.loads(samples_path.read_text())
    entries=json.loads(candidates_path.read_text())['entries']
    lookup={(r['doc_id'],r['question']):r['top_pages'] for r in entries.values()}
    order=lambda x:digest([SEED,x])
    by_doc=defaultdict(list)
    for i,s in enumerate(samples): by_doc[s['doc_id']].append((i,s))
    chosen=[]
    # First choose one question per PDF; answer correctness is never inspected.
    for doc in sorted(by_doc,key=order):
        wanted=['numeric','set','general'][int(order(doc)[:8],16)%3]
        eligible=[v for v in by_doc[doc] if group(v[1]['question'])==wanted]
        chosen.append(min(eligible or by_doc[doc],key=lambda v:order(v[1]['question'])))
    # Fixed question-text strata for formal; metadata counts are reported later.
    smoke=chosen[:2]; remaining=chosen[2:]
    formal=[]
    for g in ['numeric','set','general']:
        formal.extend([v for v in remaining if group(v[1]['question'])==g][:8])
    if len(formal)!=24: raise ValueError('Unable to fill predeclared 8/8/8 strata')
    manifest={str(samples_path.resolve()):sha(samples_path),str(candidates_path):sha(candidates_path)}
    selection=[]
    seen_pdf=set()
    for split,items in [('smoke',smoke),('formal',formal)]:
        for index,sample in items:
            pdf=(ROOT/'data/MMLongBench/documents'/sample['doc_id']).resolve(strict=True)
            summary=ROOT.parent/'artifacts/mmlb/qwen35_9b/summaries'/(sample['doc_id']+'.json')
            data=json.loads(summary.read_text())
            native,blocks={},{}
            with fitz.open(pdf) as document:
                for p in range(len(document)):
                    page=document[p]; key=str(p+1)
                    native[key]=page.get_text()
                    rect=page.rect
                    blocks[key]=[dict(bbox=[b[0]/rect.width,b[1]/rect.height,b[2]/rect.width,b[3]/rect.height],text=b[4])
                                 for b in page.get_text('blocks') if len(b)>4 and isinstance(b[4],str)]
                n_pages=len(document)
            candidate=list(dict.fromkeys(int(p) for p in lookup[(sample['doc_id'],sample['question'])]))
            if not candidate or any(not 1<=p<=n_pages for p in candidate): raise ValueError('Invalid candidate pages')
            pdf_hash=sha(pdf)
            if pdf_hash in seen_pdf: raise ValueError('Duplicate physical PDF in frozen cohort')
            seen_pdf.add(pdf_hash)
            case=dict(sample_id=f'mmlb-{index:04d}',doc_id=sample['doc_id'],question=sample['question'],
                pdf_path=str(pdf),pdf_sha256=pdf_hash,n_pages=n_pages,candidate_pages=candidate[:30],
                summaries={str(p):str(data.get('pages',{}).get(str(p),{}).get('summary','')) for p in range(1,n_pages+1)},
                native_texts=native,native_blocks=blocks,split=split,question_group=group(sample['question']))
            append(ART/'public_cases.jsonl',case)
            append(ART/'private/truth.jsonl',dict(sample_id=case['sample_id'],split=split,pdf_sha256=pdf_hash,input=sample))
            selection.append(dict(sample_id=case['sample_id'],split=split,pdf_sha256=pdf_hash,question_group=case['question_group'],
                metadata_stratum='unanswerable' if sample.get('answer')=='Not answerable' else 'multi' if len(sample.get('evidence_pages',[]))>1 else 'single'))
            manifest[str(pdf)]=pdf_hash;manifest[str(summary.resolve())]=sha(summary)
    manifest[str(ART/'public_cases.jsonl')]=sha(ART/'public_cases.jsonl')
    save(OUT/'selection.json',dict(seed=SEED,inputs=selection,public_manifest=manifest,
        private_manifest={str(ART/'private/truth.jsonl'):sha(ART/'private/truth.jsonl')},
        selection='one question per PDF by hash/question-only stratum; 2 smoke, formal 8 numeric/8 set/8 general; no correctness selection',
        historic_exposure=True))
    print(json.dumps(dict(prepared=len(selection),formal_metadata=dict(Counter(s['metadata_stratum'] for s in selection if s['split']=='formal')))))


def freeze():
    if PLAN.exists(): raise FileExistsError('Plan already exists')
    selection=json.loads((OUT/'selection.json').read_text())
    manifest=selection['public_manifest']
    for p in sorted((ROOT/'src/t061').glob('*.py'))+[ROOT/'scripts/t061_launch.sh',ROOT/'research/protocols/T061_ten_ideas.md']:
        manifest[str(p)]=sha(p)
    # Bind imported audit/evaluator helpers as well as local code.
    for name in ['src/t053/judge.py','src/t053/runtime.py','src/t059/judge.py','src/t060/common.py','evaluation/evaluate_responses.py']:
        manifest[str(ROOT/name)]=sha(ROOT/name)
    for p in [ROOT.parent/'artifacts/DocLens/prompts/agent_prompts.py',
              ROOT.parent/'artifacts/DocMemo/agent/page_memory.py']:
        if p.is_file():manifest[str(p.resolve())]=sha(p)
    verification=ART/'model_verification.json'
    if not verification.is_file():raise FileNotFoundError('Model migration SHA verification must precede freeze')
    manifest[str(verification)]=sha(verification)
    prior_closeout=ROOT/'research/results/T061/diagnostic_closeout.json'
    manifest[str(prior_closeout)]=sha(prior_closeout)
    now=time.time()
    save(PLAN,dict(experiment='T061',revision=2,diagnostic_parent_plan_sha256='378de9deaddd3c8bd877f8938a247a4cbd5616e49c2e2a888c3d291329bf3568',
        diagnostic_parent_closeout_path=str(prior_closeout),
        schema=1,seed=SEED,created_unix=now,deadline_unix=now+24*3600,
        judge_deadline_unix=now+24*3600,service_seconds=20*3600,startup_seconds=1800,
        public_cases_path=str(ART/'public_cases.jsonl'),truth_path=str(ART/'private/truth.jsonl'),
        manifest=manifest,private_manifest=selection['private_manifest'],pairs=PAIRS,
        arms=BASELINES+[a for pair in PAIRS for a in reversed(pair)],
        limits=dict(generation_http=2500,judge_http=900,max_tokens=2048,max_images=3,image_long_edge=768,
            workers=1,calls_per_arm_case=6),max_judge_requests=900,
        endpoint='http://127.0.0.1:8061/v1',model_alias='docmemo-model',
        services={'reader':dict(gpu=0,port=8061,python=PYTHON,model_path=MODEL,model_alias='docmemo-model',
            max_model_len=16384,memory=.90,max_num_seqs=1,max_images=3,backend='transformers')},
        evaluation=dict(model='gpt-6-luna',add_notanswerable=True,evaluator_sha256=sha(ROOT/'evaluation/evaluate_responses.py')),
        historic_exposure=True,comparison_scope='24-PDF exploratory development pilot, local budget adapters; no official/SOTA claim'))
    print(json.dumps({'frozen':str(PLAN),'sha256':sha(PLAN)}))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('action',choices=['prepare','freeze'])
    (prepare if parser.parse_args().action=='prepare' else freeze)()
