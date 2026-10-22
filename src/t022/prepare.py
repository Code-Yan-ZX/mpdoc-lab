"""Freeze one fact-first reader experiment; never re-run a fixed baseline.

Selection uses metadata/old judge strata only outside already reviewed cases.
No ground truth or evidence-page annotation is put in a generation payload.
"""
from __future__ import annotations
import argparse
import base64
import hashlib
import json
from pathlib import Path

from src.t022.diagnostic import ROOT, OLD, OUT as DIAG, rows, sha, save

OUT=ROOT/'research/results/T022/pilot'
ART=Path('/home/yzx/doct/artifacts/T022/pilot')
SEED=2026102201
INVALID_DOCS={'mi_phone.pdf','dr-vorapptchapter1emissionsources-121120210508-phpapp02_95.pdf'}
MODEL='docmemo-model'
COMMON_READER='You read document pages for a document question answering task. Use only the supplied original pages and text. Do not use external knowledge. Keep your response under 700 words.'
ORDINARY_TASK='Answer the original question using these additional candidate pages. Give an ordinary provisional answer with supporting details, or state which information is unavailable. Use the physical page labels supplied here.'
FACT_TASK='Extract concrete facts relevant to the original question from these additional candidate pages. Report the exact statements, table cells, or chart values with physical page numbers. Preserve the subject, time, unit, and scope stated on the page. Explicitly state facts that are unavailable in these pages. Do not answer the original question yet; return the facts for a later answer step.'
MERGE_SYSTEM='You answer document questions from saved reading records. Treat model reading records as fallible evidence. Use only these records and the supplied question, not external knowledge. Give a concise final answer inside <answer>...</answer>. If the records cannot answer the question, return <not_answerable>Not answerable</not_answerable>. Do not emit query updates or analysis tags.'


def digest(value):
    return hashlib.sha256(json.dumps(value,ensure_ascii=False,sort_keys=True,separators=(',',':')).encode()).hexdigest()


def rank(label,sid):
    return hashlib.sha256(f'T022-v1:{label}:{SEED}:{sid}'.encode()).hexdigest()


def extra_pages(result):
    candidate=result['candidates'][0]['candidates'] if result.get('candidates') else []
    actual={p for e in result.get('qa_inputs',[]) for p in e.get('pages_for_qa',[])}
    if not actual:actual=set(result.get('pages_for_qa',[]))
    return list(dict.fromkeys(p for p in candidate if p not in actual))[:3]


def select():
    cohort=rows(OLD/'cohort.jsonl')
    byid={r['sample_id']:r for r in cohort}
    res={r['sample_id']:r for r in rows(OLD/'revision_v2/formal/sdp/results.jsonl')}
    scores={r['sample_id']:r for r in rows(OLD/'revision_v2/formal/sdp/scores.jsonl')}
    reviews=rows(DIAG/'reviewed72.jsonl')
    reviewed_ids={r['sample_id'] for r in reviews}
    reviewed_docs={r['doc_id'] for r in reviews}
    pilot=json.loads((OLD/'revision_v2/pilot/plan.json').read_text())
    exclusions={r['sample_id'] for r in rows(ROOT/'research/results/T020/cohort.jsonl')}
    for group in ['cases','heldout_reserved']:
        exclusions.update(r['sample_id'] for r in pilot[group])
    strata={}
    for sid,row in byid.items():
        score=scores[sid]
        assert score['unresolved_judge'] is False
        na=row['input']['answer']=='Not answerable'
        strata[sid]=('NA' if na else 'answerable')+('_correct' if score['score']==1 else '_wrong')
    available={sid for sid in byid if byid[sid]['input']['doc_id'] not in INVALID_DOCS and extra_pages(res[sid])}
    dev=[]
    quotas=[('select_wrong',6),('answerable_correct',3),('NA_wrong',2),('NA_correct',1)]
    for label,count in quotas:
        pool=[r['sample_id'] for r in reviews if r['sample_id'] in available and
            ((label=='select_wrong' and r['primary_failure_stage']=='select' and r['v2_score']==0)
             or (label!='select_wrong' and strata[r['sample_id']]==label))]
        chosen=sorted(pool,key=lambda sid:rank('dev:'+label,sid))[:count]
        assert len(chosen)==count,(label,len(pool))
        dev.extend(chosen)
    confirm=[];used_docs=set()
    confirm_pool={sid for sid in available if sid not in reviewed_ids|exclusions
                  and byid[sid]['input']['doc_id'] not in reviewed_docs}
    for label,count in [('answerable_wrong',12),('answerable_correct',6),('NA_wrong',3),('NA_correct',3)]:
        chosen=[]
        for sid in sorted((s for s in confirm_pool if strata[s]==label),key=lambda sid:rank('confirm:'+label,sid)):
            doc=byid[sid]['input']['doc_id']
            if doc in used_docs:continue
            chosen.append(sid);used_docs.add(doc)
            if len(chosen)==count:break
        assert len(chosen)==count,(label,len(chosen))
        confirm.extend(chosen)
    assert len(set(dev))==12 and len(set(confirm))==24 and not set(dev)&set(confirm)
    selected=[]
    for split,ids in [('dev',dev),('confirm',confirm)]:
        for sid in sorted(ids):
            row=byid[sid]
            selected.append(dict(sample_id=sid,split=split,input=row['input'],
                input_sha256=row['input_sha256'],group=row['group'],stratum=strata[sid],
                baseline_score=scores[sid]['score'],baseline_execution_status=res[sid]['execution_status'],
                baseline_result_sha256=digest(res[sid]),baseline_trace_path=res[sid]['trace_path'],
                baseline_trace_sha256=res[sid]['trace_sha256'],pages=extra_pages(res[sid])))
    rule=dict(seed=SEED,dev_quotas=dict(quotas),confirm_quotas=dict(
        answerable_wrong=12,answerable_correct=6,NA_wrong=3,NA_correct=3),
        selection='stratified ascending SHA256(T022-v1:split:stratum:seed:sample_id); IDs then sorted within split',
        extra_page_rule='first three physical pages in the FIRST saved original-query candidate rank that have not appeared in any actual baseline QA input; no GT/evidence annotations',
        require_at_least_one_unread_candidate=True,confirmation_one_case_per_doc=True,
        confirmation_excluded_all_current_diagnostic_docs=sorted(reviewed_docs),
        confirmation_excluded_prior_T020_and_T021pilot_ids=sorted(exclusions),
        invalid_doc_exclusions=sorted(INVALID_DOCS),
        confirmation_pool_count=len(confirm_pool),
        limitation='This is a score-stratified mechanism pilot, not a representative 1091 accuracy estimate. The dataset was used in historical development; confirmation means no current-turn case/PDF tuning.')
    save(OUT/'selection.json',dict(version='T022_fact_first_reader_v1',rule=rule,cases=selected,
        reviewed72_sha256=sha(DIAG/'reviewed72.jsonl'),
        baseline_results_sha256=sha(OLD/'revision_v2/formal/sdp/results.jsonl'),
        baseline_scores_sha256=sha(OLD/'revision_v2/formal/sdp/scores.jsonl')))
    print(json.dumps(dict(dev=12,confirm=24,confirmation_docs=len(used_docs),pool=len(confirm_pool),
                          selection_sha256=sha(OUT/'selection.json'))))


def payloads():
    import fitz
    selection=json.loads((OUT/'selection.json').read_text())
    res={r['sample_id']:r for r in rows(OLD/'revision_v2/formal/sdp/results.jsonl')}
    cases=[];jobs=[]
    for c in selection['cases']:
        sid=c['sample_id'];r=res[sid]
        assert digest(r)==c['baseline_result_sha256'] and sha(c['baseline_trace_path'])==c['baseline_trace_sha256']
        trace=json.loads(Path(c['baseline_trace_path']).read_text())
        qa_raw=[e.get('raw_content') for e in trace['trace'] if e['event']=='qa_raw' and e.get('raw_content')]
        prior=qa_raw[-1] if qa_raw else '[No baseline QA raw returned.]'
        # Use the first retriever summary, the same summary the historical QA saw.
        first_selection=json.loads(trace['retriever_messages'][0]['content'])
        summary=first_selection.get('document_summary','')
        pdf_path=ROOT/'data/MMLongBench/documents'/c['input']['doc_id']
        page_records=[];images=[];text=[]
        with fitz.open(pdf_path) as pdf:
            for number in c['pages']:
                assert 1<=number<=len(pdf)
                page=pdf[number-1];pixmap=page.get_pixmap(dpi=150);png=pixmap.tobytes('png')
                path=ART/'images'/sid/f'p{number}.png';path.parent.mkdir(parents=True,exist_ok=True)
                if path.exists():assert path.read_bytes()==png
                else:path.write_bytes(png)
                imagehash=hashlib.sha256(png).hexdigest()
                page_records.append(dict(page=number,path=str(path),sha256=imagehash,
                    image_dpi=150,width=pixmap.width,height=pixmap.height))
                images.append(dict(type='image_url',image_url=dict(url='data:image/png;base64,'+base64.b64encode(png).decode(),detail='high')))
                text.append(f'--- Physical page {number} text ---\n'+page.get_text())
        state=dict(c,pdf_path=str(pdf_path),pdf_sha256=sha(pdf_path),page_images=page_records,
            baseline_qa_pages=r['pages_for_qa'],baseline_raw_sha256=hashlib.sha256(prior.encode()).hexdigest(),
            first_document_summary_sha256=hashlib.sha256(summary.encode()).hexdigest())
        cases.append(state)
        common=f'Original question: {c["input"]["question"]}\n\nSaved navigation summary (may be incomplete):\n{summary}\n\nAdditional original physical pages: {c["pages"]}\n\n'+ '\n\n'.join(text)
        merge=(f'Original question: {c["input"]["question"]}\n\n'
            f'Previously read physical pages: {r["pages_for_qa"]}\n'
            f'Prior final answer (may be empty or wrong): {r["predicted_answer"]}\n\n'
            f'Prior QA reading record (may be incomplete or wrong):\n{prior}\n\n'
            f'Additional physical pages read in the current step: {c["pages"]}\n\n'
            'Additional reader record:\n{SUPPLEMENT}\n\nAnswer the original question using these reading records.')
        seed=SEED+int(sid.split('-')[-1])
        base=dict(model=MODEL,max_tokens=4096,temperature=0,seed=seed,
                  chat_template_kwargs=dict(enable_thinking=False),stream=False)
        stage2=dict(base,messages=[dict(role='system',content=MERGE_SYSTEM),dict(role='user',content=merge)])
        template_path=ART/'payloads'/sid/'stage2_template.json'
        save(template_path,stage2)
        for arm,task in [('ordinary',ORDINARY_TASK),('fact_first',FACT_TASK)]:
            stage1=dict(base,messages=[dict(role='system',content=COMMON_READER),dict(role='user',content=[
                dict(type='text',text=task+'\n\n'+common)]+images)])
            first_path=ART/'payloads'/sid/f'{arm}_stage1.json'
            save(first_path,stage1)
            jobs.append(dict(job_id=f'{c["split"]}:{sid}:{arm}',sample_id=sid,split=c['split'],arm=arm,
                stage1_payload_path=str(first_path),stage1_payload_sha256=sha(first_path),
                stage2_template_path=str(template_path),stage2_template_sha256=sha(template_path),seed=seed,
                pages=c['pages'],image_sha256=[p['sha256'] for p in page_records]))
    evaluator=sha(ROOT/'evaluation/evaluate_responses.py')
    config=dict(endpoint='http://127.0.0.1:8047/v1',model=MODEL,native_thinking=False,
        max_tokens_per_call=4096,temperature=0,context=131072,max_extra_pages=3,image_dpi=150,
        calls_per_case_per_arm=2,judge=dict(model='gpt-6-luna',max_tokens=512,temperature=0,add_notanswerable=True),
        budgets=dict(max_generation_requests=144,max_judge_requests=72,max_gpu_seconds=10800),
        success_gate=dict(confirmation_positive_net=True,confirmation_exact_mcnemar_p_max=0.05,
            confirmation_NA_score_not_lower=True,confirmation_baseline_correct_regressions_not_higher=True,
            complete_terminal_rate_min=0.95,require_observed_new_facts=True),
        no_full_expansion_this_turn=True)
    save(OUT/'plan.json',dict(version='T022_fact_first_reader_v1',selection_sha256=sha(OUT/'selection.json'),
        evaluator_sha256=evaluator,config=config,cases=cases,jobs=jobs,
        planned_new_generation_requests=144,planned_maximum_new_completion_tokens=144*4096,
        primary_estimand='fact_first minus ordinary on same additional pages and two-call output caps; do not credit extra-reading gains over old baseline to fact extraction',
        baseline_results_preserved=True,method_prompts=dict(common_reader=COMMON_READER,ordinary=ORDINARY_TASK,
            fact_first=FACT_TASK,merge_system=MERGE_SYSTEM)))
    print(json.dumps(dict(cases=len(cases),jobs=len(jobs),plan_sha256=sha(OUT/'plan.json'))))


def freeze():
    plan=json.loads((OUT/'plan.json').read_text())
    paths=[ROOT/'src/t022'/n for n in ['prepare.py','runner.py','runtime.py','grade.py']]
    paths.extend([ROOT/'src/t021_revision/response.py',ROOT/'evaluation/evaluate_responses.py',
                  ROOT/'research/protocols/T022_fact_first_pilot.md'])
    bindings={str(p):sha(p) for p in paths}
    state=dict(version='T022_fact_first_reader_v1',plan_sha256=sha(OUT/'plan.json'),
        selection_sha256=sha(OUT/'selection.json'),evaluator_sha256=plan['evaluator_sha256'],
        reviewed72_sha256=sha(DIAG/'reviewed72.jsonl'),sources=bindings,
        original_run_freeze_sha256=sha(OLD/'run_freeze.json'),
        original_baseline_snapshot_sha256=sha(ROOT/'research/results/T022/provenance/baseline_snapshot.json'))
    save(OUT/'freeze.json',state)
    print(json.dumps(state,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('action',choices=['select','payloads','freeze'])
    a=p.parse_args();{'select':select,'payloads':payloads,'freeze':freeze}[a.action]()
