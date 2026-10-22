"""Independent, model-free audit of the frozen T022 diagnostic and paired pilot.

This file is intentionally outside the execution freeze. It never changes a
frozen artifact, issues an API request, or evaluates factual correctness itself.
It replays the unchanged terminal parser/evaluator using saved responses.
"""
from __future__ import annotations

import argparse
import base64
import collections
import contextlib
import copy
import gzip
import hashlib
import io
import json
from pathlib import Path
import subprocess
import time
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT/'research/results/T022/pilot'
OLD = ROOT/'research/results/T021'
DIAG = ROOT/'research/results/T022/diagnostic'
ARMS = ('ordinary','fact_first')


def hash_bytes(data):
    return hashlib.sha256(data).hexdigest()


def digest(value):
    return hash_bytes(json.dumps(value,ensure_ascii=False,sort_keys=True,separators=(',',':')).encode())


def encode(value):
    return json.dumps(value,ensure_ascii=False,separators=(',',':')).encode()


def resolve(path):
    path=Path(path)
    return path if path.is_absolute() else ROOT/path


class Audit:
    def __init__(self,partial=False):
        self.partial=partial
        self.snapshots={}
        self.checks=[]
        self.summary={}
        self.incomplete=[]

    def data(self,path):
        path=resolve(path)
        if path not in self.snapshots:
            data=path.read_bytes()
            self.snapshots[path]={'bytes':data,'sha256':hash_bytes(data)}
        return self.snapshots[path]['bytes']

    def sha(self,path):
        return hash_bytes(self.data(path))

    def json(self,path):
        return json.loads(self.data(path))

    def rows(self,path):
        path=resolve(path)
        if not path.exists():
            return []
        data=self.data(path)
        if data and not data.endswith(b'\n'):
            if not self.partial:
                raise ValueError(f'Non-terminated journal tail: {path}')
            data=data[:data.rfind(b'\n')+1]
        return [json.loads(line) for line in data.splitlines() if line.strip()]

    def check(self,condition,name,details=None):
        self.checks.append({'name':name,'passed':bool(condition),'details':details})
        if not condition:
            raise ValueError(f'Audit check failed: {name}: {details}')

    def complete(self,condition,name,details=None):
        if condition:
            self.check(True,name,details)
        elif self.partial:
            self.incomplete.append({'name':name,'details':details})
        else:
            self.check(False,name,details)

    def wire(self,path,expected=None):
        stored=self.data(path)
        body=gzip.decompress(stored) if str(path).endswith('.gz') else stored
        self.check(expected is None or hash_bytes(body)==expected,'wire_hash',str(path))
        return json.loads(body),body

    def bound_payload(self,path,expected):
        stored=self.data(path)
        body=gzip.decompress(stored) if str(path).endswith('.gz') else stored
        self.check(expected in {hash_bytes(body),hash_bytes(stored)},'frozen_payload_hash',str(path))
        payload=json.loads(body)
        extra=payload.pop('extra_body',{})
        self.check(isinstance(extra,dict),'extra_body_object')
        for key,value in extra.items():
            self.check(key not in payload or payload[key]==value,'extra_body_unambiguous',key)
            payload[key]=value
        return payload

    def freeze(self):
        frozen=self.json(OUT/'freeze.json')
        plan=self.json(OUT/'plan.json')
        selection=self.json(OUT/'selection.json')
        plan_hash=self.sha(OUT/'plan.json')
        self.check(frozen['plan_sha256']==plan_hash,'freeze_plan_hash')
        self.check(frozen['selection_sha256']==self.sha(OUT/'selection.json')==plan['selection_sha256'],'freeze_selection_hash')
        self.check(frozen['reviewed72_sha256']==self.sha(DIAG/'reviewed72.jsonl'),'freeze_diagnostic72_hash')
        for path,expected in frozen['sources'].items():
            self.check(self.sha(path)==expected,'frozen_source_hash',path)
        self.check(frozen['original_run_freeze_sha256']==self.sha(OLD/'run_freeze.json'),'original_run_freeze_unchanged')
        snapshot=ROOT/'research/results/T022/provenance/baseline_snapshot.json'
        self.check(frozen['original_baseline_snapshot_sha256']==self.sha(snapshot),'baseline_snapshot_bound')
        protected=self.json(snapshot)
        for record in protected:
            self.check(self.sha(record['path'])==record['sha256'],'protected_old_artifact_unchanged',record['path'])
        self.check(frozen['evaluator_sha256']==plan['evaluator_sha256']==self.sha(ROOT/'evaluation/evaluate_responses.py'),'standing_evaluator_unchanged')
        self.check(len(plan['cases'])==36 and len(plan['jobs'])==72,'frozen_case_job_counts')
        self.check(plan['planned_new_generation_requests']==144 and plan['planned_maximum_new_completion_tokens']==589824,'planned_generation_budget')
        self.check(plan['config']['budgets']['max_generation_requests']==144 and plan['config']['budgets']['max_judge_requests']==72,'planned_physical_call_caps')
        self.summary['freeze']={'plan_sha256':plan_hash,'frozen_sources':len(frozen['sources']),'protected_old_files':len(protected)}
        return plan,selection,plan_hash

    def diagnostic(self):
        cohort=self.rows(OLD/'diagnostic/cohort.jsonl')
        freeze=self.json(OLD/'diagnostic/freeze.json')
        reviewed=self.rows(DIAG/'reviewed72.jsonl')
        inputs=self.json(DIAG/'inputs.json')
        self.check(len(cohort)==len(reviewed)==72,'fixed_diagnostic_count')
        self.check([r['sample_id'] for r in reviewed]==[r['sample_id'] for r in cohort]==freeze['selected_ids'],'fixed_diagnostic_order')
        self.check(self.sha(OLD/'diagnostic/cohort.jsonl')==freeze['cohort_sha256'],'original_diagnostic_cohort_hash')
        for record in inputs['source_files']:
            self.check(self.sha(record['path'])==record['sha256'],'diagnostic_input_source_hash',record['path'])
        packets={v['sample_id']:v for v in inputs['cases']}
        quotes=0
        for index,(case,review) in enumerate(zip(cohort,reviewed)):
            sid=case['sample_id'];record=packets[sid]
            self.check(review['cohort_index']==index and review['review_status']=='completed','review_order_status',sid)
            self.check(review['question']==case['input']['question'] and review['doc_id']==case['input']['doc_id'],'review_input_identity',sid)
            self.check(review['diagnostic_stratum']==case['diagnostic_stratum'],'original_diagnostic_stratum',sid)
            self.check(review['trace_sha256']==record['trace_sha256']==self.sha(record['trace_path']),'review_trace_hash',sid)
            self.check(review['pdf_sha256']==record['pdf_sha256']==self.sha(record['pdf_path']),'review_pdf_hash',sid)
            self.check(self.sha(record['packet_path'])==record['packet_sha256'],'review_packet_hash',sid)
            packet=self.json(record['packet_path'])
            self.check(packet['case']==case and packet['result']['input']==case['input'],'review_packet_original_case',sid)
            self.check(review['v2_score']==packet['score']['score'] and review['v2_execution_status']==packet['result']['execution_status'],'review_preserves_existing_judge',sid)
            trace=self.json(record['trace_path'])
            raw='\n'.join(str(v.get('raw_content') or '') for v in trace.get('trace',[]) if v['event']=='qa_raw')
            for item in review['raw_observations']:
                self.check(bool(item.get('quote')) and item['quote'] in raw,'exact_raw_observation_quote',sid)
                quotes+=1
            self.check(set(review['stages'])=={'find_pages','select_pages','read_facts','use_evidence'},'review_four_stages',sid)
            for evidence in review['original_evidence']:
                self.check(1<=evidence['page']<=packet['pdf']['page_count'] and evidence['text_or_visual_fact'] and evidence['source_locator'],'original_evidence_locator',sid)
                if evidence['verified_by']=='rendered_image':
                    self.check(Path(evidence['image_path']).is_file(),'original_evidence_image_exists',sid)
                    self.sha(evidence['image_path'])
        self.summary['diagnostic']={'cases':72,'exact_qa_raw_quotes':quotes,'order_and_strata_unchanged':True,
           'primary_failure_counts':dict(collections.Counter(r['primary_failure_stage'] for r in reviewed)),
           'note':'Mechanism records and source quotations are audited; factual correctness is not judged by this script.'}
        return reviewed

    def payloads(self,plan,selection,reviewed):
        import fitz
        cases={c['sample_id']:c for c in plan['cases']}
        self.check(len(cases)==36,'unique_case_identity')
        selected={c['sample_id']:c for c in selection['cases']}
        old={r['sample_id']:r for r in self.rows(OLD/'revision_v2/formal/sdp/results.jsonl')}
        jobs={j['job_id']:j for j in plan['jobs']}
        self.check(len(jobs)==72 and len({(j['sample_id'],j['arm']) for j in jobs.values()})==72,'unique_job_identity')
        pairs=collections.defaultdict(dict)
        frozen_payloads={}
        for job in jobs.values():
            pairs[job['sample_id']][job['arm']]=job
        prompts=plan['method_prompts']
        for sid,case in cases.items():
            self.check(all(case[k]==v for k,v in selected[sid].items()),'plan_selection_identity',sid)
            result=old[sid]
            self.check(digest(result)==case['baseline_result_sha256'],'preserved_baseline_result_binding',sid)
            actual={p for e in result.get('qa_inputs',[]) for p in e.get('pages_for_qa',[])} or set(result['pages_for_qa'])
            candidate=result['candidates'][0]['candidates']
            unread=list(dict.fromkeys(p for p in candidate if p not in actual))[:3]
            self.check(case['pages']==unread and 1<=len(unread)<=3 and not set(unread)&actual,'first_candidates_genuinely_unread',sid)
            self.check(set(pairs[sid])==set(ARMS),'complete_planned_pair',sid)
            trace=self.json(case['baseline_trace_path'])
            self.check(self.sha(case['baseline_trace_path'])==case['baseline_trace_sha256'],'pilot_original_trace_binding',sid)
            raws=[v['raw_content'] for v in trace['trace'] if v['event']=='qa_raw' and v.get('raw_content')]
            prior=raws[-1] if raws else '[No baseline QA raw returned.]'
            summary=json.loads(trace['retriever_messages'][0]['content']).get('document_summary','')
            self.check(hash_bytes(prior.encode())==case['baseline_raw_sha256'] and hash_bytes(summary.encode())==case['first_document_summary_sha256'],'pilot_raw_summary_bindings',sid)
            self.check(self.sha(case['pdf_path'])==case['pdf_sha256'],'pilot_pdf_identity',sid)
            texts=[];image_hashes=[]
            with fitz.open(case['pdf_path']) as pdf:
                self.check(len(case['page_images'])==len(unread),'one_image_per_unread_page',sid)
                for number,image in zip(unread,case['page_images']):
                    png=pdf[number-1].get_pixmap(dpi=150).tobytes('png')
                    self.check(number==image['page'] and hash_bytes(png)==image['sha256']==self.sha(image['path']),'pilot_physical_png_identity',sid)
                    image_hashes.append(hash_bytes(png))
                    texts.append(f'--- Physical page {number} text ---\n'+pdf[number-1].get_text())
            common=(f'Original question: {case["input"]["question"]}\n\nSaved navigation summary (may be incomplete):\n{summary}\n\nAdditional original physical pages: {unread}\n\n'+'\n\n'.join(texts))
            expected_merge=(f'Original question: {case["input"]["question"]}\n\nPreviously read physical pages: {result["pages_for_qa"]}\nPrior final answer (may be empty or wrong): {result["predicted_answer"]}\n\nPrior QA reading record (may be incomplete or wrong):\n{prior}\n\nAdditional physical pages read in the current step: {unread}\n\nAdditional reader record:\n{{SUPPLEMENT}}\n\nAnswer the original question using these reading records.')
            stage1=[];stage2=[]
            for arm in ARMS:
                job=pairs[sid][arm]
                self.check(job['pages']==unread and job['image_sha256']==image_hashes and job['split']==case['split'],'job_evidence_identity',job['job_id'])
                first=self.bound_payload(job['stage1_payload_path'],job['stage1_payload_sha256'])
                second=self.bound_payload(job['stage2_template_path'],job['stage2_template_sha256'])
                self.check(first['messages'][0]=={'role':'system','content':prompts['common_reader']},'shared_reader_system',job['job_id'])
                self.check(first['messages'][1]['content'][0]['text']==prompts[arm]+'\n\n'+common,'stage1_reconstructed_without_GT_annotations',job['job_id'])
                self.check(_images(first)==image_hashes,'stage1_inline_physical_images',job['job_id'])
                self.check(second['messages']==[{'role':'system','content':prompts['merge_system']},{'role':'user','content':expected_merge}],'stage2_reconstructed_without_GT_annotations',job['job_id'])
                for payload in (first,second):
                    self.payload_contract(payload,job)
                frozen_payloads[job['job_id']]={1:first,2:second}
                normalized=copy.deepcopy(first);normalized['messages'][1]['content'][0]['text']='TASK'
                stage1.append(normalized);stage2.append(second)
            self.check(stage1[0]==stage1[1] and stage2[0]==stage2[1],'only_stage1_task_differs',sid)
        reviewed_docs={r['doc_id'] for r in reviewed}
        reviewed_hashes={self.sha(ROOT/'data/MMLongBench/documents'/n) for n in reviewed_docs}
        confirm=[c for c in cases.values() if c['split']=='confirm']
        dev=[c for c in cases.values() if c['split']=='dev']
        self.check(len(confirm)==24 and len(dev)==12 and len({c['pdf_sha256'] for c in confirm})==24,'fixed_splits_unique_confirmation_PDFs')
        self.check(not {c['pdf_sha256'] for c in confirm}&reviewed_hashes,'confirmation_pdf_hash_disjoint_from_reviewed72')
        self.check(all(c['input']['doc_id'] not in {'mi_phone.pdf','dr-vorapptchapter1emissionsources-121120210508-phpapp02_95.pdf'} for c in cases.values()),'known_invalid_PDFs_excluded')
        self.check(not {c['sample_id'] for c in confirm}&set(selection['rule']['confirmation_excluded_prior_T020_and_T021pilot_ids']),'earlier_pilot_cases_excluded_from_confirmation')
        self.summary['payloads']={'cases':36,'jobs':72,'paired_templates_identical':36,'actual_unread_page_images_verified':sum(len(c['pages']) for c in cases.values()),
           'confirmation_unique_PDF_hashes':24,'reviewed_unique_PDF_hashes':len(reviewed_hashes),'overlap':0,'GT_annotations_injected':False}
        return cases,jobs,frozen_payloads

    def payload_contract(self,payload,job):
        self.check(payload['model']=='docmemo-model' and payload['max_tokens']==4096 and payload['temperature']==0,'actual_generation_model_budget',job['job_id'])
        self.check(payload['seed']==job['seed'] and payload['chat_template_kwargs']['enable_thinking'] is False and not payload.get('stream') and payload.get('n',1)==1,'actual_generation_seed_native_off',job['job_id'])

    def generation(self,plan_hash,cases,jobs,payloads):
        from src.t021_revision.response import extract_final
        events=self.rows(OUT/'requests.jsonl')
        starts=_index(events,'start');ends=_index(events,'end')
        self.check(set(ends)<=set(starts),'generation_end_has_start')
        self.complete(set(starts)==set(ends),'all_generation_requests_settled',{'starts':len(starts),'ends':len(ends)})
        self.check(len(starts)<=144,'actual_generation_request_cap')
        self.complete(len(starts)==len(ends)==144,'all_144_planned_generation_calls',{'starts':len(starts),'ends':len(ends)})
        results=self.rows(OUT/'results.jsonl')
        byjob={r['job_id']:r for r in results}
        self.check(len(byjob)==len(results) and set(byjob)<=set(jobs),'unique_known_result_jobs')
        self.complete(set(byjob)==set(jobs),'all_72_planned_result_jobs',len(byjob))
        grouped=collections.defaultdict(dict)
        for rid,start in starts.items():
            self.check(start['job_id'] in jobs and start['stage'] in (1,2),'known_generation_stage',rid)
            job=jobs[start['job_id']]
            self.check(all(start[k]==job[k] for k in ('job_id','sample_id','split','arm')) and start['plan_sha256']==plan_hash,'generation_journal_identity',rid)
            self.check(start['stage'] not in grouped[start['job_id']],'no_retried_generation_stage',start['job_id'])
            request,body=self.wire(start['request_path'],start['request_sha256'])
            self.check(hash_bytes(body)==start['payload_sha256'],'generation_payload_hash',rid)
            self.check(start['image_sha256']==_images(request),'journal_actual_image_hashes',rid)
            self.payload_contract(request,job)
            self.check(start['url']=='http://127.0.0.1:8047/v1/chat/completions' and start['max_tokens']==4096 and start['enable_thinking'] is False,'actual_endpoint_native_off',rid)
            physical={'start':start,'payload':request,'response':None,'end':ends.get(rid)}
            if rid in ends:
                end=ends[rid]
                self.check(all(end[k]==start[k] for k in ('request_id','job_id','sample_id','arm','split','stage','plan_sha256','payload_sha256','request_sha256','request_path')),'end_start_identity',rid)
                if end.get('response_path'):
                    response,_=self.wire(end['response_path'],end['response_sha256'])
                    physical['response']=response
                    self.check(end.get('usage')==response.get('usage'),'generation_wire_usage',rid)
                    choice=(response.get('choices') or [{}])[0]
                    raw=choice.get('message',{}).get('content') or ''
                    self.check(end.get('finish_reason')==choice.get('finish_reason') and end.get('raw_content_sha256')==hash_bytes(raw.encode()),'generation_response_raw_finish_binding',rid)
            grouped[start['job_id']][start['stage']]=physical
        stage_checks=0
        for jobid,stages in grouped.items():
            if 1 in stages:
                self.check(stages[1]['payload']==payloads[jobid][1],'actual_stage1_equals_frozen_payload',jobid)
            if 2 in stages:
                self.check(1 in stages and stages[1]['response'] is not None,'stage2_follows_stage1_response',jobid)
                raw=stages[1]['response']['choices'][0]['message']['content'] or ''
                second=_substitute(payloads[jobid][2],raw)
                self.check(stages[2]['payload']==second,'actual_stage2_embeds_own_stage1_raw_verbatim',jobid)
                stage_checks+=1
        for jobid,result in byjob.items():
            job=jobs[jobid];stages=grouped[jobid]
            self.check(all(result[k]==job[k] for k in ('sample_id','split','arm','job_id','seed')) and result['plan_sha256']==plan_hash,'generation_result_identity',jobid)
            self.complete(set(stages)=={1,2},'two_physical_calls_per_job',jobid)
            self.check(result['request_ids']==[stages[n]['start']['request_id'] for n in sorted(stages)] and result['calls']==len(stages),'result_request_ids_calls',jobid)
            stage_usage=[]
            for stage in sorted(stages):
                record=result[f'stage{stage}'];physical=stages[stage];end=physical['end']
                self.check(end is not None,'result_only_after_request_settled',jobid)
                raw=(physical['response'].get('choices') or [{}])[0].get('message',{}).get('content') or '' if physical['response'] else ''
                self.check(record['raw_content']==raw and record['request_id']==physical['start']['request_id'] and record['usage']==end.get('usage'),'stage_result_raw_usage_identity',jobid)
                self.check(record['image_sha256']==_images(physical['payload']),'stage_actual_image_metadata',jobid)
                self.check(record['request_sha256']==physical['start']['request_sha256'] and record['response_sha256']==end.get('response_sha256'),'stage_result_wire_identity',jobid)
                self.check(abs(record['http_seconds']-end['elapsed_seconds'])<1e-8,'stage_result_http_cost_identity',jobid)
                stage_usage.append(record['usage'])
            last=result.get('stage2') or {}
            parsed=extract_final(last.get('raw_content',''),finish_reason=last.get('finish_reason'))
            self.check(result['final_extraction']==parsed,'frozen_parser_replay',jobid)
            expected_status='success' if not result.get('error') and parsed['status']=='success' else 'failed'
            self.check(result['execution_status']==expected_status and result['predicted_answer']==(parsed['answer'] if not result.get('error') else ''),'parser_result_execution_status',jobid)
            totals=_usage(stage_usage)
            self.check(result['usage']==totals and all(result[k]==totals[k] for k in ('prompt_tokens','completion_tokens','unknown_usage_calls')),'per_job_token_totals',jobid)
            self.check(result['reading_pages']==len(job['pages']) and result['image_exposures']==sum(len(_images(v['payload'])) for v in stages.values()),'actual_page_image_cost_counts',jobid)
        checks=self.rows(OUT/'capacity_checks.jsonl')
        self.complete(len(checks)==144,'all_144_capacity_checks',len(checks))
        checked={}
        for check in checks:
            key=(check['job_id'],check['stage'])
            self.check(key not in checked and key[0] in jobs and key[1] in (1,2),'capacity_unique_known_stage',key)
            self.check(check['fits_context'] is True and check['status_code']==200 and check['context']==131072 and check['max_tokens']==4096,'capacity_contract',key)
            self.check(check['plan_sha256']==plan_hash and check['url']=='http://127.0.0.1:8047/tokenize' and check['generated_model_answers']==0,'capacity_identity_no_generation',key)
            response,_=self.wire(check['response_path'],check['response_sha256'])
            self.check(response['count']==check['prompt_tokens'] and type(response['count']) is int and response['count']+4096<=131072,'capacity_saved_token_count',key)
            if key[0] in grouped and key[1] in grouped[key[0]]:
                self.check(check['payload_sha256']==grouped[key[0]][key[1]]['start']['payload_sha256'],'capacity_exact_generated_payload',key)
                self.check(check['unix']+check['elapsed_seconds']<=grouped[key[0]][key[1]]['start']['started_unix']+.01,'capacity_precedes_generation',key)
            checked[key]=check
        for jobid,stages in grouped.items():
            for stage in stages:
                self.check((jobid,stage) in checked,'generation_has_prior_capacity_check',(jobid,stage))
        usage=_usage([v.get('usage') for v in ends.values()])
        result_usage=_usage([{'prompt_tokens':r['usage']['prompt_tokens'],'completion_tokens':r['usage']['completion_tokens'],'total_tokens':r['usage']['total_tokens']} for r in results])
        if set(byjob)==set(jobs):
            self.check(usage['prompt_tokens']==result_usage['prompt_tokens'] and usage['completion_tokens']==result_usage['completion_tokens'] and usage['total_tokens']==result_usage['total_tokens'] and usage['unknown_usage_calls']==sum(r['usage']['unknown_usage_calls'] for r in results),'global_result_ledger_token_totals')
            self.check(abs(sum(r['model_http_seconds'] for r in results)-sum(v.get('elapsed_seconds',0) for v in ends.values()))<1e-6,'global_result_ledger_http_cost_totals')
        self.summary['generation']={'planned_jobs':72,'completed_jobs':len(results),'physical_starts':len(starts),'physical_ends':len(ends),'capacity_checks':len(checks),
            'stage2_verbatim_insertions_verified':stage_checks,'usage':usage,'http_seconds':sum(v.get('elapsed_seconds',0) for v in ends.values()),
            'failed_jobs':sum(r['execution_status']=='failed' for r in results),'length_responses':sum(v.get('finish_reason')=='length' for v in ends.values())}
        return byjob

    def grades(self,plan_hash,cases,jobs,results):
        from evaluation.evaluate_responses import process_item,normalize_pages
        scores=self.rows(OUT/'scores.jsonl')
        bykey={(r['sample_id'],r['arm']):r for r in scores}
        expected={(j['sample_id'],j['arm']) for j in jobs.values()}
        resultkey={(r['sample_id'],r['arm']):r for r in results.values()}
        self.check(len(bykey)==len(scores) and set(bykey)<=expected,'unique_known_pilot_scores')
        self.complete(set(bykey)==expected,'all_72_pilot_scores',len(scores))
        journal=self.rows(OUT/'judge_requests.jsonl')
        starts=_index(journal,'request_start');ends=_index(journal,'request_end')
        self.check(set(ends)<=set(starts) and len(starts)<=72,'judge_physical_budget_and_identity')
        self.complete(set(starts)==set(ends),'judge_requests_settled',{'starts':len(starts),'ends':len(ends)})
        allowed_labels={f'T022:{plan_hash}:{r["sample_id"]}:{digest({"prediction":r["predicted_answer"]})}' for r in results.values() if r['execution_status']=='success'}
        self.check(len({v['label'] for v in starts.values()})==len(starts),'no_retried_judge_labels')
        for rid,start in starts.items():
            self.check(start['label'] in allowed_labels,'judge_request_belongs_to_saved_success',rid)
            payload=start['payload']
            self.check(digest(payload)==start['payload_sha256'] and start['sdk_max_retries']==0,'judge_payload_hash_no_retries',rid)
            self.check(payload['model']=='gpt-6-luna' and payload['temperature']==0 and payload['max_tokens']==512,'actual_standing_judge_config',rid)
        exact={(c['input']['doc_id'],c['input']['question'],normalize_pages(c['input'].get('evidence_pages',[]))):c['input'] for c in cases.values()}
        byq=collections.defaultdict(list)
        for c in cases.values():byq[c['input']['doc_id'],c['input']['question']].append(c['input'])
        bylabel={v['label']:v for v in starts.values()}
        reused=0;raw_replayed=0;overlays=0;unresolved=0
        for key,score in bykey.items():
            case=cases[key[0]];result=resultkey[key]
            fp=digest({'sample_id':key[0],'arm':key[1],'split':result['split'],'input':case['input'],
                       'predicted_answer':result['predicted_answer'],'execution_status':result['execution_status']})
            self.check(score['generation_fingerprint']==fp and score['plan_sha256']==plan_hash and score['input_sha256']==digest(case['input']),'score_generation_full_identity',key)
            self.check(score['evaluator_sha256']==self.sha(ROOT/'evaluation/evaluate_responses.py') and score['judge_model']=='gpt-6-luna' and score['judge_max_tokens']==512 and score['judge_temperature']==0 and score['add_notanswerable'] is True,'score_standing_evaluator_config',key)
            self.check(score['predicted_answer']==result['predicted_answer'] and score['execution_status']==result['execution_status'],'score_prediction_status',key)
            if result['execution_status']=='failed':
                self.check(score['execution_failure'] is True and score['score']==0 and score['raw_result'] is None and score['unresolved_judge'] is False and score['judgment_source']['kind']=='execution_failure_zero','execution_failure_zero_overlay',key)
                overlays+=1;continue
            if score['unresolved_judge']:
                unresolved+=1
                self.complete(False,'resolved_successful_generation_judgment',key)
                continue
            self.check(not score['execution_failure'] and not score['judge_truncated'],'successful_score_not_failed_or_truncated',key)
            raw=score['raw_result'];sample=case['input']
            self.check(_valid_judgment(raw),'valid_recorded_raw_judgment',key)
            self.check(all(raw.get(k)==sample[v] for k,v in [('doc_id','doc_id'),('question','question'),('ground_truth','answer')]) and raw['predicted_answer']==result['predicted_answer'] and tuple(raw.get('evidence_pages',[]))==tuple(sample.get('evidence_pages',[])),'raw_judgment_exact_case_answer',key)
            self.check(score['score']==score['raw_judge_score']==raw['score'],'reported_score_preserves_raw_judgment',key)
            label=f'T022:{plan_hash}:{key[0]}:{digest({"prediction":result["predicted_answer"]})}'
            if label in bylabel:
                start=bylabel[label];end=ends.get(start['request_id'])
                self.check(end is not None and end.get('success') is True,'successful_physical_judge_source',key)
                replay=SavedJudge(self,start,end)
                with contextlib.redirect_stdout(io.StringIO()):
                    reconstructed=process_item({'input':sample,'final_answer':result['predicted_answer'],'processed_response':result['predicted_answer']},replay,'gpt-6-luna',exact,byq,512,0.,True)
                self.check(reconstructed==raw and replay.calls==1,'unchanged_evaluator_replay_from_saved_response',key)
                self.check(end['response']['choices'][0]['finish_reason']!='length','saved_judge_not_truncated',key)
                raw_replayed+=1
            else:
                source=score['judgment_source']
                self.check(source['kind']=='T021_v2_exact_same_case_answer','explicit_old_judgment_reuse_source',key)
                path=resolve(source['path']);self.check(self.sha(path)==source['file_sha256'],'reused_old_score_file_hash',key)
                prior=self.rows(path)[source['line']-1]
                self.check(prior['sample_id']==key[0] and prior['raw_result']==raw and digest(raw)==source['raw_result_sha256'] and prior['predicted_answer']==result['predicted_answer'],'reused_same_case_same_answer_raw',key)
                self.check(prior['execution_status']=='success' and not prior.get('execution_failure') and prior.get('unresolved_judge') is False and not prior.get('judge_truncated') and prior['score']==raw['score'],'reused_raw_not_failure_overlay',key)
                self.check(prior['judge_model']=='gpt-6-luna' and prior['judge_max_tokens']==512 and prior['judge_temperature']==0 and prior['add_notanswerable'] is True and prior['evaluator_sha256']==score['evaluator_sha256'],'reused_raw_same_judge_contract',key)
                self.check(self.sha(source['results_path'])==source['results_sha256'],'reused_original_generation_file_hash',key)
                reused+=1
        self.summary['scores']={'score_rows':len(scores),'unresolved':unresolved,'execution_failure_overlays':overlays,'saved_response_evaluator_replays':raw_replayed,
            'historical_exact_raw_reuses':reused,'physical_judge_starts':len(starts),'physical_judge_ends':len(ends),
            'usage':_usage([(v.get('response') or {}).get('usage') for v in ends.values()]),
            'note':'This audit verifies the recorded standing judge and its unchanged evaluator; it never supplies an independent correctness score.'}

    def runtime(self):
        record=self.json(OUT/'server.json') if (OUT/'server.json').exists() else None
        completion=self.json(OUT/'runtime_completion.json') if (OUT/'runtime_completion.json').exists() else None
        sessions=self.rows(OUT/'server_sessions.jsonl')
        old=self.json(OLD/'server.json')
        if record:
            expected=list(old['command']);expected[expected.index('--port')+1]='8047'
            self.check(record['command']==expected and record['gpu']==2 and record['port']==8047,'runtime_only_port_changed_owned_gpu2')
        self.complete(record is not None and record.get('state')=='released' and completion is not None and completion.get('live') is False,'own_runtime_released')
        if completion and record:
            self.check(completion['session']==record,'runtime_completion_session_identity')
            self.check(_proc_identity(record['pid'])!= {k:record[k] for k in ('start_ticks','pgid','command')},'owned_service_process_not_live')
        occupied=sum(v['occupied_seconds'] for v in sessions)
        self.check(occupied<=10800,'cumulative_GPU_service_budget',occupied)
        if completion:self.check(abs(completion['cumulative_seconds']-occupied)<1e-6,'runtime_cumulative_accounting')
        try:
            gpu=subprocess.check_output(['nvidia-smi','--id=2','--query-gpu=index,memory.used,utilization.gpu','--format=csv,noheader,nounits'],text=True,timeout=10).strip()
            fields=[int(v.strip()) for v in gpu.split(',')]
            self.check(fields[0]==2,'only_gpu2_queried')
            self.complete(fields[1]<1000 and fields[2]<5,'gpu2_observed_released',{'memory_MiB':fields[1],'utilization_percent':fields[2]})
        except (OSError,subprocess.SubprocessError) as exc:
            gpu=repr(exc);self.complete(False,'gpu2_current_state_available',gpu)
        self.summary['runtime']={'state':record.get('state') if record else None,'sessions':len(sessions),'occupied_seconds':occupied,
          'runtime_completion_live':completion.get('live') if completion else None,'gpu2_observation':gpu,'other_GPUs_touched':False}


def _images(payload):
    result=[]
    for message in payload.get('messages',[]):
        if not isinstance(message.get('content'),list):continue
        for part in message['content']:
            if part.get('type')=='image_url':
                url=part['image_url']['url']
                if not url.startswith('data:') or ';base64,' not in url:raise ValueError('Non-frozen remote image')
                result.append(hash_bytes(base64.b64decode(url.split(';base64,',1)[1],validate=True)))
    return result


def _substitute(template,raw):
    result=copy.deepcopy(template);count=0
    for message in result['messages']:
        content=message.get('content')
        if isinstance(content,str):
            count+=content.count('{SUPPLEMENT}');message['content']=content.replace('{SUPPLEMENT}',raw)
        elif isinstance(content,list):
            for part in content:
                if part.get('type')=='text':
                    count+=part.get('text','').count('{SUPPLEMENT}');part['text']=part.get('text','').replace('{SUPPLEMENT}',raw)
    if count!=1:raise ValueError('Stage2 marker is not unique')
    return result


def _index(events,event):
    rows=[v for v in events if v['event']==event]
    result={v['request_id']:v for v in rows}
    if len(result)!=len(rows):raise ValueError('Duplicate physical '+event)
    return result


def _usage(usages):
    result={'prompt_tokens':0,'completion_tokens':0,'total_tokens':0,'unknown_usage_calls':0}
    for usage in usages:
        if not isinstance(usage,dict) or usage.get('prompt_tokens') is None or usage.get('completion_tokens') is None:
            result['unknown_usage_calls']+=1;continue
        result['prompt_tokens']+=usage['prompt_tokens'];result['completion_tokens']+=usage['completion_tokens']
        result['total_tokens']+=usage.get('total_tokens',usage['prompt_tokens']+usage['completion_tokens'])
    return result


def _valid_judgment(raw):
    if not isinstance(raw,dict) or raw.get('error'):return False
    try:value=json.loads(raw['explanation']).get('binary_correctness')
    except (ValueError,TypeError,KeyError,AttributeError):return False
    return type(value) in (int,float) and value in (0,1) and raw.get('score')==value


def _object(value):
    if isinstance(value,dict):return SimpleNamespace(**{k:_object(v) for k,v in value.items()})
    if isinstance(value,list):return [_object(v) for v in value]
    return value


class SavedJudge:
    def __init__(self,audit,start,end):self.audit,self.start,self.end,self.calls=audit,start,end,0
    def create(self,**kwargs):
        self.audit.check(digest(kwargs)==digest(self.start['payload']),'saved_judge_prompt_payload_exact')
        self.calls+=1
        return _object(self.end['response'])


def _proc_identity(pid):
    try:
        text=Path(f'/proc/{pid}/stat').read_text().rsplit(')',1)[1].split()
        if text[0]=='Z':return None
        import os
        return {'start_ticks':int(text[19]),'pgid':os.getpgid(pid),
                'command':Path(f'/proc/{pid}/cmdline').read_bytes().decode().split('\0')[:-1]}
    except (OSError,ValueError):return None


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--allow-partial',action='store_true')
    parser.add_argument('--no-write',action='store_true')
    args=parser.parse_args()
    audit=Audit(args.allow_partial);error=None
    try:
        plan,selection,plan_hash=audit.freeze()
        reviewed=audit.diagnostic()
        cases,jobs,payloads=audit.payloads(plan,selection,reviewed)
        results=audit.generation(plan_hash,cases,jobs,payloads)
        audit.grades(plan_hash,cases,jobs,results)
        audit.runtime()
    except Exception as exc:
        error=repr(exc)
    status='failed' if error else 'partial' if audit.incomplete else 'passed'
    result={'version':'T022_independent_audit_v1','status':status,'allow_partial':args.allow_partial,
      'unix':time.time(),'audit_source_sha256':hash_bytes(Path(__file__).read_bytes()),'error':error,
      'checks':audit.checks,'incomplete':audit.incomplete,'summary':audit.summary,
      'new_model_calls':0,'new_judge_calls':0,'existing_artifacts_modified':False}
    inputs={'audit_source_sha256':result['audit_source_sha256'],'status':status,'files':[
        {'path':str(path),'sha256':value['sha256'],'bytes':len(value['bytes'])}
        for path,value in sorted(audit.snapshots.items(),key=lambda pair:str(pair[0]))]}
    if not args.no_write:
        name='audit_partial.json' if args.allow_partial else 'audit.json'
        input_name='report_inputs_partial.json' if args.allow_partial else 'report_inputs.json'
        (OUT/name).write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
        (OUT/input_name).write_text(json.dumps(inputs,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k not in ('checks',)},ensure_ascii=False,indent=2))
    if error:raise SystemExit(1)


if __name__=='__main__':main()
