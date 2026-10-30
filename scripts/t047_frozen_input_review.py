"""Read-only last-gate review. No network/model constructors or freeze actions."""
import base64
import builtins
from contextlib import redirect_stdout
from copy import deepcopy
import hashlib
import io
import json
from pathlib import Path
import sys
import time

ROOT=Path('/home/yzx/doct/mpdoc-lab');sys.path.insert(0,str(ROOT))
from src.t047 import common as c,prepare as p,grade as g,runner as runner,prompts

def require(value,message):
    if not value:raise ValueError(message)

def note(stage,**details):print(json.dumps(dict(stage=stage,**details)),flush=True)

began=time.time();out=c.OUT
require((out/'freeze.json').exists(),'Await the complete immutable freeze; this review does not create it')
require(not any((out/name).exists() for name in ('generation_requests.jsonl','judge_requests.jsonl','workflow_started.json')),'Last-gate review must precede first workflow/model/judge request')
opened=set();denied=[]
original_open,original_io_open,original_path_open=builtins.open,io.open,Path.open
forbidden_root=c.ART/'private';forbidden_old=Path('/home/yzx/doct/artifacts/T045/cases.jsonl')
def trace_open(fn):
    def traced(file,*args,**kwargs):
        if not isinstance(file,int):
            path=Path(file).resolve()
            opened.add(str(path))
            if path==forbidden_old or path==forbidden_root or forbidden_root in path.parents:
                denied.append(str(path));raise ValueError('Public-only loader attempted a forbidden private/GT read: '+str(path))
        return fn(file,*args,**kwargs)
    return traced
def traced_path_open(self,*args,**kwargs):
    path=self.resolve();opened.add(str(path))
    if path==forbidden_old or path==forbidden_root or forbidden_root in path.parents:
        denied.append(str(path));raise ValueError('Public-only Path.open attempted forbidden private/GT read: '+str(path))
    return original_path_open(self,*args,**kwargs)
builtins.open=trace_open(original_open);io.open=trace_open(original_io_open);Path.open=traced_path_open
try:public_plan,ph,public=c.load_frozen(public_only=True)
finally:builtins.open=original_open;io.open=original_io_open;Path.open=original_path_open
require(not denied,'Public-only footprint touched private data')
require({str((out/name).resolve()) for name in ('plan.json','public_freeze.json')}<=opened and len(opened)>2,'Public IO trace did not capture the actual frozen manifest reads')
note('public_loader_passed',plan_sha256=ph,unique_actual_read_paths=len(opened),seconds=round(time.time()-began,2))
plan,private_ph,private_public=c.load_frozen()
require(private_ph==ph and c.digest(public)==c.digest(private_public),'Public and private loader identity/cohort differ')
require(set(public_plan['artifacts']).isdisjoint({'truth_cases','reference_cases','reference_generation_requests','reference_judge_requests','original_cases'}),'Private artifact spec escaped into public plan')
require(plan['model']=='Qwen3.5-9B' and list(plan['arms'])==list(c.ARMS),'Frozen arms/backbone differ')
require(plan['context_tokens']==131072 and plan['max_output_tokens']==16384 and plan['enable_thinking'] is False and plan['n']==1,'Frozen generation budget differs')
require(plan['limits']==dict(generation_http=332,per_case_per_arm_generation_http=1,judge_http=400),'Frozen finite request limits differ')
require(plan['deadline_unix']==min(plan['frozen_unix']+21600,1793310344),'Frozen finite deadline differs')
require(plan['evaluator_sha256']==g.EVALUATOR_SHA==c.sha(ROOT/'evaluation/evaluate_responses.py'),'Standing evaluator hash differs')
truths=g.index_cases(c.rows(plan['artifacts']['truth_cases']['path']),'truth');refs=g.index_cases(c.rows(plan['artifacts']['reference_cases']['path']),'references')
original=g.index_cases(c.rows(plan['artifacts']['original_cases']['path']),'original cases');public_refs=g.index_cases(c.rows(plan['artifacts']['reference_public_generations']['path']),'public refs')
require(list(truths)==list(refs)==list(original)==[row['sample_id'] for row in public],'Frozen 166-case identity/order differs')
require(len(public)==166 and sum(row['split']=='interface' for row in public)==6 and sum(row['split']=='formal' for row in public)==160,'Frozen cohort/split differs')
ctx={(r['sample_id'],r['arm']):r for r in c.rows(plan['artifacts']['context_preflight']['path'])}
require(len(ctx)==332,'Actual frozen context checks do not cover all 332 requests')
source_events=c.rows(plan['artifacts']['reference_generation_requests']['path']);starts,ends=p.index_events(source_events)
judge_events=c.rows(plan['artifacts']['reference_judge_requests']['path']);mapping=p.judge_mapping(judge_events);functions=p.evaluator_functions()
from transformers import AutoTokenizer
tokenizer=AutoTokenizer.from_pretrained(plan['model_path'],local_files_only=True,trust_remote_code=True)
checked=0;failure_overlays=0;actual_judge_paths=set();source_requests=set();target_paths=set();maximum_context=0;maximum_pages=0;source_variants={}
for index,case in enumerate(public):
    sid=case['sample_id'];true,old=truths[sid],original[sid]
    inp={key:true['input'][key] for key in ('doc_id','question')}
    require(case['input_sha256']==c.digest(inp) and all(case.get(k)==v for k,v in inp.items()),'Public input is not question/docid-only')
    require(c.digest(true['input'])==c.digest(old['input']) and all(case[k]==true[k]==old[k] for k in ('sample_id','split','pdf_sha256')),'Original private case binding differs')
    require(case['seed']==20261028047+old['dataset_index'],'Frozen per-case seed differs')
    entries=g.reference_entries(true,refs[sid]);by_arm={entry['generation']['arm']:entry['generation'] for entry in entries}
    require(set(case['target_payloads'])==set(c.ARMS),'Missing or extra target arm')
    candidates,binding=p.candidate_projection(sid,by_arm)
    require(case['candidates']==candidates and refs[sid]['candidate_source_binding']==binding,'Candidates/order differ from fixed source projection')
    expected_images={};costs=[];prompt_counts={};overview=None
    for entry in entries:
        arm=entry['generation']['arm'];generation=entry['generation'];provenance=entry['reference_provenance']
        require(provenance['original_generation_sha256']==c.digest(generation) and provenance['original_judgment_sha256']==c.digest(entry['judgment']),'Complete private original reference SHA differs')
        projection=p.public_reference_generation(generation)
        require(public_refs[sid]['references'][arm]==projection and case['reference_public_sha256'][arm]==projection['projection_sha256'],'Public reference projection/full-private separation differs')
        cost,qa,pairs=p.reference_wires(old,generation,starts,ends);costs.append(cost)
        qa_pair=next((start,end,body) for start,end,body in pairs if start['stage']=='qa')
        source_requests.update(start['request_id'] for start,_,_ in pairs)
        prompt_counts[arm]=qa_pair[2]['usage']['prompt_tokens']
        proof=provenance['original_qa_reconstruction']
        require(proof['pages']==generation['pages_for_qa'] and proof['content_sha256']==c.digest(qa['messages'][0]['content']),'Actual original-reader content proof differs')
        images=p.image_parts(qa,generation['pages_for_qa'])
        require(proof['image_sha256']==[hashlib.sha256(images[page]).hexdigest() for page in generation['pages_for_qa']],'Actual original-reader PNG proof differs')
        for page,image in images.items():
            if page in expected_images:require(expected_images[page]==image,'Same-case source PNG overlap differs')
            expected_images[page]=image;source_variants.setdefault((case['pdf_sha256'],page),set()).add(hashlib.sha256(image).hexdigest())
        if arm=='A_sd':
            nav=next(body for start,_,body in pairs if start['stage']=='navigation')
            choice=nav['choices'][0]
            from src.t029.bridge import parse_navigation
            requested,full_overview=parse_navigation(choice['message'].get('content') or '',0,choice.get('finish_reason'))
            require(proof['requested_pages']==requested,'Original requested-page proof differs')
            overview=full_overview[:4000]
        else:require(proof['requested_pages']==generation['pages_for_qa'],'Original C2 page proof differs')
        raw,judge_proof=p.prove_judgment(old,generation,entry['judgment'],mapping,functions)
        require(c.digest(raw)==c.digest(entry.get('raw_judgment')),'Frozen private raw judgment differs from actual evaluator replay')
        failure_overlays+=int(raw is None)
        actual_judge_paths.update(row['request']['path'] for row in judge_proof if row['event']=='start')
        checked+=1
    require(case['overview']==overview and len(overview)<=4000,'Generated overview source/truncation differs')
    require(case['reference_cost']==p.sum_cost(costs) and case['reference_cost']['calls']==3,'Historical three-call attribution differs')
    pages=sorted(expected_images);require(case['selected_reader_pages']==pages and len(pages)<=30,'Actual source page union differs')
    maximum_pages=max(maximum_pages,len(pages));normalized=[]
    for arm in c.ARMS:
        spec=case['target_payloads'][arm]['spec'];target_paths.add(spec['path']);payload=c.read_wire(spec)
        runner.validate_payload(payload,case,arm)
        require(c.digest(payload)==case['target_payloads'][arm]['sha256'],'Actual target payload differs from its frozen SHA')
        content=payload['messages'][0]['content']
        require(content[0]==dict(type='text',text=prompts.prompt_text(arm,case)),'Actual target prompt differs from reviewed common conditions/organization')
        target_images=p.image_parts(payload,pages);require(target_images==expected_images,'A target PNG changed from its actual source wire variant')
        text='\n'.join(part['text'] for part in content if part['type']=='text')
        context=p.context_bound(tokenizer,text,prompt_counts)
        require(ctx[sid,arm]==dict(sample_id=sid,arm=arm,**context),'Frozen context bound does not match actual prompt/source usage')
        maximum_context=max(maximum_context,context['conservative_total_upper_bound'])
        normalized_payload=deepcopy(payload);normalized_payload['messages'][0]['content'][0]['text']='<verified common prompt; arm organization removed>'
        normalized.append(c.digest(normalized_payload))
    require(normalized[0]==normalized[1],'Arms differ in images/captions/seed/decoding/budget or another non-prompt field')
    if (index+1)%20==0:note('actual_payload_and_reference_review',cases=index+1,references=checked,seconds=round(time.time()-began,2))
require(checked==332 and len(target_paths)==332,'Actual target/reference coverage incomplete')
require(all(len(list((c.ART/'payloads'/arm).glob('*.json.gz')))==166 for arm in c.ARMS),'Unexpected target payload file count')
require(not any((out/name).exists() for name in ('generation_requests.jsonl','judge_requests.jsonl','workflow_started.json')),'A workflow/request started before last-gate review completed')
review_dir=Path('/home/yzx/doct/artifacts/T047_review');review_dir.mkdir(exist_ok=True)
paths_file=review_dir/(ph+'_public_open_paths.json');paths_file.write_text(json.dumps(sorted(opened),ensure_ascii=False,indent=2)+'\n')
receipt=dict(experiment='T047',status='PASS',scope='Completed actual frozen-input review before first request; no answer-quality comparison',unix=time.time(),plan_sha256=ph,model_api_calls=0,judge_api_calls=0,service_actions=0,freeze_actions=0,
 public_private_loaders=dict(both_passed=True,same_plan_and_public_cases=True,public_only_actual_read_paths=len(opened),forbidden_reads=denied,trace=dict(path=str(paths_file),sha256=c.sha(paths_file)),private_artifact_specs_absent_from_public_plan=True),
 cohort=dict(cases=166,interface=6,formal=160,target_payloads=332,reference_results_and_labels=checked,known_execution_failure_overlays=failure_overlays,distinct_actual_judge_requests_replayed=len(actual_judge_paths),actual_source_generation_requests=len(source_requests)),
 paired_input_contract=dict(same_candidates=True,same_actual_png_bytes_and_order=True,same_unverified_overview=True,same_seed_and_decoding_and_budget=True,only_reviewed_prompt_organization_differs=True,original_wire_png_variants_preserved=True,multi_variant_physical_pdf_pages=sum(len(v)>1 for v in source_variants.values()),max_pages=maximum_pages),
 context=dict(actual_frozen_checks=332,max_conservative_total_upper_bound=maximum_context,context_tokens=131072,exact_processor_tokenization=False),
 frozen_manifests={str(out/name):c.sha(out/name) for name in ('plan.json','freeze.json','public_freeze.json')},
 reviewed_source_sha256={str(Path(__file__)):c.sha(__file__),str(ROOT/'src/t047/common.py'):c.sha(ROOT/'src/t047/common.py'),str(ROOT/'src/t047/prepare.py'):c.sha(ROOT/'src/t047/prepare.py'),str(ROOT/'src/t047/prompts.py'):c.sha(ROOT/'src/t047/prompts.py'),str(ROOT/'src/t047/runner.py'):c.sha(ROOT/'src/t047/runner.py'),str(ROOT/'evaluation/evaluate_responses.py'):c.sha(ROOT/'evaluation/evaluate_responses.py')},
 limitations=['This CPU review does not establish accuracy, novelty, causal attribution, or SOTA.', 'The context check is a conservative bound, not exact multimodal processor tokenization.', 'This review reuses frozen pure helpers and verifies actual schemas/hashes/receipts. It does not independently reimplement every original renderer or grader.', 'Old source PNG variants remain distinct; no current-package observation is used to invent a historical version hash.'],seconds=time.time()-began)
path=out/'independent_frozen_input_review.json';require(not path.exists(),'Preserve an existing frozen-input review; do not overwrite');c.save(path,receipt)
note('review_complete',path=str(path),sha256=c.sha(path),references=checked,payloads=len(target_paths),seconds=round(time.time()-began,2))
