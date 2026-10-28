"""Freeze actual sources/resources before the first scientific request."""
from __future__ import annotations
import json
from pathlib import Path
import subprocess
import time
from src.t045.common import ROOT,ART,OUT,immutable,rows,sha,save

def main():
    cases=rows(ART/'cases.jsonl');selection=json.loads((OUT/'selection.json').read_text())
    preparation=json.loads((OUT/'input_preparation.json').read_text())
    plan=dict(experiment='T045',version=1,cases_path=str(ART/'cases.jsonl'),cases_sha256=sha(ART/'cases.jsonl'),
        arms=['A_sd','B_doclens','C_hybrid','D_docpilot','E_plain','F_context'],
        formal_questions=160,interface_questions=6,model='Qwen3.5-9B',model_alias='docmemo-model',
        model_path='/home/yzx/doct/artifacts/models/Qwen3.5-9B',endpoint='http://127.0.0.1:8045/v1',
        max_output_tokens=16384,context_tokens=131072,enable_thinking=False,max_steps=16,
        max_llm_calls=64,max_calls_per_sample=64,max_generation_requests=9000,max_judge_requests=2200,
        deadline_unix=int(time.time()+36*3600),seed=20261028,
        doclens=dict(phase1_candidate_num=8,phase2_candidate_num=8,temperature=.7),
        judge=dict(model='gpt-6-luna',max_tokens=512,temperature=0,add_notanswerable=True),
        primary_comparison='F_context minus E_plain',
        design='internal development; native system cost comparison; equal-source equal-character paired cards',
        model_change_allowed=False,automatic_full1091_or_training=False)
    if (OUT/'plan.json').exists():
        plan=json.loads((OUT/'plan.json').read_text())
    immutable(OUT/'plan.json',plan)
    source_paths=[p for p in (ROOT/'src/t045').glob('*.py') if p.name not in ('analysis.py','test_analysis.py')]
    source_paths += [ROOT/p for p in ['src/t029/bridge.py','src/t029/runner.py','src/t021/doclens.py',
        'src/t021_revision/response.py','src/t039/headroom_retrieve.py','src/t039/mine.py',
        'prompts/page_retrieval_prompt.txt','prompts/doc_qa_prompt.txt','evaluation/evaluate_responses.py',
        'scripts/t045_serve.py','scripts/t045_study.py','research/protocols/T045_fixed_backbone_methods.md']]
    from src.t021.doclens import SOURCE_FILES,DEFAULT_OFFICIAL_ROOT,inspect_resources
    source_paths += [DEFAULT_OFFICIAL_ROOT/p for p in SOURCE_FILES]
    upstream=ART/'upstream/DocPilot'
    source_paths += list((upstream/'app').rglob('*.py'))
    sources={str(p):sha(p) for p in source_paths}
    # Before any request, refresh executable bindings without re-reading GBs of
    # unchanged prepared source media. Every sample rechecks its actual assets.
    if (OUT/'freeze.json').exists():
        if rows(OUT/'generation_requests.jsonl'):raise ValueError('Cannot refreeze after a scientific request')
        prior=json.loads((OUT/'freeze.json').read_text())
        if prior['plan_sha256']!=sha(OUT/'plan.json'):raise ValueError('Cannot change the existing plan')
        if 'case_resources' not in prior:
            case_resources={}
            for case in cases:
                doc=case['input']['doc_id'];docdir=str(Path('/home/yzx/doct/artifacts/DocLens/data/MMLongBenchDoc/documents')/Path(doc).stem)+'/'
                text=str(ROOT/'data/MMLongBench/text_doc'/doc.replace('.pdf','.txt'))
                case_resources[case['sample_id']]={p:h for p,h in prior['resources'].items() if p in (case['pdf_path'],case['summary_path'],text) or p.startswith(docdir)}
            prior['case_resources']=case_resources
        archive=OUT/'prelaunch'/('freeze_'+sha(OUT/'freeze.json')+'.json')
        archive.parent.mkdir(parents=True,exist_ok=True);archive.write_bytes((OUT/'freeze.json').read_bytes())
        save(OUT/'freeze.json',dict(prior,sources=sources))
        print(json.dumps({'plan_sha256':prior['plan_sha256'],'refreshed_sources':len(sources),'resources':len(prior['resources'])}))
        return
    resources=dict(selection['resources']);absent=[];case_resources={}
    seen=set()
    for case in cases:
        doc=case['input']['doc_id']
        if doc in seen:continue
        seen.add(doc)
        text=ROOT/'data/MMLongBench/text_doc'/doc.replace('.pdf','.txt')
        if text.exists():resources[str(text)]=sha(text)
        else:absent.append(str(text))
        record=inspect_resources({'input':{'doc_id':doc,'question':'resource inspection only'}})
        if not record['ready']:raise ValueError('Missing frozen DocLens resources')
        for page in record['page_resources']:
            for value in [page['image_path'],page['markdown_path'],*page['crop_paths']]:
                resources[value]=sha(value)
    for case in cases:
        doc=case['input']['doc_id'];docdir=str(Path('/home/yzx/doct/artifacts/DocLens/data/MMLongBenchDoc/documents')/Path(doc).stem)+'/'
        text=str(ROOT/'data/MMLongBench/text_doc'/doc.replace('.pdf','.txt'))
        case_resources[case['sample_id']]={p:h for p,h in resources.items() if p in (case['pdf_path'],case['summary_path'],text) or p.startswith(docdir)}
    resources.update(preparation['resources'])
    modelpath=Path(plan['model_path'])
    for name in ('config.json','model.safetensors.index.json','tokenizer_config.json','preprocessor_config.json'):
        path=modelpath/name
        if path.exists():resources[str(path)]=sha(path)
    frozen=dict(plan_sha256=sha(OUT/'plan.json'),sources=sources,resources=resources,
        prepared_resources=preparation['resources'],absent_paths=absent,case_resources=case_resources,
        evaluator_sha256=sha(ROOT/'evaluation/evaluate_responses.py'),
        selected_resources_count=len(resources),selection_sha256=sha(OUT/'selection.json'),
        generation_started=False,upstream_docpilot_commit=subprocess.check_output(
            ['git','-C',str(upstream),'rev-parse','HEAD'],text=True).strip())
    if (OUT/'freeze.json').exists() and json.loads((OUT/'freeze.json').read_text())!=frozen:
        if rows(OUT/'generation_requests.jsonl'):raise ValueError('Cannot refreeze after a scientific request')
        old=OUT/'freeze.json';archive=OUT/'prelaunch'/('freeze_'+sha(old)+'.json')
        archive.parent.mkdir(parents=True,exist_ok=True);archive.write_bytes(old.read_bytes())
        save(old,frozen)
    else:immutable(OUT/'freeze.json',frozen)
    print(json.dumps({'plan_sha256':frozen['plan_sha256'],'sources':len(sources),'resources':len(resources)}))

if __name__=='__main__':main()
