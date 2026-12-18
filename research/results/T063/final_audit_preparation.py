#!/usr/bin/env python3
"""Read frozen T063 preparation only; no model/API/GPU or frozen-file writes."""
from __future__ import annotations

from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import struct
import subprocess
import time

ROOT=Path('/home/yzx/doct/mpdoc-lab')
OUT=ROOT/'research/results/T063'
ART=Path('/home/yzx/doct/artifacts/T063')
EXPECTED_PLAN='1a11da8f0b2561bcf1423c054944773744b2b4deae451a113acbbfb0a97402f6'


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''):
            h.update(block)
    return h.hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def rows(path):
    path=Path(path)
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()] if path.exists() else []


def main():
    plan=read(OUT/'plan.json')
    checks=[]
    def check(name,passed,**detail):
        checks.append(dict(name=name,passed=bool(passed),**detail))
    check('expected_plan_digest_and_code_commit',sha(OUT/'plan.json')==EXPECTED_PLAN
          and plan['code_commit']=='9fe50de809474bf0becaddf24b769c9c41b57959')
    check('frozen_manifest_has_1822_absolute_paths',len(plan['manifest'])==1822
          and all(Path(p).is_absolute() for p in plan['manifest']))
    checked=[]; deferred=[]; mismatches=[]
    for name,expected in plan['manifest'].items():
        path=Path(name)
        if not path.is_file():
            mismatches.append(dict(path=name,error='MISSING'))
        elif path.stat().st_size>=512*1024**2:
            deferred.append(dict(path=name,bytes=path.stat().st_size,frozen_sha256=expected))
        else:
            actual=sha(path)
            checked.append(name)
            if actual!=expected:
                mismatches.append(dict(path=name,expected=expected,actual=actual))
    check('all_non_weight_frozen_bytes_match',not mismatches,
          checked_files=len(checked),deferred_large_files=len(deferred),mismatches=mismatches)
    head=subprocess.check_output(['git','-C',str(ROOT),'rev-parse','HEAD'],text=True).strip()
    changed=subprocess.check_output(['git','-C',str(ROOT),'diff','--name-only',plan['code_commit'],'HEAD','--',
        'src/t063','scripts/t063_launch.sh','research/protocols/T063_open_source_reproduction.md'],text=True).strip()
    check('current_commit_keeps_frozen_experiment_sources',not changed,current_head=head,changed=changed)

    acquisition=read(ART/'model_acquisition.json')
    identity=read(ART/'model_processor_identity.json')
    tensor=read(ART/'processor_tensor_equivalence.json')
    verification=read(OUT/'model_verification.json')
    check('official_checkpoint_acquisition_and_identity_pass',
          acquisition['status']==identity['status']==verification['status']=='PASS'
          and not acquisition['errors']
          and acquisition['revision']==identity['acquisition_revision']=='8821a721652050a1e85116939fea6f3a6215a0ea'
          and identity['all_13_non_lfs_metadata_blobs_match']
          and identity['all_5_lfs_receipt_sha256_match']
          and identity['lfs_object_count']==5)
    check('full_vocab_added_vocab_and_chat_template_equal',
          identity['tokenizer']['full_vocab_identical']
          and identity['tokenizer']['added_vocab_identical']
          and identity['tokenizer']['chat_template_identical']
          and identity['processor']['chat_template_identical'],
          vocab_entries=identity['tokenizer']['full_vocab_entries'])
    check('494_page_and_three_shape_processor_equivalence_receipt',
          tensor['status']=='PASS' and tensor['total_pages']==494
          and tensor['model_requests']==tensor['gpu_queries']==0
          and identity['processor']['all_494_pages_and_3_synthetic_shapes_tensors_identical']
          and sha(ART/'processor_tensor_equivalence.json')==identity['processor']['tensor_comparison_receipt']['sha256'])
    cases=rows(plan['public_cases_path'])
    by_id={c['sample_id']:c for c in cases}
    encodings={a:read(ART/f'author_encoding_check_{a}.json') for a in ('base','insight')}
    same_prompts=[]
    base_by_id={c['sample_id']:c for c in encodings['base']['cases']}
    trained_by_id={c['sample_id']:c for c in encodings['insight']['cases']}
    for sid,case in by_id.items():
        b,t=base_by_id[sid],trained_by_id[sid]
        same_prompts.append(dict(sample_id=sid,pages=case['n_pages'],
            identical=b['prompt_sha256']==t['prompt_sha256'],
            source_tokens=b['source_prompt_tokens'],
            full_pages=b['images']==t['images']==case['n_pages'],
            extra_shrink=b['fit']['prompt_shrink_count']+t['fit']['prompt_shrink_count']))
    check('two_arms_identical_initial_prompt_ids_on_all14_cases',len(cases)==14
          and sum(c['n_pages'] for c in cases)==494
          and all(c['identical'] and c['full_pages'] and c['extra_shrink']==0 for c in same_prompts)
          and all(e['status']=='PASS' and e['settings']==plan['runtime']
                  and e['source']==plan['source'] and e['model_requests']==0
                  and e['gpu_queries']==0 for e in encodings.values()),cases=same_prompts)
    shards=[]
    for arm,records in verification['models'].items():
        for record in records:
            path=Path(record['path'])
            if path.suffix!='.safetensors':
                continue
            with path.open('rb') as f:
                n=struct.unpack('<Q',f.read(8))[0]
                if n>10*1024**2:
                    raise ValueError('Unexpectedly large safetensors header')
                header=json.loads(f.read(n))
            tensors=[x for k,x in header.items() if k!='__metadata__']
            offsets=max(x['data_offsets'][1] for x in tensors)
            shards.append(dict(arm=arm,path=str(path),tensors=len(tensors),
                parameters=sum(math.prod(x['shape']) for x in tensors),
                dtypes=dict(Counter(x['dtype'] for x in tensors)),
                header_and_size_valid=path.stat().st_size==8+n+offsets,
                frozen_digest_matches_receipt=plan['manifest'][str(path)]==record['sha256'],
                bytes_match=path.stat().st_size==record['bytes']))
    check('eight_model_shards_header_size_and_frozen_receipt_consistent',len(shards)==8
          and all(s['header_and_size_valid'] and s['frozen_digest_matches_receipt'] and s['bytes_match'] for s in shards)
          and all(sum(s['parameters'] for s in shards if s['arm']==a)==8767123696 for a in ('base','insight')),
          shards=shards,full_weight_payloads_rehashed=False)
    check('same_frozen_sampling_context_and_engine_for_two_arms',
          plan['arms']==['base','insight'] and plan['runtime']['seed']==plan['engine']['seed']==63019
          and plan['runtime']['max_model_len']==plan['engine']['max_model_len']==131072
          and plan['runtime']['response_length']==16384 and plan['engine']['dtype']=='bfloat16'
          and plan['engine']['limit_mm_per_prompt']['image']>=77+10)
    starts=rows(OUT/'phase_starts.jsonl'); receipts=rows(OUT/'phase_receipts.jsonl')
    requests=rows(OUT/'generation_requests.jsonl'); results=rows(OUT/'results.jsonl')
    check('observed_live_events_bound_to_frozen_plan',
          all(r.get('plan_sha256')==EXPECTED_PLAN for r in starts+receipts+requests+results))
    report=dict(schema=1,experiment='T063',type='independent_post_freeze_preparation_audit',
        reviewed_utc=datetime.now(timezone.utc).isoformat(),plan_sha256=EXPECTED_PLAN,
        passed=all(c['passed'] for c in checks),checks=checks,
        audit_script_sha256=sha(__file__),large_frozen_files_not_rehashed_during_model_load=deferred,
        model_config_boundary=dict(config_byte_identical=identity['config_byte_identical'],
            raw_config_differences=identity['raw_config_differences'],
            generation_config_differences=identity['generation_config_differences'],
            dtype_declaration_exception=identity['config_dtype_declaration_exception'],
            processor_serialization_differences=identity['processor']['image_processor_differences']),
        observed_phase_state=dict(phase_starts=len(starts),phase_receipts=len(receipts),
            physical_generation_starts=sum(r['event']=='start' for r in requests),
            physical_generation_received=sum(r.get('outcome')=='received' for r in requests),
            results=len(results),active_owner=read(OUT/'active_owner.json') if (OUT/'active_owner.json').exists() else None),
        boundaries=['Preparation only, before 28 results. No QA outcomes, standing scores or cost/owner completion conclusion.',
            'Large weight payload digests are deferred during active model loading; header/size/frozen-root verification receipt consistency was independently checked. Acquisition and freeze already rehashed full payloads.',
            'Raw model/processor config bytes differ. Public-case prompt IDs and all494 page tensors have equal CPU receipts; real native backend expanded token equivalence remains a GPU smoke contract.',
            'Context131072, current dependency stack and standing evaluator differ from the paper release; this is a historical development cohort, not a full paper benchmark reproduction.'],
        private_truth_contents_opened=False,model_requests=0,gpu_actions=0,api_requests=0)
    target=OUT/'final_audit_preparation.json'
    with target.open('x') as f:
        f.write(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps(dict(path=str(target),passed=report['passed'],checks=len(checks),
        hashed_files=len(checked),deferred_large_files=len(deferred),observed_results=len(results))))


if __name__=='__main__':
    main()
