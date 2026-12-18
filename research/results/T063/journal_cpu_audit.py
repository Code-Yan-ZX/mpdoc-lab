#!/usr/bin/env python3
"""CPU-only durability/gate audit with a fake vLLM module, never a model."""
from __future__ import annotations

import gzip
import hashlib
import io
import json
from pathlib import Path
import sys
import tempfile
import time
import types

ROOT = Path('/home/yzx/doct/mpdoc-lab')
OUT = Path(__file__).resolve().parent


def main():
    sys.path.insert(0, str(ROOT))
    from src.t063 import journal as j
    from src.t063 import workflow as w
    from PIL import Image
    checks = []
    def check(name, passed, **detail):
        checks.append(dict(name=name, passed=bool(passed), **detail))
        if not passed:
            raise AssertionError(name)

    fake = types.ModuleType('vllm')
    class SamplingParams:
        def __init__(self, **kwargs):
            self.kwargs = kwargs
    fake.SamplingParams = SamplingParams
    prior_module = sys.modules.get('vllm')
    sys.modules['vllm'] = fake
    try:
        with tempfile.TemporaryDirectory(prefix='cpu_journal_', dir=OUT) as directory:
            base = Path(directory)
            plan = dict(deadline_unix=time.time()+120,
                        limits={'generation_physical':2}, runtime={'seed':63019})
            case1 = dict(sample_id='CPU_SYNTHETIC_1',split='smoke')
            case2 = dict(sample_id='CPU_SYNTHETIC_2',split='smoke')
            out, art = base/'journal', base/'art'
            out.mkdir()
            good = j.Journal(plan,'CPU_PLAN','base',case1,out=out,art=art)
            backend_ids, source_ids = [1,9,2], [1,9,9,9,2]
            images = ['CPU_IMAGE_1']
            class GoodLLM:
                def generate(self, prompts, params, use_tqdm):
                    self.prompts, self.params = prompts, params
                    starts = j.rows(out/'generation_requests.jsonl')
                    check('start_durable_before_backend_call',len(starts)==1
                          and starts[0]['event']=='start' and starts[0]['request_id']==1)
                    completion = types.SimpleNamespace(index=0,text='CPU_SYNTHETIC',
                        token_ids=[41,42],finish_reason='stop',stop_reason=None,
                        cumulative_logprob=None,logprobs=None)
                    return [types.SimpleNamespace(request_id='CPU_NATIVE_1',prompt=None,
                        prompt_token_ids=source_ids,finished=True,metrics=None,
                        outputs=[completion],num_cached_tokens=0)]
            backend = GoodLLM()
            good.generate(llm=backend,prompt_ids=backend_ids,source_prompt_ids=source_ids,
                sampling_params={'max_tokens':10,'temperature':.7},images=images,
                videos=None,request_id='CPU_AUTHOR_1',messages=[{'role':'user','content':'CPU'}],tools=[])
            events = j.rows(out/'generation_requests.jsonl')
            request = json.loads(gzip.decompress(j.read_blob(events[0]['request'])))
            response = json.loads(gzip.decompress(j.read_blob(events[1]['response'])))
            check('raw_source_backend_and_completion_ids_retained',
                  request['prompt_token_ids']==backend_ids
                  and request['source_prompt_ids']==source_ids
                  and response['output']['token_ids']==[41,42])
            check('physical_and_native_backend_request_ids_both_retained',
                  response['request_id']==1 and response['backend_request_id']=='CPU_NATIVE_1')
            check('same_images_and_sampling_reach_backend',
                  backend.prompts[0]['multi_modal_data']['image'] is images
                  and backend.params.kwargs=={'max_tokens':10,'temperature':.7,'seed':63019})
            check('received_request_has_known_usage',good.known()
                  and events[1]['usage']=={'prompt_tokens':5,'completion_tokens':2}
                  and events[1]['unknown_usage'] is False)
            check('expanded_native_prompt_matches_author_source_token_for_token',
                  response['prompt_token_ids']==source_ids
                  and events[1]['backend_expanded_prompt_matches_source'] is True)
            try:
                j.Journal(plan,'CPU_PLAN','base',case1,out=out,art=art)
            except RuntimeError:
                rejected=True
            else:
                rejected=False
            check('received_case_cannot_automatically_replay',rejected)

            bad = j.Journal(plan,'CPU_PLAN','base',case2,out=out,art=art)
            class FailingLLM:
                calls=0
                def generate(self,*args,**kwargs):
                    self.calls+=1
                    raise OSError('CPU_SYNTHETIC_UNCERTAIN_FAILURE')
            failing = FailingLLM()
            try:
                bad.generate(llm=failing,prompt_ids=[1],source_prompt_ids=[1],
                    sampling_params={'max_tokens':1},images=[],videos=None,
                    request_id='CPU_AUTHOR_2',messages=[],tools=[])
            except RuntimeError:
                failed=True
            else:
                failed=False
            events = j.rows(out/'generation_requests.jsonl')
            check('failed_physical_request_consumed_once_without_retry',failed
                  and failing.calls==1 and bad.request_ids==[2]
                  and len(events)==4 and events[-1]['outcome']=='unknown_or_failed'
                  and events[-1]['unknown_usage'] is True and events[-1]['usage'] is None
                  and bad.known() is False)
            try:
                j.Journal(plan,'CPU_PLAN','base',case2,out=out,art=art)
            except RuntimeError:
                rejected=True
            else:
                rejected=False
            check('unknown_case_cannot_automatically_replay',rejected)
            capped=j.Journal(plan,'CPU_PLAN','base',dict(sample_id='CPU_SYNTHETIC_3',split='formal'),out=out,art=art)
            try:
                capped.generate(llm=failing,prompt_ids=[1],sampling_params={'max_tokens':1},
                    images=[],videos=None,request_id='CPU_AUTHOR_3',messages=[],tools=[])
            except RuntimeError:
                rejected=True
            else:
                rejected=False
            check('global_physical_cap_prevents_new_call',rejected and failing.calls==1
                  and len(j.rows(out/'generation_requests.jsonl'))==4)

            # A received response with non-equivalent multimodal re-expansion
            # remains received/known, but cannot enter the author controller.
            mismatch_out=base/'mismatch_journal'; mismatch_out.mkdir()
            mismatch=j.Journal(plan,'CPU_MISMATCH_PLAN','base',case1,
                               out=mismatch_out,art=base/'mismatch_art')
            class MismatchedLLM:
                calls=0
                def generate(self,*args,**kwargs):
                    self.calls+=1
                    completion=types.SimpleNamespace(index=0,text='CPU_MISMATCH',
                        token_ids=[51],finish_reason='stop',stop_reason=None,
                        cumulative_logprob=None,logprobs=None)
                    return [types.SimpleNamespace(request_id='CPU_NATIVE_MISMATCH',prompt=None,
                        prompt_token_ids=backend_ids,finished=True,metrics=None,
                        outputs=[completion],num_cached_tokens=0)]
            mismatched_backend=MismatchedLLM()
            try:
                mismatch.generate(llm=mismatched_backend,prompt_ids=backend_ids,
                    source_prompt_ids=source_ids,sampling_params={'max_tokens':1},
                    images=['CPU_IMAGE_1'],videos=None,request_id='CPU_AUTHOR_MISMATCH',
                    messages=[],tools=[])
            except RuntimeError as exc:
                mismatch_error=str(exc)
            else:
                mismatch_error=''
            mismatch_events=j.rows(mismatch_out/'generation_requests.jsonl')
            mismatch_wire=json.loads(gzip.decompress(j.read_blob(mismatch_events[-1]['response'])))
            check('mismatched_expansion_rejected_after_received_wire_saved',
                  'expanded prompt differs' in mismatch_error
                  and mismatched_backend.calls==1 and len(mismatch_events)==2
                  and mismatch_wire['prompt_token_ids']==backend_ids
                  and mismatch_wire['output']['token_ids']==[51]
                  and mismatch_wire['backend_request_id']=='CPU_NATIVE_MISMATCH')
            check('mismatched_received_expansion_is_known_not_unknown',
                  mismatch.known() is True and mismatch_events[-1]['outcome']=='received'
                  and mismatch_events[-1]['unknown_usage'] is False
                  and mismatch_events[-1]['backend_expanded_prompt_matches_source'] is False
                  and mismatch_events[-1]['usage']=={'prompt_tokens':3,'completion_tokens':1})
            try:
                j.Journal(plan,'CPU_MISMATCH_PLAN','base',case1,
                          out=mismatch_out,art=base/'mismatch_art')
            except RuntimeError:
                rejected=True
            else:
                rejected=False
            check('mismatched_received_case_cannot_replay',rejected
                  and mismatched_backend.calls==1)

            image=Image.new('RGB',(17,19),(3,7,11))
            descriptor=j.serial(image,image_root=base/'images')
            recovered=Image.open(io.BytesIO(j.read_blob(descriptor['image'])))
            check('images_snapshotted_losslessly',recovered.size==image.size
                  and recovered.mode==image.mode and recovered.tobytes()==image.tobytes())

            # Test gate dataflow with deliberately arbitrary wrong text. There
            # is no reference answer/score in these synthetic gate records.
            gateout=base/'gate'; gateout.mkdir()
            cases=[dict(sample_id='CPU_SMOKE_A',split='smoke',n_pages=1,
                        pages=[dict(width=100,height=200)]),
                   dict(sample_id='CPU_SMOKE_B',split='smoke',n_pages=1,
                        pages=[dict(width=100,height=200)])]
            public=base/'public.jsonl'
            public.write_bytes(b''.join(j.encoded(c)+b'\n' for c in cases))
            arms=['base','insight']
            records=[]
            for c in cases:
                for arm in arms:
                    records.append(dict(sample_id=c['sample_id'],arm=arm,
                        plan_sha256='CPU_GATE',case_sha256=j.digest(c),outcome_known=True,
                        execution_status='success',predicted_answer='DELIBERATELY_WRONG_TEXT',
                        presented_image_refs=[dict(kind='initial',source_original_img_idx=0,
                                                  bbox_on_original=[0,0,100,200])],
                        export_failure_events=[]))
            resultfile=gateout/'results.jsonl'
            resultfile.write_bytes(b''.join(j.encoded(c)+b'\n' for c in records))
            for arm in arms:
                j.append(gateout/'phase_receipts.jsonl',dict(split='smoke',arm=arm,
                    plan_sha256='CPU_GATE',exit_code=0,released=True))
            previous_out=w.OUT
            w.OUT=gateout
            try:
                gate=w.interface_gate(dict(public_cases_path=str(public),arms=arms),'CPU_GATE')
                check('gate_does_not_test_semantic_answer_correctness',gate['passed'] is True)
                records[0]['outcome_known']=False
                resultfile.write_bytes(b''.join(j.encoded(c)+b'\n' for c in records))
                gate=w.interface_gate(dict(public_cases_path=str(public),arms=arms),'CPU_GATE')
                check('gate_rejects_unknown_generation',gate['passed'] is False
                      and 'unknown_generation' in gate['checks'][0]['errors'])
            finally:
                w.OUT=previous_out
    finally:
        if prior_module is None:
            del sys.modules['vllm']
        else:
            sys.modules['vllm']=prior_module

    files=[ROOT/'src/t063/journal.py',ROOT/'src/t063/study.py',ROOT/'src/t063/workflow.py']
    report=dict(schema=1,experiment='T063',type='independent_journal_and_gate_cpu_audit',
        checks=checks,passed=all(c['passed'] for c in checks),model_requests=0,gpu_actions=0,
        synthetic_successful_llm_calls=1,synthetic_failed_llm_calls=1,
        synthetic_received_but_non_equivalent_backend_calls=1,
        script_sha256=j.sha(__file__),source_sha256={str(p):j.sha(p) for p in files},
        scope='Temporary isolated files under result directory, fake vLLM SamplingParams and backend; real study/workflow phases and GPU owner termination are not executed. No private labels opened.',
        limitations=['Does not test real CUDA/vLLM behavior or power-loss filesystem guarantees.',
                     'GPU process ownership/release is a source review only; audit report records the exact reviewed source hashes.'])
    path=OUT/'journal_cpu_audit.json'
    path.write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps({'path':str(path),'checks':len(checks),'passed':report['passed'],
                      'model_requests':0,'gpu_actions':0}))


if __name__=='__main__':
    main()
