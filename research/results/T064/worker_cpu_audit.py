"""Isolated fault-injection audit; no vLLM, author processor, GPU or API loads."""
from __future__ import annotations

import dataclasses
import gzip
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
import time
from types import ModuleType, SimpleNamespace as NS
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from src.t064 import journal as j, worker as w


class SamplingParams:
    def __init__(self, **kw):
        self.kw = kw


class Native:
    def __init__(self, failure=False, mismatch=False):
        self.failure, self.mismatch, self.calls = failure, mismatch, []

    def generate(self, prompts, params, use_tqdm):
        self.calls.append((prompts, params.kw, use_tqdm))
        if self.failure:
            raise RuntimeError('injected ambiguous native transport failure')
        return [NS(request_id='stub-native', prompt=None,
            prompt_token_ids=[8] if self.mismatch else [1, 2, 2, 3],
            finished=True, metrics={'time': .1}, num_cached_tokens=0,
            outputs=[NS(index=0, text='raw final\n unchanged ', token_ids=[7, 8],
                finish_reason='stop', stop_reason=None, cumulative_logprob=None,
                logprobs=None)])]


def plan_for(path):
    return dict(arms=['base', 'insight'], deadline_unix=time.time()+36000,
        runtime={'seed': 63019, 'max_assistant_turns': 11},
        limits={'generation_physical': 24002})


def case(sid='c0', pdf='p0'):
    return dict(sample_id=sid, split='formal', doc_id=pdf, pdf_sha256=pdf,
        dataset_index=0, t063_exposure=False, question='public question',
        n_pages=1, pages=[], image_paths=[], selected_pages=[1],
        preparation_status='complete')


def store_at(path, owner='owner0'):
    return j.RunStore(plan_for(path), 'frozen-stub-plan', owner,
                      out=path/'out', art=path/'art')


def generate(log, native=None):
    return log.generate(llm=native or Native(), prompt_ids=[1, 2, 3],
        source_prompt_ids=[1, 2, 2, 3], sampling_params={'seed': 63019},
        images=[], videos=None, request_id='author0', messages=[{'role': 'user', 'content': 'q'}],
        tools=[])


def terminal(st, c, log, known=True):
    r = st.result_base(c, 'base')
    r.update(predicted_answer='raw final\n unchanged ', execution_status='success',
        outcome_known=known, known_execution_failure=False,
        physical_request_ids=list(log.request_ids), physical_outcomes_known=log.known())
    return st.commit_terminal(c, 'base', r, {'raw': 'preserved'})


CHECKS = []


def check(name, fn):
    before = time.time()
    try:
        fn()
    except Exception as exc:
        CHECKS.append(dict(name=name, passed=False, error=repr(exc), seconds=time.time()-before))
        raise
    CHECKS.append(dict(name=name, passed=True, seconds=time.time()-before))


def raises(kind, fn):
    try:
        fn()
    except kind:
        return
    raise AssertionError('Expected '+kind.__name__)


def normal(path):
    st=store_at(path); c=case(); log=st.begin_case(c, 'base'); native=Native()
    out=generate(log, native); r=terminal(st,c,log)
    assert out.outputs[0].text == r['predicted_answer'] == 'raw final\n unchanged '
    assert len(native.calls)==1 and native.calls[0][0][0]['prompt_token_ids']==[1,2,3]
    assert native.calls[0][1]['seed']==63019 and native.calls[0][2] is False
    raw=j.read_json_blob(st.ends[1]['response'])
    assert raw['prompt_token_ids']==[1,2,2,3] and raw['output']['token_ids']==[7,8]
    assert raw['usage']=={'prompt_tokens':4,'completion_tokens':2}
    st2=store_at(path,'owner1');st2.recover_cases([c],['base','insight'])
    assert st2.results[c['sample_id'],'base']==r and len(st2.starts)==1
    raises(j.ContractError, lambda:st2.begin_case(c,'base'))


def response_without_end(path):
    st=store_at(path);c=case();log=st.begin_case(c,'base');generate(log)
    (st.record_root/'000001.end.json').unlink()
    st.events_path.write_bytes(j.encoded(st.starts[1])+b'\n')
    st2=store_at(path,'owner1');st2.recover_cases([c],['base','insight'])
    assert st2.ends[1]['recovered_from_committed_response'] is True
    assert st2.ends[1]['usage']==dict(prompt_tokens=4,completion_tokens=2)
    r=st2.results['c0','base']
    assert r['outcome_known'] is False and r['physical_outcomes_known'] is True
    assert r['known_execution_failure'] is False and len(st2.starts)==1


def terminal_without_mirror(path):
    st=store_at(path);c=case();log=st.begin_case(c,'base');generate(log)
    expected=terminal(st,c,log);st.results_path.unlink()
    st2=store_at(path,'owner1');st2.recover_cases([c],['base'])
    assert st2.results['c0','base']==expected


def ambiguous_no_repeat(path):
    st=store_at(path);c=case();log=st.begin_case(c,'base');native=Native(failure=True)
    raises(j.UnresolvedGeneration,lambda:generate(log,native))
    raises(j.UnresolvedGeneration,lambda:generate(log,native))
    assert len(native.calls)==1 and len(st.starts)==1 and st.poisoned
    st2=store_at(path,'owner1');st2.recover_cases([c,case('c1')],['base'])
    r=st2.results['c0','base']
    assert r['outcome_known'] is False and r['known_execution_failure'] is False
    assert r['physical_outcomes_known'] is False
    raises(j.ContractError, lambda:st2.begin_case(c,'base'))
    assert st2.begin_case(case('c1'),'base') is not None


def interrupted_start(path):
    st=store_at(path);c=case();log=st.begin_case(c,'base');generate(log)
    (st.record_root/'000001.end.json').unlink()
    st.events_path.write_bytes(j.encoded(st.starts[1])+b'\n')
    Path(st.ends[1]['response']['path']).unlink()
    st2=store_at(path,'owner1');st2.recover_cases([c],['base'])
    assert st2.ends[1]['outcome']=='interrupted_unknown'
    assert st2.ends[1]['usage'] is None and st2.ends[1]['unknown_usage'] is True
    assert st2.results['c0','base']['outcome_known'] is False


def zero_start_resume(path):
    st=store_at(path);c=case();st.begin_case(c,'base')
    st2=store_at(path,'owner1');st2.recover_cases([c],['base'])
    assert not st2.results and not st2.starts
    assert st2.begin_case(c,'base') is not None


def torn_tail(path):
    st=store_at(path);c=case();log=st.begin_case(c,'base');generate(log)
    original=j.encoded(st.starts[1])+b'\n'+b'{"event":"en'
    st.events_path.write_bytes(original)
    st2=store_at(path,'owner1')
    evidence=list((st.art/'recovery_evidence').glob('*.bin'))
    assert len(evidence)==1 and evidence[0].read_bytes()==original
    assert len(st2.starts)==len(st2.ends)==1
    assert len(st2.events_path.read_bytes().splitlines())==2


def full_line_corruption(path):
    st=store_at(path)
    st.events_path.parent.mkdir(parents=True,exist_ok=True)
    st.events_path.write_bytes(b'{invalid}\n')
    raises(j.ContractError,lambda:store_at(path,'owner1'))


def native_contract(path):
    st=store_at(path);c=case();log=st.begin_case(c,'base');native=Native(mismatch=True)
    raises(j.ContractError,lambda:generate(log,native))
    assert len(native.calls)==1 and st.fatal_error.startswith('ContractError:')
    assert st.ends[1]['outcome']=='received' and st.ends[1]['usage']['prompt_tokens']==1
    raises(j.UnresolvedGeneration,lambda:generate(log,native))
    raises(j.ContractError,lambda:store_at(path,'owner1'))


def budgets(path):
    st=store_at(path);c=case();log=st.begin_case(c,'base');native=Native()
    st.plan['limits']['generation_physical']=1;generate(log,native)
    raises(j.ContractError,lambda:generate(log,native))
    assert len(native.calls)==1
    st2=store_at(path/'second');st2.plan['runtime']['max_assistant_turns']=1
    log2=st2.begin_case(c,'base');native2=Native();generate(log2,native2)
    raises(j.ContractError,lambda:generate(log2,native2))
    assert len(native2.calls)==1


def images_path(path):
    from PIL import Image
    encoded=j.serial({'nested':[Image.new('RGB',(2,3),'red')]},path/'wire_images')
    spec=encoded['nested'][0]['image']
    assert Path(spec['path']).is_relative_to(path/'wire_images')
    assert Path(spec['path']).exists() and encoded['nested'][0]['height']==3


@dataclasses.dataclass
class Export:
    original_images:list
    messages:list


@dataclasses.dataclass
class Raw:
    export_payload:Export
    response_ids:list


def worker_flow(path,fail=False,durability=False):
    out=path/'out';art=path/'art';out.mkdir(parents=True);art.mkdir()
    cases=[case(f'c{k:04d}',f'pdf{k%133:03d}') for k in range(1091)]
    public=path/'public.jsonl';public.write_bytes(b''.join(j.encoded(c)+b'\n' for c in cases))
    plan=plan_for(path)
    plan.update(public_cases_path=str(public),physical_pdfs=133,
        interface_ids=['c0000','c0001','c0002'],resource_policy={'eligible_gpus':[2]},
        models={'base':'stub-base','insight':'stub-insight'},
        engine={'seed':63019,'limit_mm_per_prompt':{'image':512}},case_seconds=1800)
    ph='frozen-stub-plan';owner='worker0';calls=[]
    def save_owner():
        j.atomic_save(out/'active_owner.json',dict(owner_id=owner,plan_sha256=ph,
            physical_gpu=2,arm='base',phase='interface',pid=os.getpid(),deadline_unix=time.time()+7200))
    save_owner()
    native=Native(failure=fail)
    vl=ModuleType('vllm');vl.SamplingParams=SamplingParams;vl.LLM=lambda **kw:native
    official=ModuleType('src.t063.official_runtime')
    class Pool:
        def __init__(self,llm):self.llm=llm;self.calls=[];self.journal=None
    class Runner:
        def __init__(self,model,settings,pool):self.pool=pool
        def run_case(self,c):
            calls.append(c['sample_id'])
            if durability:
                # Author may catch journal exceptions; storage ambiguity must
                # still stop before a false terminal result is committed.
                self.pool.journal.store.fatal_error='DurabilityError: injected atomic commit failure'
                raise ValueError('author rethrew storage exception under another type')
            generate(self.pool.journal,self.pool.llm)
            return dict(raw_result=Raw(Export([],[]),[7,8]),final_response='raw final\n unchanged ',
                response_text='all raw response text',critical_failure=False,
                metrics={},extra_fields={},presented_image_refs=[],failure_reasons=[],
                export_failure_events=[],actual_initial_rescale=.25)
    official.OfficialRunner=Runner;official.RuntimeSettings=lambda **kw:kw;official.LocalVLLMEndpointPool=Pool
    with patch.object(w.common,'OUT',out),patch.object(w.common,'ART',art), \
         patch.object(w.common,'load_plan',return_value=(plan,ph)) as loader, \
         patch.dict(os.environ,{'CUDA_VISIBLE_DEVICES':'2'}), \
         patch.dict(sys.modules,{'vllm':vl,'src.t063.official_runtime':official}):
        result=w.execute('base',owner,'interface',gpu=2)
        assert loader.call_count==1
        rows=[json.loads(x) for x in (out/'results.jsonl').read_text().splitlines()] if (out/'results.jsonl').exists() else []
        if durability:
            assert result==76 and not rows and len(calls)==1
        elif fail:
            assert result==75 and len(rows)==1 and len(calls)==1 and len(native.calls)==1
            assert rows[0]['outcome_known'] is False and rows[0]['known_execution_failure'] is False
        else:
            assert result==0 and len(rows)==3 and len(calls)==3 and len(native.calls)==3
            assert all(r['predicted_answer']=='raw final\n unchanged ' for r in rows)
            assert all(r['outcome_known'] for r in rows)
            for row in rows:
                raw=j.read_json_blob(row['author_artifact'])
                assert raw['author_result']['t064_runner_return']['response_text']=='all raw response text'
            # A new owner sees all interface cases terminal and creates no LLM.
            previous=len(native.calls);result=w.execute('base',owner,'interface',gpu=2)
            assert result==0 and len(native.calls)==previous
        receipts=[json.loads(x) for x in (out/'worker_owner_receipts.jsonl').read_text().splitlines()]
        assert receipts[-1]['exit_code']==result


def main():
    fake=ModuleType('vllm');fake.SamplingParams=SamplingParams
    with tempfile.TemporaryDirectory(prefix='t064_cpu_audit_') as temporary, patch.dict(sys.modules,{'vllm':fake}):
        root=Path(temporary)
        for name,fn in [('normal_native_and_terminal_replay',normal),
                ('raw_response_without_end_recovers_cost_only',response_without_end),
                ('terminal_without_jsonl_recovers_offline',terminal_without_mirror),
                ('ambiguous_native_never_retries_case',ambiguous_no_repeat),
                ('interrupted_start_becomes_unknown',interrupted_start),
                ('zero_physical_start_can_resume',zero_start_resume),
                ('torn_tail_preserves_evidence_and_repairs',torn_tail),
                ('complete_line_corruption_stops',full_line_corruption),
                ('expanded_prompt_mismatch_stops',native_contract),
                ('physical_and_case_caps_before_dispatch',budgets),
                ('recursive_images_bound_to_t064',images_path),
                ('worker_three_interface_and_skip_terminal',lambda p:worker_flow(p)),
                ('worker_unknown_exits75_after_one_case',lambda p:worker_flow(p,fail=True)),
                ('worker_storage_ambiguity_exits76_without_terminal',lambda p:worker_flow(p,durability=True))]:
            path=root/name;path.mkdir();check(name,lambda fn=fn,path=path:fn(path))
    result=dict(status='PASS' if all(x['passed'] for x in CHECKS) else 'FAILED',checks=CHECKS,
        model_requests=0,gpu_calls=0,external_api_calls=0,
        scope='CPU stub fault injection only; full 468-page model interface remains untested',
        source_sha256={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in
            [ROOT/'src/t064/worker.py',ROOT/'src/t064/journal.py',Path(__file__)]})
    target=Path(__file__).with_suffix('.json');target.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))


if __name__=='__main__':
    main()
