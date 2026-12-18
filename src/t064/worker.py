"""One resumable T064 model owner; importing this module starts no model."""
from __future__ import annotations

import argparse
import dataclasses
import gc
import json
import os
from pathlib import Path
import time

from . import common
from .journal import (ContractError,DurabilityError,RunStore,append,atomic_save,
                      digest,generation_lock,serial)


RESTART=75
FATAL=76


def _rows(path):
    path=Path(path)
    if not path.exists():
        return []
    data=path.read_bytes()
    if data and not data.endswith(b'\n'):
        raise ContractError('Incomplete frozen public JSONL')
    return [json.loads(line) for line in data.splitlines() if line.strip()]


def _check_owner(plan,ph,arm,phase,owner_id,gpu):
    until=time.monotonic()+5
    while True:
        path=Path(common.OUT)/'active_owner.json'
        try:
            owner=json.loads(path.read_text())
        except (OSError,ValueError):
            owner={}
        if owner.get('owner_id')==owner_id and owner.get('plan_sha256')==ph:
            break
        if time.monotonic()>=until:
            raise ContractError('Current owner is not bound to this frozen plan')
        time.sleep(.1)
    physical=owner.get('physical_gpu',owner.get('gpu'))
    if gpu is not None and gpu!=physical:
        raise ContractError('CLI GPU differs from saved owner')
    if physical not in plan['resource_policy']['eligible_gpus'] or os.environ.get('CUDA_VISIBLE_DEVICES')!=str(physical):
        raise ContractError('CUDA visibility differs from eligible owned physical GPU')
    if owner.get('arm')!=arm or owner.get('phase',owner.get('split'))!=phase:
        raise ContractError('Owner arm/phase differs')
    pid=owner.get('pid',owner.get('owner_pid'))
    if pid!=os.getpid():
        raise ContractError('Worker PID differs from owned process')
    ticks=owner.get('start_ticks')
    if ticks is not None:
        observed=int(Path('/proc/self/stat').read_text().rsplit(')',1)[1].split()[19])
        if observed!=ticks:
            raise ContractError('Worker PID start identity differs')
    return physical,owner


def _progress(owner_id,ph,arm,phase,status,store=None,**extra):
    record=dict(owner_id=owner_id,plan_sha256=ph,arm=arm,phase=phase,pid=os.getpid(),
        status=status,unix=time.time(),case_sample_id=None,case_started_unix=None,
        physical_starts=len(store.starts) if store else None,
        terminal_cases=len(store.results) if store else None)
    record.update(extra)
    atomic_save(Path(common.OUT)/'owner_progress.json',record)
    return record


def _author_payload(data,case,pool,art):
    raw=data.pop('raw_result')
    payload={f.name:getattr(raw,f.name) for f in dataclasses.fields(raw)}
    export=payload.pop('export_payload')
    exported={f.name:getattr(export,f.name) for f in dataclasses.fields(export)
              if f.name!='original_images'}
    exported['original_images']=case['pages']
    payload['export_payload']=exported
    payload.update(t064_runner_return=data,backend_calls=pool.calls)
    return serial(payload,Path(art)/'wire_images')


def execute(arm,owner_id,phase,*,gpu=None):
    """Return 0, 75 (release/restart), or 76 (stop on a contract failure)."""
    started=time.time()
    plan=None;ph=None;store=None;code=FATAL;error=None
    committed=0
    with generation_lock(common.OUT):
        try:
            plan,ph=common.load_plan(verify=True)  # exactly one full verification
            if arm not in plan['arms'] or phase not in ('interface','full'):
                raise ContractError('Unknown frozen arm/phase')
            physical,owner=_check_owner(plan,ph,arm,phase,owner_id,gpu)
            if time.time()>=plan['deadline_unix']:
                raise ContractError('Frozen generation deadline reached before model load')
            cases=_rows(plan['public_cases_path'])
            if len(cases)!=1091 or len({c['sample_id'] for c in cases})!=1091 or any(c['split']!='formal' for c in cases):
                raise ContractError('Expected all 1091 distinct formal case identities')
            if len({c['pdf_sha256'] for c in cases})!=plan['physical_pdfs']:
                raise ContractError('Physical PDF count differs from frozen corrected cohort')
            _progress(owner_id,ph,arm,phase,'loading_model',stage='verifying_journal',physical_gpu=physical)
            store=RunStore(plan,ph,owner_id)
            _progress(owner_id,ph,arm,phase,'loading_model',store,stage='recovering_case_artifacts',physical_gpu=physical)
            store.recover_cases(cases,plan['arms'])
            selected=set(plan['interface_ids'])
            if len(selected)!=3 or not selected<={c['sample_id'] for c in cases}:
                raise ContractError('Frozen interface cohort must contain three full-cohort cases')
            if phase=='full':
                gate=json.loads((Path(common.OUT)/'interface_gate.json').read_text())
                if gate.get('plan_sha256')!=ph or gate.get('passed') is not True:
                    raise ContractError('Frozen interface gate has not passed')
            work=sorted((c for c in cases if (phase=='full' or c['sample_id'] in selected)
                and (c['sample_id'],arm) not in store.results),key=lambda c:(c['pdf_sha256'],c['sample_id']))
            if not work:
                _progress(owner_id,ph,arm,phase,'complete',store,physical_gpu=physical,new_terminal_cases=0)
                code=0
                return code
            _progress(owner_id,ph,arm,phase,'loading_model',store,physical_gpu=physical)
            from vllm import LLM
            from src.t063.official_runtime import OfficialRunner,RuntimeSettings,LocalVLLMEndpointPool
            engine=dict(plan['engine'])
            if 'gpu' in engine or engine.get('seed')!=63019 or engine.get('limit_mm_per_prompt',{}).get('image',0)<478:
                raise ContractError('Full-cohort engine seed/image limit differs')
            llm=LLM(model=plan['models'][arm],**engine)
            pool=LocalVLLMEndpointPool(llm)
            runner=OfficialRunner(plan['models'][arm],RuntimeSettings(**plan['runtime']),pool)
            _progress(owner_id,ph,arm,phase,'ready',store,physical_gpu=physical)
            for case in work:
                if time.time()>=plan['deadline_unix']:
                    raise ContractError('Frozen generation deadline reached between cases')
                owner_deadline=owner.get('deadline_unix',float('inf'))
                if owner_deadline-time.time()<=plan.get('case_seconds',1800):
                    _progress(owner_id,ph,arm,phase,'restart_required',store,
                        reason='epoch_handoff_before_new_case',new_terminal_cases=committed,physical_gpu=physical)
                    code=RESTART
                    return code
                journal=store.begin_case(case,arm)
                pool.journal=journal
                begun=time.monotonic();case_started=time.time()
                _progress(owner_id,ph,arm,phase,'case_running',store,
                    case_sample_id=case['sample_id'],case_started_unix=case_started,physical_gpu=physical)
                result=store.result_base(case,arm);author=None;data=None
                try:
                    if case['preparation_status']!='complete':
                        raise ValueError('Complete physical PDF rendering unavailable')
                    # Original runner creates fresh CoreAgentData for every case.
                    data=runner.run_case(case)
                    if store.fatal_error and store.fatal_error.startswith('DurabilityError:'):
                        raise DurabilityError(store.fatal_error)
                    final=data['final_response']
                    if not isinstance(final,str):
                        raise ContractError('Author final assistant content must be text')
                    good=(bool(final.strip()) and not data['critical_failure']
                        and not data['extra_fields'].get('response_truncated') and '<tool_call>' not in final)
                    result.update(predicted_answer=final,execution_status='success' if good else 'failed',
                        outcome_known=journal.known(),known_execution_failure=not good,
                        metrics=serial(data['metrics'],store.art/'wire_images'),
                        extra_fields=serial(data['extra_fields'],store.art/'wire_images'),
                        presented_image_refs=serial(data['presented_image_refs'],store.art/'wire_images'),
                        failure_reasons=serial(data['failure_reasons'],store.art/'wire_images'),
                        export_failure_events=serial(data['export_failure_events'],store.art/'wire_images'),
                        actual_initial_rescale=data['actual_initial_rescale'])
                    author=_author_payload(data,case,pool,store.art)
                except DurabilityError:
                    raise
                except ContractError as exc:
                    store.fatal_error=type(exc).__name__+': '+str(exc)
                    result.update(error_type=type(exc).__name__,error_message=str(exc),
                        outcome_known=journal.known(),known_execution_failure=journal.known())
                except Exception as exc:
                    result.update(error_type=type(exc).__name__,error_message=str(exc),
                        outcome_known=journal.known(),known_execution_failure=journal.known())
                if store.fatal_error and store.fatal_error.startswith('DurabilityError:'):
                    raise DurabilityError(store.fatal_error)
                result.update(physical_request_ids=list(journal.request_ids),
                    physical_outcomes_known=journal.known(),seconds=time.monotonic()-begun,
                    finished_unix=time.time())
                if not result['outcome_known']:
                    result['known_execution_failure']=False
                if store.fatal_error:
                    result.update(error_type='NativeOrStorageContract',error_message=store.fatal_error)
                store.commit_terminal(case,arm,result,author)
                committed+=1
                pool.calls.clear()
                del author,data,result,journal
                gc.collect()
                if store.fatal_error:
                    raise ContractError(store.fatal_error)
                if store.poisoned:
                    _progress(owner_id,ph,arm,phase,'restart_required',store,
                        case_sample_id=case['sample_id'],case_started_unix=case_started,
                        new_terminal_cases=committed,physical_gpu=physical)
                    code=RESTART
                    return code
                _progress(owner_id,ph,arm,phase,'case_complete',store,
                    last_completed_case=case['sample_id'],new_terminal_cases=committed,physical_gpu=physical)
            _progress(owner_id,ph,arm,phase,'complete',store,new_terminal_cases=committed,physical_gpu=physical)
            code=0
            return code
        except (ContractError,DurabilityError) as exc:
            error=type(exc).__name__+': '+str(exc)
            if ph is not None:
                _progress(owner_id,ph,arm,phase,'fatal',store,error=error,new_terminal_cases=committed)
            code=FATAL
            return code
        except BaseException as exc:
            error=type(exc).__name__+': '+str(exc)
            # A startup/engine failure leaves current physical starts charged.
            # The next owner reconstructs any terminal or unknown case first.
            if ph is not None:
                _progress(owner_id,ph,arm,phase,'restart_required',store,error=error,new_terminal_cases=committed)
            code=RESTART
            return code
        finally:
            append(Path(common.OUT)/'worker_owner_receipts.jsonl',dict(owner_id=owner_id,
                plan_sha256=ph,arm=arm,phase=phase,pid=os.getpid(),started_unix=started,
                finished_unix=time.time(),seconds=time.time()-started,exit_code=code,
                error=error,new_terminal_cases=committed,
                physical_starts=len(store.starts) if store else None,
                terminal_cases=len(store.results) if store else None))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--arm',required=True,choices=['base','insight'])
    parser.add_argument('--owner-id',required=True)
    parser.add_argument('--phase',required=True,choices=['interface','full'])
    parser.add_argument('--gpu',type=int)
    parser.add_argument('--execute',action='store_true')
    args=parser.parse_args()
    if not args.execute:
        parser.error('Native generation requires --execute')
    try:
        code=execute(args.arm,args.owner_id,args.phase,gpu=args.gpu)
    except (ContractError,DurabilityError):
        code=FATAL
    raise SystemExit(code)


if __name__=='__main__':
    main()
