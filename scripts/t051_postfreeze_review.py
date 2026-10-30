"""T051 implementer pre-request review of actual freeze; no service or API calls.

Requires an already-live, independently started T051 owner and its completed
freeze. It hashes immutable files and checks process identities but never
starts/stops a process, contacts the model, or sends a judge request.
"""
import argparse
import builtins
from contextlib import ExitStack
import io
import json
import os
from pathlib import Path
import time
from unittest.mock import patch

from src.t051.common import ART, OUT, ARMS, digest, load_frozen, read_wire, require_server_identity, rows, save, sha
from src.t051.prepare import OLD, OLD_PLAN_SHA, check_original_no_requests
from src.t051.runner import validate_payload
from scripts.t051_serve import command, descendants, server_socket_owned, verify_weights, verify_prior_failure


def check(condition, message):
    if not condition: raise ValueError(message)


def run_review():
    began=time.time()
    check_original_no_requests()
    for name in ('workflow_started.json','workflow_launch.json','generation_requests.jsonl','judge_requests.jsonl'):
        check(not (OUT/name).exists(), 'T051 already launched or requested: '+name)
    check(not list((OUT/'arms').glob('*/results.jsonl')), 'T051 result already exists')
    oldplan=json.loads((OLD/'plan.json').read_text())
    oldpublic=json.loads((OLD/'public_freeze.json').read_text())
    oldprivate=json.loads((OLD/'freeze.json').read_text())
    public=json.loads((OUT/'public_freeze.json').read_text())
    private=json.loads((OUT/'freeze.json').read_text())
    for category in ('sources','prepared_resources'):
        check(all(public[category].get(k)==v for k,v in oldpublic[category].items()), 'Public predecessor binding dropped: '+category)
        check(all(private[category].get(k)==v for k,v in oldprivate[category].items()), 'Private predecessor binding dropped: '+category)
    check(public['sources'].get(str(Path(__file__).resolve())) == sha(Path(__file__)), 'Review source is not frozen')
    private_paths=set(private['prepared_resources'])-set(public['prepared_resources'])
    private_paths.update([str(OUT/'freeze.json'),str(OLD/'freeze.json'),private['private_artifacts_manifest']['path']])
    private_roots=[Path('/home/yzx/doct/artifacts/T047/private'),Path('/home/yzx/doct/artifacts/T045/judge_results'),
                   Path('/home/yzx/doct/artifacts/T046/judge_results')]
    opened=[]
    original_path_open, original_builtin_open, original_io_open, original_os_open=Path.open,builtins.open,io.open,os.open
    def track(path):
        try: opened.append(str(Path(os.fspath(path)).absolute()))
        except (TypeError,ValueError): pass
    def path_open(self,*args,**kwargs): track(self); return original_path_open(self,*args,**kwargs)
    def builtin_open(path,*args,**kwargs): track(path); return original_builtin_open(path,*args,**kwargs)
    def io_open(path,*args,**kwargs): track(path); return original_io_open(path,*args,**kwargs)
    def os_open(path,*args,**kwargs): track(path); return original_os_open(path,*args,**kwargs)
    with ExitStack() as stack:
        for obj,name,func in [(Path,'open',path_open),(builtins,'open',builtin_open),(io,'open',io_open),(os,'open',os_open)]:
            stack.enter_context(patch.object(obj,name,func))
        plan, ph, cases=load_frozen(public_only=True)
        for case in cases:
            for arm in ARMS: validate_payload(read_wire(case['target_payloads'][arm]['spec']),case,arm)
    check(len(cases)==166 and len({x['sample_id'] for x in cases})==166, 'T051 cohort differs')
    check(digest(cases)==digest(rows(oldplan['artifacts']['public_cases']['path'])), 'Original case content or order changed')
    check(not any(x in private_paths or any(Path(x).is_relative_to(root) for root in private_roots) for x in opened),
          'Public generation load opened a private input')
    expected_open=[str(OUT/'plan.json'),str(OUT/'public_freeze.json'),plan['artifacts']['public_cases']['path']]
    check(all(x in opened for x in expected_open), 'Public file-open instrumentation did not capture required inputs')
    allowed={'experiment','predecessor_plan_sha256','frozen_unix','deadline_unix','service_configuration_difference','shared_server_identity'}
    for key in set(oldplan)|set(plan):
        if key not in allowed: check(oldplan.get(key)==plan.get(key), 'Plan field differs from T047: '+key)
    check(plan['experiment']=='T051' and plan['predecessor_plan_sha256']==OLD_PLAN_SHA, 'Predecessor plan binding differs')
    check(plan['artifacts']==oldplan['artifacts'], 'Public artifact mapping differs')
    check(plan['limits']=={'generation_http':332,'judge_http':400,'per_case_per_arm_generation_http':1}, 'Request bounds differ')
    check(plan['model']=='Qwen3.5-9B' and plan['model_alias']=='docmemo-model', 'Model differs')
    check(plan['deadline_unix']>time.time(), 'Deadline reached during review')
    prior_failure=verify_prior_failure()
    check(all(public['prepared_resources'].get(k)==v for k,v in prior_failure.items()), 'Prior failed startup evidence not bound')
    ready_path=ART/'server_ready.json'; server_path=ART/'server.json'; weights_path=ART/'model_verification.json'
    ready=json.loads(ready_path.read_text()); server=json.loads(server_path.read_text()); weight_receipt=json.loads(weights_path.read_text())
    identity=plan['shared_server_identity']
    check(identity['service_ready_sha256']==sha(ready_path), 'Ready receipt not bound')
    check(ready['prior_t050_failure_sha256']==prior_failure, 'Prior failed startup receipt differs')
    check(ready['pid']==ready['pgid']==server['pid'] and ready['engine_pid'] in descendants(ready['pid']), 'Server or engine identity differs')
    check(server_socket_owned(ready['pid']), 'HTTP listener is not owned by bound server process')
    check(ready['command']==server['command']==command(), 'Command differs from original except 0.54 memory utilization')
    cmd=(Path('/proc')/str(ready['pid'])/'cmdline').read_bytes().rstrip(b'\0').split(b'\0')
    check([x.decode() for x in cmd]==ready['command'], 'Live argv differs')
    live_env=(Path('/proc')/str(ready['pid'])/'environ').read_bytes().split(b'\0')
    check(b'CUDA_VISIBLE_DEVICES=2' in live_env, 'Live GPU visibility differs')
    check(ready['gpus']==[2] and ready['quantization'] is None and ready['gpu_memory_utilization']==.54 and ready['health_status']==200, 'GPU, quantization, utilization, or health differs')
    matches=[m for m in ready['models_response']['data'] if m['id']=='docmemo-model' and m['root']==plan['model_path'] and m['max_model_len']==131072]
    check(len(matches)==1, 'Bound model listing differs')
    check(ready['model_verification_sha256']==sha(weights_path) and weight_receipt['status']=='PASS', 'Weight receipt differs')
    require_server_identity(plan)
    freshly_verified=verify_weights()
    check(freshly_verified==weight_receipt['checks'] and len(freshly_verified)==17, 'Historical weight recheck differs')
    private_plan,private_ph,private_cases=load_frozen(public_only=False)
    check(private_ph==ph and digest(private_cases)==digest(cases), 'Private and public cohorts or plans differ')
    check(public['plan_sha256']==ph and private['plan_sha256']==ph and private['public_freeze_sha256']==sha(OUT/'public_freeze.json'), 'Freeze binding differs')
    check(time.time()<plan['deadline_unix'], 'Deadline expired before audit ended')
    require_server_identity(plan)
    return dict(status='PASS_IMPLEMENTER_REVIEW',plan_sha256=ph,predecessor_plan_sha256=OLD_PLAN_SHA,
        live_server_pid=ready['pid'], live_engine_pid=ready['engine_pid'],server_ready_sha256=sha(ready_path),
        weights_rehashed=17, case_count=len(cases),payload_count=2*len(cases),
        public_file_open_count=len(opened),public_private_reads=0,
        public_trace_hooks=['Path.open','builtins.open','io.open','os.open'],
        prior_public_resources_unchanged=True,private_freeze_passed=True,model_api_calls=0,judge_api_calls=0,service_starts=0,
        review_type='implementer self-review; independent reviewer still required',errors=[],seconds=time.time()-began,
        limitation='Live service/GPU runtime configuration differs from original by explicit GPU memory utilization 0.54 versus 0.70 and new process identity.')


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True);a=p.parse_args(argv)
    try: result=run_review()
    except Exception as exc:
        result=dict(status='FAIL_IMPLEMENTER_REVIEW',error_type=type(exc).__name__,error=str(exc),
                    model_api_calls=0,judge_api_calls=0,service_starts=0)
    save(a.output,result);print(json.dumps(result,sort_keys=True))
    if result['status']!='PASS_IMPLEMENTER_REVIEW': raise SystemExit(1)


if __name__=='__main__': main()
