"""Freeze a new T051 plan from the expired, unexecuted T047 study; no API calls."""
import argparse
from copy import deepcopy
import json
from pathlib import Path
import time

from src.t047.common import load_frozen as load_original
from src.t051.common import ROOT, ART, OUT, ARMS, digest, immutable, process_identity, require_server_identity, sha

OLD = ROOT / 'research/results/T047'
OLD_PLAN_SHA = '3330a1eec0910b25b55799c5788abef13dc405de7790ca05d55b059be38e29c6'
OLD_PUBLIC_SHA = 'fa21e6f6067dd8362cf83f1b7a8eb504a3c9014606673d1b53e48eb8ee2fec0b'
OLD_PRIVATE_SHA = 'b428815c0411fd57244e4ba901d042fdc7a730e20e5593061900a45d1aef0c23'


def require(condition, message):
    if not condition: raise ValueError(message)


def check_original_no_requests():
    for name in ('workflow_started.json', 'workflow_launch.json', 'generation_requests.jsonl', 'judge_requests.jsonl'):
        require(not (OLD/name).exists(), 'T047 already started or has requests: ' + name)
    require(not list((OLD/'arms').glob('*/results.jsonl')), 'T047 arm result exists')
    for name, expected in [('plan.json', OLD_PLAN_SHA), ('public_freeze.json', OLD_PUBLIC_SHA), ('freeze.json', OLD_PRIVATE_SHA)]:
        require(sha(OLD/name) == expected, 'T047 frozen identity differs: ' + name)
    review = json.loads((OLD/'independent_frozen_input_review.json').read_text())
    require(review['status']=='PASS' and review['plan_sha256']==OLD_PLAN_SHA and review['model_api_calls']==0 and review['judge_api_calls']==0,
            'T047 independent input review missing')


def frozen_plan(original, ready, now):
    plan = deepcopy(original)
    # The private loader appends private artifacts; this plan stays strictly public.
    for name in ('truth_cases','reference_cases','reference_generation_requests','reference_judge_requests',
                 'original_cases','original_plan','original_freeze','c2_plan','c2_freeze','c2_independent_final_audit'):
        plan['artifacts'].pop(name, None)
    plan.update(experiment='T051', predecessor_plan_sha256=OLD_PLAN_SHA, frozen_unix=now,
                deadline_unix=min(now+21600, ready['deadline_unix']),
                service_configuration_difference='gpu-memory-utilization 0.54 versus original 0.70; new service process')
    return plan


def prepare():
    require(not any((OUT/name).exists() for name in ('plan.json','freeze.json','public_freeze.json','workflow_started.json','generation_requests.jsonl','judge_requests.jsonl')),
            'T051 already frozen or executed')
    check_original_no_requests()
    old_plan, ph, cases = load_original(OLD, public_only=False)
    require(ph==OLD_PLAN_SHA and len(cases)==166 and old_plan['limits']=={'generation_http':332,'judge_http':400,'per_case_per_arm_generation_http':1},
            'T047 cohort or bounds differ')
    # Independently verify all 332 actual canonical wire payloads and the matching contract.
    from src.t051.common import read_wire
    from src.t051.runner import validate_payload
    for case in cases:
        for arm in ARMS:
            validate_payload(read_wire(case['target_payloads'][arm]['spec']), case, arm)
    ready_path, server_path, weights_path = ART/'server_ready.json', ART/'server.json', ART/'model_verification.json'
    ready = json.loads(ready_path.read_text()); server=json.loads(server_path.read_text()); weights=json.loads(weights_path.read_text())
    require(all(ready[k]==server[k] for k in ('pid','pgid','command','gpus','quantization','deadline_unix','model_verification_sha256')),
            'Ready and owner receipt identity differ')
    require(ready['pid']==ready['pgid'] and ready['gpus']==[2] and ready['quantization'] is None and ready['health_status']==200,
            'New server identity differs')
    require(ready['gpu_memory_utilization']==.54 and ready['original_gpu_memory_utilization']==.70 and ready['model_verification_sha256']==sha(weights_path),
            'GPU or weight verification binding differs')
    require(weights['status']=='PASS' and len(weights['checks'])==17, 'Model verification missing')
    for item in weights['checks']:
        path=Path(item['path']); require(path.stat().st_size==item['bytes'] and path.stat().st_mtime <= weights['unix'], 'Model file changed since verification')
    from scripts.t051_serve import command, verify_prior_failure
    prior_failure = verify_prior_failure()
    require(ready['prior_t050_failure_sha256']==prior_failure, 'Prior failed startup receipt differs')
    require(ready['command']==command(), 'Actual server argv differs')
    livecmd=(Path('/proc')/str(ready['pid'])/'cmdline').read_bytes().rstrip(b'\0').split(b'\0')
    require([s.decode() for s in livecmd]==ready['command'], 'Live server argv differs')
    require(ready['engine_pid'] in __import__('scripts.t051_serve',fromlist=['descendants']).descendants(ready['pid']), 'Engine is not an owned descendant')
    now=time.time(); require(ready['deadline_unix']-now>600, 'Too little time remains')
    plan=frozen_plan(old_plan,ready,now)
    config=deepcopy(old_plan['shared_server_identity']['model_config_sha256'])
    config.update({str(x):sha(x) for x in (ready_path,server_path,weights_path)})
    plan['shared_server_identity']=dict(processes=[process_identity(ready['pid']),process_identity(ready['engine_pid'])],model_config_sha256=config,
                                          service_ready_sha256=sha(ready_path), old_server_continuous=False)
    require_server_identity(plan)
    old_public=json.loads((OLD/'public_freeze.json').read_text()); old_private=json.loads((OLD/'freeze.json').read_text())
    public_sources=deepcopy(old_public['sources']); private_sources=deepcopy(old_private['sources'])
    new_sources=list((ROOT/'src/t051').glob('*.py'))+[ROOT/'scripts/t051_study.py',ROOT/'scripts/t051_serve.py',ROOT/'scripts/t051_postfreeze_review.py',ROOT/'research/protocols/T051_arbitration_relaunch.md']
    for path in new_sources:
        private_sources[str(path)]=sha(path)
        if path.name not in ('analysis.py','test_analysis.py'): public_sources[str(path)]=sha(path)
    public_resources=deepcopy(old_public['prepared_resources'])
    public_resources.update({str(x):sha(x) for x in (OLD/'plan.json',OLD/'public_freeze.json',OLD/'independent_frozen_input_review.json',ready_path,server_path,weights_path)})
    public_resources.update(prior_failure)
    private_resources=deepcopy(old_private['prepared_resources']); private_resources.update(public_resources)
    private_resources[str(OLD/'freeze.json')]=OLD_PRIVATE_SHA
    immutable(OUT/'plan.json', plan)
    public=dict(old_public,plan_sha256=sha(OUT/'plan.json'),sources=public_sources,prepared_resources=public_resources)
    immutable(OUT/'public_freeze.json',public)
    private=dict(old_private,plan_sha256=sha(OUT/'plan.json'),sources=private_sources,prepared_resources=private_resources,
                 public_freeze_sha256=sha(OUT/'public_freeze.json'))
    immutable(OUT/'freeze.json',private)
    return dict(status='FROZEN',plan_sha256=sha(OUT/'plan.json'),previous_plan_sha256=ph,deadline_unix=plan['deadline_unix'],
                actual_payloads_checked=332,model_api_calls=0,judge_api_calls=0)


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--freeze',action='store_true');a=p.parse_args(argv)
    if not a.freeze: p.error('Explicit --freeze required')
    print(json.dumps(prepare(),sort_keys=True))


if __name__=='__main__': main()
