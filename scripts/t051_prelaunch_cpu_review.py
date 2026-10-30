"""Replay T051 predecessor/public isolation and owner checks without server/API.

Writes only the requested review receipt; temporary synthetic plan is never a
T051 freeze and is not valid for dispatch. The real service identity requires a
separate live review after startup and actual freeze.
"""
import argparse
import builtins
from contextlib import ExitStack
from copy import deepcopy
import io
import json
import os
from pathlib import Path
import subprocess
import tempfile
import time
from unittest.mock import patch

from src.t047.common import load_frozen as original_load
from src.t051.common import ROOT, ARMS, digest, encoded, load_frozen, read_wire, rows, sha, save
from src.t051.prepare import (OLD, OLD_PLAN_SHA, check_original_no_requests, frozen_plan)
from src.t051.runner import validate_payload


def review():
    start=time.time()
    check_original_no_requests()
    original=json.loads((OLD/'plan.json').read_text())
    public_manifest=json.loads((OLD/'public_freeze.json').read_text())
    private_manifest=json.loads((OLD/'freeze.json').read_text())
    private_paths=set(private_manifest['prepared_resources'])-set(public_manifest['prepared_resources'])
    private_paths.update([str(OLD/'freeze.json'),private_manifest['private_artifacts_manifest']['path']])
    private_roots=[Path('/home/yzx/doct/artifacts/T047/private'),Path('/home/yzx/doct/artifacts/T045/judge_results'),
                   Path('/home/yzx/doct/artifacts/T046/judge_results')]
    errors=[]
    source_comparisons={}
    for name in ('common.py','runner.py','grade.py','analysis.py'):
        expected=(ROOT/'src/t047'/name).read_text()
        expected=(expected.replace('src.t047.common','src.t051.common').replace('src.t047.runner','src.t051.runner')
            .replace('src.t047 import grade','src.t051 import grade').replace('src.t047.grade','src.t051.grade')
            .replace('src.t047.analysis','src.t051.analysis').replace("artifacts/T047'", "artifacts/T051'")
            .replace("research/results/T047'", "research/results/T051'").replace('T047','T051').replace('t047.grade','t051.grade'))
        actual=(ROOT/'src/t051'/name).read_text()
        same=actual==expected
        source_comparisons[name]=same
        if not same: errors.append('Adapted module differs beyond mechanical identity changes: '+name)
    ready={'deadline_unix':time.time()+12*3600}
    synthetic=frozen_plan(original,ready,time.time())
    allowed={'experiment','predecessor_plan_sha256','frozen_unix','deadline_unix','service_configuration_difference'}
    for key in set(original)|set(synthetic):
        if key not in allowed and original.get(key)!=synthetic.get(key): errors.append('Unexpected plan change: '+key)
    if synthetic['artifacts']!=original['artifacts']: errors.append('Public artifact mapping changed')
    if synthetic['limits']!={'generation_http':332,'judge_http':400,'per_case_per_arm_generation_http':1}: errors.append('Limits differ')
    # Deliberately synthetic identity: only the production loader's file boundary
    # is under test; it cannot be used to dispatch or claim live readiness.
    synthetic['shared_server_identity']={'processes':[],'model_config_sha256':{},'service_ready_sha256':'synthetic'}
    opened=[]
    orig_path_open=Path.open
    orig_builtin_open=builtins.open
    orig_io_open=io.open
    orig_os_open=os.open
    def track_path(path):
        try: opened.append(str(Path(os.fspath(path)).absolute()))
        except (TypeError,ValueError): pass
    def path_open(self,*args,**kwargs): track_path(self);return orig_path_open(self,*args,**kwargs)
    def builtin_open(path,*args,**kwargs): track_path(path);return orig_builtin_open(path,*args,**kwargs)
    def io_open(path,*args,**kwargs): track_path(path);return orig_io_open(path,*args,**kwargs)
    def os_open(path,*args,**kwargs): track_path(path);return orig_os_open(path,*args,**kwargs)
    with tempfile.TemporaryDirectory(prefix='t051-review-') as td:
        d=Path(td)
        (d/'plan.json').write_bytes(encoded(synthetic)+b'\n')
        manifest=deepcopy(public_manifest);manifest['plan_sha256']=sha(d/'plan.json')
        (d/'public_freeze.json').write_bytes(encoded(manifest)+b'\n')
        (d/'freeze.json').write_text('PRIVATE FILE MUST NOT BE OPENED')
        with ExitStack() as stack:
            for obj,name,func in [(Path,'open',path_open),(builtins,'open',builtin_open),(io,'open',io_open),(os,'open',os_open)]:
                stack.enter_context(patch.object(obj,name,func))
            loaded,ph,cases=load_frozen(d,public_only=True)
            for case in cases:
                for arm in ARMS: validate_payload(read_wire(case['target_payloads'][arm]['spec']),case,arm)
        if len(cases)!=166 or len({c['sample_id'] for c in cases})!=166: errors.append('Case identity mismatch')
        original_cases=rows(original['artifacts']['public_cases']['path'])
        if digest(cases)!=digest(original_cases): errors.append('Case order or content differs')
        if any(str(d/'freeze.json')==x or x in private_paths or any(Path(x).is_relative_to(p) for p in private_roots) for x in opened):
            errors.append('Generation-side public load opened a private input')
        required=[str(d/'plan.json'),str(d/'public_freeze.json'),original['artifacts']['public_cases']['path']]
        if any(x not in opened for x in required): errors.append('File-access tracing missed a required public input')
    # These are mock-only tests: no service, GPU, or HTTP. They verify cleanup
    # decisions for this owner and rejection of foreign/stale markers.
    cmd=['/home/yzx/doct/artifacts/envs/mpdoc/bin/python','-m','unittest','scripts.test_t051_serve','scripts.test_t051_study',
         'src.t051.test_runner','src.t051.test_grade','src.t051.test_analysis']
    completed=subprocess.run(cmd,cwd=ROOT,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,timeout=120)
    if completed.returncode: errors.append('T051 offline safety test suite failed')
    return dict(status='PASS_SYNTHETIC_PRE_SERVICE' if not errors else 'FAIL',errors=errors,
        previous_plan_sha256=OLD_PLAN_SHA, cases=len(cases), payloads_verified=2*len(cases),
        original_cohort_and_public_artifacts_unchanged=True, independent_new_live_service_or_actual_freeze_verified=False,
        source_mechanical_comparison=source_comparisons, public_read_trace_count=len(opened),
        private_reads_found=any('private input' in e for e in errors),
        public_trace_hooks=['Path.open','builtins.open','io.open','os.open'],
        safety_test_exit_code=completed.returncode,safety_test_output=completed.stdout[-3000:],
        model_api_calls=0,judge_api_calls=0,service_starts=0, seconds=time.time()-start,
        limitations=['Synthetic plan tests isolation only; review actual plan, server process, weights and receipt before first request.',
                     'T047 precursor labels are exposed development results; this review does not establish novelty or SOTA.'])


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True);a=p.parse_args(argv)
    result=review();save(a.output,result);print(json.dumps(result,sort_keys=True));
    if result['errors']: raise SystemExit(1)


if __name__=='__main__': main()
