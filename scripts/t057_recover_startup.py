"""Explicit zero-question startup recovery; archive first, then freeze a delta."""
import argparse
import copy
import json
import os
from pathlib import Path
import shutil
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from src.t053.runtime import save,sha,process_start_ticks
from src.t057.common import ART,OUT

INITIAL_SHA='eee75680019b9257e6930aa93b410e205a34f1eb6e1bbe2b40c6408fc78a0ad0'
ARCHIVE=OUT/'startup_attempts/attempt0'


def alive(pid,ticks):
    try:
        return process_start_ticks(int(pid))==ticks and (Path('/proc')/str(pid)/'stat').read_text().rsplit(')',1)[1].split()[0]!='Z'
    except (FileNotFoundError,ProcessLookupError):return False


def archive():
    if ARCHIVE.exists():raise RuntimeError('Initial attempt already archived')
    if sha(OUT/'plan.json')!=INITIAL_SHA:raise RuntimeError('Unexpected initial plan')
    if any((OUT/p).exists() for p in ('generation_requests.jsonl','extractions.jsonl','judgments.jsonl','arms')):
        raise RuntimeError('Recovery is restricted to zero-question startup failure')
    plan=json.loads((OUT/'plan.json').read_text())
    roles={}
    for role in ('extractor','mineru'):
        d=ART/'services'/role
        r=json.loads((d/'server_released.json').read_text())
        if r['plan_sha256']!=INITIAL_SHA or r.get('released') is not True or r.get('cleanup_pending_pids') or (d/'server_ready.json').exists():
            raise RuntimeError('Initial service not completely released without readiness')
        if any(alive(p,t) for p,t in r['observed_owned_processes'].items()):raise RuntimeError('Initial worker remains alive')
        roles[role]=r
    launch=json.loads((OUT/'launch.json').read_text())
    if alive(launch['pid'],launch['proc_start_ticks']):raise RuntimeError('Initial controller remains alive')
    ARCHIVE.mkdir(parents=True)
    redirects={}
    for path,expected in plan['manifest'].items():
        p=Path(path)
        if p.is_relative_to(ROOT):
            if sha(p)!=expected:raise RuntimeError('Source changed before archive: '+path)
            target=ARCHIVE/'source_snapshot'/p.relative_to(ROOT)
            target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(p,target)
            redirects[path]=dict(path=str(target),sha256=expected)
    keep={'startup_attempts','preparation','audit_sources','source_review_rubric.md',
          'training_overlap_review.md','first_startup_failure_review.json','.controller.lock'}
    for p in list(OUT.iterdir()):
        if p.name in keep:continue
        target=ARCHIVE/p.name
        p.rename(target)
        if target.is_file():redirects[str(p)]=dict(path=str(target),sha256=sha(target))
        else:
            for f in target.rglob('*'):
                if f.is_file():redirects[str(p/f.relative_to(target))]=dict(path=str(f),sha256=sha(f))
    art_target=ART/'startup_attempts/attempt0/services'
    art_target.parent.mkdir(parents=True,exist_ok=True)
    (ART/'services').rename(art_target)
    for f in art_target.rglob('*'):
        if f.is_file():redirects[str(ART/'services'/f.relative_to(art_target))]=dict(path=str(f),sha256=sha(f))
    save(ARCHIVE/'archive.json',dict(experiment='T057',initial_plan_sha256=INITIAL_SHA,
         archived_unix=time.time(),zero_scientific_requests=True,zero_judge_requests=True,
         initial_services_path=str(art_target),redirects=redirects,
         original_deadline_unix=plan['deadline_unix'],
         extraction_phase_deadline_unix=min(v['started_unix'] for v in roles.values())+plan['service_seconds']))
    print(json.dumps(dict(archived=str(ARCHIVE),files=len(redirects))))


def freeze():
    if (OUT/'plan.json').exists():raise RuntimeError('Active plan already exists')
    before=json.loads((ARCHIVE/'plan.json').read_text())
    archive=json.loads((ARCHIVE/'archive.json').read_text())
    if sha(ARCHIVE/'plan.json')!=INITIAL_SHA:raise RuntimeError('Initial plan archive changed')
    for s in archive['redirects'].values():
        if sha(s['path'])!=s['sha256']:raise RuntimeError('Archived original changed')
    receipt=ART/'compiler_preflight_receipt.json'
    checked=json.loads(receipt.read_text())
    if (checked.get('status')!='PASS_CPU_COMPILE_AND_LOAD' or checked.get('returncode')!=0
            or checked.get('model_calls')!=0 or checked.get('gpu_services_started')!=0):
        raise RuntimeError('Real CPU sampling JIT preflight has not passed')
    build_env=checked['environment']
    if (build_env['CUDA_HOME']!='/usr/local/cuda-12.9' or build_env['FLASHINFER_JIT_DEBUG']!='0'
            or build_env['CUDA_VISIBLE_DEVICES']!=''):
        raise RuntimeError('Compiler preflight environment differs')
    plan=copy.deepcopy(before)
    for role,cfg in plan['services'].items():
        cfg['cuda_home']=build_env['CUDA_HOME']
        cfg['flashinfer_workspace_base']=build_env['FLASHINFER_WORKSPACE_BASE']
        if role in ('extractor','mineru'):
            cfg['phase_deadline_unix']=archive['extraction_phase_deadline_unix']
    # Only already-frozen repository sources may have changed in this delta.
    changes={}
    for path,expected in before['manifest'].items():
        p=Path(path)
        if p.is_relative_to(ROOT):
            actual=sha(p)
            if actual!=expected:changes[path]=dict(before=expected,after=actual)
            plan['manifest'][path]=actual
    allowed={'src/t057/service.py','src/t057/test_transport.py','scripts/t057_analyze.py',
             'src/t057/test_analyze.py','research/protocols/T057_agenticocr_pilot.md'}
    if any(str(Path(p).relative_to(ROOT)) not in allowed for p in changes):raise RuntimeError('Unexpected scientific source delta')
    for p in (Path(__file__).resolve(),receipt):plan['manifest'][str(p)]=sha(p)
    plan['created_unix']=time.time()
    plan['recovery']=dict(kind='explicit_one_startup_environment_recovery',
        initial_plan_path=str(ARCHIVE/'plan.json'),initial_plan_sha256=INITIAL_SHA,
        archive_path=str(ARCHIVE/'archive.json'),archive_sha256=sha(ARCHIVE/'archive.json'),
        initial_services_path=archive['initial_services_path'],
        reason='Inherited colon-list CUDA_HOME produced invalid FlashInfer nvcc path before readiness',
        compiler_preflight_path=str(receipt),compiler_preflight_sha256=sha(receipt),
        source_changes=changes,scientific_requests_before_recovery=0,judge_requests_before_recovery=0,
        original_extraction_phase_deadline_unix=archive['extraction_phase_deadline_unix'],
        absolute_research_deadline_not_reset=True)
    if time.time()>=plan['deadline_unix']:raise RuntimeError('Original absolute deadline reached')
    save(OUT/'plan.json',plan)
    save(OUT/'freeze.json',dict(experiment='T057',plan_sha256=sha(OUT/'plan.json'),created_unix=time.time(),
         original_plan_sha256=INITIAL_SHA,source_delta=changes,scientific_model_calls=0,judge_calls=0,
         original_deadline_unix=plan['deadline_unix'],extraction_phase_deadline_unix=archive['extraction_phase_deadline_unix']))
    print(json.dumps(dict(plan_sha256=sha(OUT/'plan.json'),changed_sources=list(changes))))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('mode',choices=['archive','freeze']);p.add_argument('--execute',action='store_true');a=p.parse_args()
    if not a.execute:p.error('Explicit --execute is required')
    (archive if a.mode=='archive' else freeze)()
