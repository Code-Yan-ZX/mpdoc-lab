"""Freeze one explicitly registered, zero-question startup/profile recovery."""
import argparse
import copy
import json
from pathlib import Path
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from src.t053.runtime import save,sha
from src.t057.common import ART,OUT

PRIOR_SHA='5899047bbd66ba78321baf9754a8395c8e23809086583056ef57dcb21edf19c2'


def freeze():
    if (OUT/'plan.json').exists():raise RuntimeError('Active plan already exists')
    first=OUT/'startup_attempts/attempt0'
    second=OUT/'startup_attempts/attempt1'
    before=json.loads((second/'plan.json').read_text())
    origin=json.loads((first/'plan.json').read_text())
    archive=json.loads((second/'archive.json').read_text())
    if sha(second/'plan.json')!=PRIOR_SHA:raise RuntimeError('Prior plan identity differs')
    if sha(first/'plan.json')!=before['recovery']['initial_plan_sha256']:
        raise RuntimeError('Original plan identity differs')
    if archive['initial_plan_sha256']!=PRIOR_SHA or archive['inactive_observed_processes']!=10:
        raise RuntimeError('Second archive identity differs')
    if not archive['zero_scientific_requests'] or not archive['zero_judge_requests']:
        raise RuntimeError('Recovery is restricted to zero-question startup failure')
    for record in archive['redirects'].values():
        if sha(record['path'])!=record['sha256']:raise RuntimeError('Archived prior bytes changed')
    plan=copy.deepcopy(before)
    changed={}
    allowed={'research/protocols/T057_agenticocr_pilot.md','scripts/t057_analyze.py',
             'src/t057/service.py','src/t057/controller.py','src/t057/test_analyze.py',
             'src/t057/test_controller.py','src/t057/test_transport.py'}
    for path,expected in origin['manifest'].items():
        p=Path(path)
        if p.is_relative_to(ROOT):
            actual=sha(p)
            if actual!=expected:
                if str(p.relative_to(ROOT)) not in allowed:raise RuntimeError('Unexpected source delta: '+path)
                changed[path]=dict(before=expected,after=actual)
    for path in before['manifest']:
        p=Path(path)
        if p.is_relative_to(ROOT):plan['manifest'][path]=sha(p)
    plan['manifest'][str(Path(__file__).resolve())]=sha(__file__)
    # Operational changes live in frozen controller/command source; all role
    # image/context/weight/memory settings and absolute deadlines stay identical.
    plan['created_unix']=time.time()
    plan['recovery']['source_changes']=changed
    plan['recovery']['additional_startup_failures']=[dict(
        kind='explicit_zero_question_profile_recovery',
        initial_plan_path=str(second/'plan.json'),initial_plan_sha256=PRIOR_SHA,
        archive_path=str(second/'archive.json'),archive_sha256=sha(second/'archive.json'),
        initial_services_path=archive['initial_services_path'],
        scientific_requests_before_recovery=0,judge_requests_before_recovery=0,
        inactive_observed_processes=10,
        reason='KV cache profile failed before readiness; concurrent loading and unused video profiling',
        original_extraction_phase_deadline_unix=archive['extraction_phase_deadline_unix'])]
    if plan['deadline_unix']!=origin['deadline_unix'] or any(
            plan['services'][r]['phase_deadline_unix']!=before['recovery']['original_extraction_phase_deadline_unix']
            for r in ('extractor','mineru')):raise RuntimeError('An original deadline changed')
    if time.time()>=plan['deadline_unix']:raise RuntimeError('Original absolute deadline reached')
    save(OUT/'plan.json',plan)
    save(OUT/'freeze.json',dict(experiment='T057',plan_sha256=sha(OUT/'plan.json'),created_unix=time.time(),
         previous_plan_sha256=PRIOR_SHA,original_plan_sha256=sha(first/'plan.json'),
         declared_source_changes=changed,scientific_model_requests=0,judge_requests=0,
         registered_failed_startups=2,model_arguments_change='image-only domain: video limit explicitly zero',
         startup_order='MinerU ready before extractor launch',
         research_deadline_unix=plan['deadline_unix'],
         extraction_phase_deadline_unix=plan['services']['extractor']['phase_deadline_unix']))
    print(json.dumps(dict(plan_sha256=sha(OUT/'plan.json'),source_changes=list(changed))))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--execute',action='store_true');a=p.parse_args()
    if not a.execute:p.error('Explicit --execute required')
    freeze()
