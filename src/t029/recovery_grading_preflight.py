"""Freeze unchanged scoring/statistics for the isolated recovery before judging."""
from datetime import datetime,timezone
import hashlib
import json
from pathlib import Path

from src.t029 import grade,analyze
from src.t029.runner import save

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'research/results/T029_r2'
PARENT=ROOT/'research/results/T029'


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    if (OUT/'grading_freeze.json').exists():raise ValueError('Recovery grading already frozen')
    assert not (OUT/'judge_requests.jsonl').exists() and not (OUT/'judgments.jsonl').exists()
    args=grade.parser().parse_args(['check','--plan',str(OUT/'plan.json'),'--scores',str(OUT/'judgments.jsonl'),
                                  '--judge-requests',str(OUT/'judge_requests.jsonl')])
    plan,ph,cases=grade.load_plan(args)
    old=json.loads((PARENT/'plan.json').read_text());carry=json.loads((OUT/'carryover.json').read_text())
    assert plan['cases']==old['cases'] and plan['analysis']==old['analysis'] and plan['cubes']==old['cubes']
    assert analyze.contrasts(plan)==analyze.contrasts(old)
    assert len(grade.planned_keys(cases))==31831 and len(cases)==1091
    assert plan['config']['new_judge_limit']==31720==32000-carry['spent_judge']
    assert len(analyze.anomalous_ids(cases)[0])==19
    old_freeze=json.loads((PARENT/'grading_freeze.json').read_text())
    for path,expected in old_freeze['sources'].items():assert sha(path)==expected,path
    probe=grade.verified_probe()
    proof=dict(version='T029_r2_scoring_statistics_zero_API_preflight_v1',created_utc=datetime.now(timezone.utc).isoformat(),
        plan_sha256=ph,freeze_sha256=sha(OUT/'freeze.json'),cases=1091,all_jobs=31831,
        contrast_count=len(analyze.contrasts(plan)[0]),source_sha256=sha(__file__),new_API_calls=0,
        judge_requests_before_freeze=0,probe=probe,
        unchanged_original_scoring_source=True,all133_coefficient_backgrounds_identical=True,
        exact_cohort_and_analysis_rules_unchanged=True,remaining_judge_budget=31720,
        historical_unit_preflight=dict(path=str(PARENT/'grading_preflight.json'),sha256=sha(PARENT/'grading_preflight.json'),
            scope='Unchanged grader/statistics source unit fixtures inherited; new plan/source/GT/budget/coefficient binding rechecked here.'))
    save(OUT/'grading_preflight.json',proof)
    old_freeze.update(version='T029_r2_grading_statistics_freeze_v1',created_utc=datetime.now(timezone.utc).isoformat(),
        plan_sha256=ph,new_physical_judge_limit=31720,preflight_sha256=sha(OUT/'grading_preflight.json'),
        parent_grading_freeze_sha256=sha(PARENT/'grading_freeze.json'),parent_judge_calls_counted=280,
        judge_requests_before_freeze=0,judge_count_scope='This isolated fresh segment only; all parent280 calls remain counted in carryover.',
        historical_pair_audit_sha256=sha(PARENT/'historical_pair_audit.json'))
    for name in ('recovery_aux.py','recovery_grading_preflight.py'):
        path=ROOT/'src/t029'/name;old_freeze['sources'][str(path)]=sha(path)
    save(OUT/'grading_freeze.json',old_freeze)
    print(json.dumps(dict(passed=True,plan_sha256=ph,grading_freeze_sha256=sha(OUT/'grading_freeze.json'),
                         remaining_judge_budget=31720,new_API_calls=0)))


if __name__=='__main__':main()
