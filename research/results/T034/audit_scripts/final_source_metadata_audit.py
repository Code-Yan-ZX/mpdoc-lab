"""Verify final source-review metadata after the independent full audit reruns."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

OUT = Path(__file__).resolve().parents[1]


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--analysis-sha256', required=True)
    parser.add_argument('--source-review-sha256', required=True)
    parser.add_argument('--review-count', type=int, default=6)
    args = parser.parse_args()
    analysis_path = OUT/'analysis_confirm.json'
    source_path = OUT/'source_review.json'
    assert sha(analysis_path) == args.analysis_sha256
    assert sha(source_path) == args.source_review_sha256
    old = read(OUT/'audit_scripts/independent_review_before_source_metadata.json')
    current = read(OUT/'independent_review.json')
    assert current['analysis_sha256_at_review'] == args.analysis_sha256
    stable_fields = ('plan_sha256','scores_sha256','formal_cases','formal_logical_scores','confirm',
                     'historical_correct_protection','confirm_execution_failure_ids',
                     'score_difference_execution_decomposition','numerical_continue_checks',
                     'numerical_continue_gate_passed','wire_audit','cost',
                     'protected_baseline_scientific_files_unchanged')
    assert all(old[key] == current[key] for key in stable_fields)
    script = OUT/'audit_scripts/independent_review.py'
    assert current['script_path'] == str(script)
    assert current['script_sha256'] == sha(script)
    analysis = read(analysis_path)
    source = read(source_path)
    assert source['plan_sha256'] == current['plan_sha256'] == analysis['plan_sha256']
    reviewed = source['reviews']
    assert len(reviewed) == args.review_count and len({r['sample_id'] for r in reviewed}) == args.review_count
    assert all(r['source_images_reviewed'] is True for r in reviewed)
    assert not any(r['verified_natural_binding_repair'] is True for r in reviewed)
    summary = analysis['source_mechanism_review']
    assert summary['sha256'] == args.source_review_sha256
    assert summary['provided'] is True and summary['source_mechanism_gate_resolved'] is True
    assert summary['reviews'] == args.review_count
    assert summary['verified_natural_repair_ids'] == [] and summary['verified_natural_repair_pdf_clusters'] == 0
    assert analysis['numerical_gate_passed'] is False and analysis['source_mechanism_gate_passed'] is False
    assert analysis['continued_gate_passed'] is False and analysis['continued_decision'] == 'stop_this_version_no_expansion'
    plan = read(OUT/'plan.json')
    cases = {c['sample_id']:c for c in plan['cases']}
    for item in reviewed:
        assert item['sample_id'] in cases
        assert item['reviewed_pages'] and all(isinstance(page,int) and page > 0 for page in item['reviewed_pages'])
    assert sha(OUT/'judgments.jsonl') == old['scores_sha256']
    report = dict(experiment='T034', status='PASS_FINAL_SOURCE_METADATA_AUDIT', blocking_findings=[],
        script_path=str(Path(__file__).resolve()), script_sha256=sha(__file__),
        initial_analysis_sha256=old['analysis_sha256_at_review'], final_analysis_sha256=args.analysis_sha256,
        source_review_sha256=args.source_review_sha256, plan_sha256=current['plan_sha256'],
        scores_sha256=current['scores_sha256'], scientific_statistics_and_budget_fields_unchanged=list(stable_fields),
        full_independent_audit_rerun=True, final_independent_review_sha256=sha(OUT/'independent_review.json'),
        permanent_independent_script_path=str(script), permanent_independent_script_sha256=sha(script),
        source_review_cases=args.review_count, source_review_sample_ids=[r['sample_id'] for r in reviewed],
        source_mechanism_gate_resolved=True, source_certified_natural_binding_repairs=0,
        source_certified_repair_pdf_clusters=0, continue_gate_passed=False,
        conclusion='Final source-review metadata resolves the mechanism gate with zero certified repairs; paired statistics, scores, plans and cost accounting are unchanged.',
        new_api_calls=0,new_model_calls=0,new_gpu_use=False,score_files_modified=False)
    (OUT/'final_source_metadata_audit.json').write_text(json.dumps(report,ensure_ascii=False,sort_keys=True,indent=2)+'\n')
    print(json.dumps(report,ensure_ascii=False,indent=2))


if __name__ == '__main__':
    main()
