"""Summarize public source-review metadata; never compute replacement QA scores."""
from collections import Counter
import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'research/results/T043'


def summarize():
    first_path = OUT / 'source_review_docseeker.json'
    second_path = OUT / 'source_review_project_context.json'
    first = json.loads(first_path.read_bytes())
    second = json.loads(second_path.read_bytes())
    standing = json.loads((OUT / 'summary.json').read_bytes())
    assert first['plan_sha256'] == second['plan_sha256'] == standing['plan_sha256']
    assert first['original_formal_denominator'] == second['original_formal_denominator'] == standing['n'] == 34
    positions = first['reviewed_formal_orders'] + second['source_inspected_formal_orders']
    assert len(positions) == len(set(positions)) == 34 and sorted(positions) == list(range(34))
    issues = {r['formal_source_order'] for r in second['cases'] if r['confirmed_issue_categories']}
    issues.update(first['confirmed_process_issue_formal_orders'])
    issue_counts = Counter(first['confirmed_process_issue_counts'])
    issue_counts.update(second['confirmed_issue_category_counts'])
    compatible = first['source_target_compatibility_cases'] + second['requested_target_source_compatible_cases_in_reviewed_scope']
    assert compatible == 34
    assert first['standing_C_minus_B_wins_full_denominator'] == second['standing_C_minus_B_wins'] == standing['contrasts']['C-B']['wins'] == 0
    result = dict(
        schema='T043_public_source_review_metadata_summary_v1',
        plan_sha256=standing['plan_sha256'], original_formal_denominator=34,
        source_inspected_cases=34, disjoint_reviewers_each_17=True,
        each_case_reviewed_twice_in_this_posthoc_audit=False,
        certified_support_pngs_viewed=first['support_pngs_visually_reviewed'] + second['certified_support_PNGs_viewed'],
        additional_context_pngs_viewed=first['additional_pngs_visually_reviewed'] + second['additional_context_PNGs_viewed'],
        requested_target_source_compatible_cases=compatible,
        confirmed_process_issue_cases_at_least=len(issues),
        confirmed_process_issue_formal_orders=sorted(issues),
        confirmed_case_category_records=sum(issue_counts.values()),
        reviewer_categories_preserved=dict(issue_counts),
        confirmed_physical_citation_issue_cases=first['confirmed_process_issue_counts']['explicit_physical_citation_error'] + second['confirmed_citation_issue_cases'],
        eligible_standing_C_minus_B_repairs=0,
        replacement_accuracy_computed=False,
        all_notes_explanations_and_citations_certified=False,
        scope='Nonblind target-source compatibility checks plus observed process issues; categories overlap and issue screening is not an exhaustive alternative QA error rate.',
        source_hashes={str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in (first_path, second_path, OUT/'summary.json')},
        recompute_command='python3 scripts/summarize_t043_source_reviews.py',
    )
    (OUT / 'source_review_summary.json').write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps({k: result[k] for k in ('source_inspected_cases', 'confirmed_process_issue_cases_at_least', 'confirmed_case_category_records', 'confirmed_physical_citation_issue_cases', 'replacement_accuracy_computed')}))
    return result


if __name__ == '__main__':
    summarize()
