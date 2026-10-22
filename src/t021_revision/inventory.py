"""List retained results and unresolved execution paths without regenerating."""
from collections import Counter
import json
from pathlib import Path

from src.t021_revision.reextract import METHODS, REVISION, read_rows, trace_raw, write_json
from src.t021_revision.response import postprocess_answer


def inventory():
    original = REVISION.parent
    prior = {(row['method'], row['sample_id']): row for row in
             read_rows(original / 'failure_causes_audit/cases.jsonl')}
    failures, categories, reusable = [], Counter(), Counter()
    for method in METHODS:
        for row in read_rows(REVISION / 'formal' / method / 'results.jsonl'):
            if row['execution_status'] == 'success':
                reusable[method] += 1
                continue
            raw, source = trace_raw(row)
            _, navigation = postprocess_answer(raw, finish_reason=row.get('final_finish_reason'))
            previous = prior.get((method, row['sample_id']), {})
            if not raw:
                category = 'no_final_qa_response_requires_execution_or_capacity_fix'
            elif navigation == 'query_update':
                category = 'navigation_requires_actual_next_read_or_evidence_diagnosis'
            elif row.get('final_truncated'):
                category = 'length_requires_policy_validation_not_blanket_32k'
            else:
                category = 'ambiguous_protocol_requires_retained_raw_review'
            categories[category] += 1
            failures.append(dict(method=method, sample_id=row['sample_id'], group=row['group'],
                category=category, parser_reason=row['final_extraction']['reason'],
                previous_cause=previous.get('cause'), original_execution_status=row['revision']['old_execution_status'],
                raw_source=source, saved_qa_pages=row.get('pages_for_qa'),
                reusable_assets=['original_question', 'saved_candidates_and_selection',
                                 'page_images_and_text', 'recorded_requests_and_raw_responses'],
                generation_launched=False,
                decision='No blanket rerun: preserve this path until its execution/format policy is validated.'))
    destination = REVISION / 'unresolved_execution_inventory.jsonl'
    destination.write_text(''.join(json.dumps(row, ensure_ascii=False)+'\n' for row in failures))
    summary = dict(total_retained_responses=sum(reusable.values()) + len(failures),
        explicit_finals_reusable_without_regeneration=dict(reusable),
        explicit_final_count=sum(reusable.values()), unresolved_count=len(failures),
        unresolved_by_category=dict(categories), new_full_generation_started=False,
        scope='Execution/format inventory only. An explicit final can still be factually wrong; content diagnosis does not require regenerating it.',
        inventory_file=str(destination))
    write_json(REVISION / 'reuse_inventory_summary.json', summary)
    return summary


if __name__ == '__main__':
    print(json.dumps(inventory(), ensure_ascii=False, indent=2))
