"""Audit immutable SD/legacy-SDP score discordances; no inference or grading."""
from collections import Counter, defaultdict
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / 'research/results/T025'
HISTORY = ROOT / 'research/results/T021'
ART = Path('/home/yzx/doct/artifacts')
METHODS = ('sd', 'sdp')
EVALUATOR_SHA = 'f1e11bc772ae031dbdef20325904b2442527747671d247dd9b532e909cd7ce21'


def rows(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def sha(path):
    value = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for chunk in iter(lambda: handle.read(1048576), b''):
            value.update(chunk)
    return value.hexdigest()


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                     separators=(',', ':')).encode()).hexdigest()


def unique_index(values):
    result = {row['sample_id']: row for row in values}
    assert len(result) == len(values)
    return result


def is_na(case):
    return case['input']['answer'].strip().lower() == 'not answerable'


def verify_score(result, score, case, method):
    assert result['input'] == case['input']
    assert result['method'] == score['method'] == method
    assert result['predicted_answer'] == score['predicted_answer']
    assert result['execution_status'] == score['execution_status']
    expected = digest(dict(sample_id=result['sample_id'], method=method,
                           predicted_answer=result['predicted_answer'],
                           execution_status=result['execution_status'],
                           input_sha256=case['input_sha256']))
    assert expected == score['generation_fingerprint']
    assert score['evaluator_sha256'] == EVALUATOR_SHA
    assert score['score'] in (0, 1) and score['unresolved_judge'] is False
    assert score['judge_model'] == 'gpt-6-luna'
    assert score['judge_max_tokens'] == 512 and score['judge_temperature'] == 0
    assert score['add_notanswerable'] is True
    if score['execution_failure']:
        assert result['execution_status'] == 'failed' and score['score'] == 0
        # Historical execution-zero overlays retained evaluator-shaped placeholder
        # records. Their presence is not proof of a physical judge request.
        # Some v2 revocations preserve an older raw result for a different old
        # extraction. It is history, not a judgment of the current empty final.
        return
    raw = score['raw_result']
    assert result['execution_status'] == 'success'
    assert not score['judge_truncated']
    assert raw['predicted_answer'] == result['predicted_answer']
    assert raw['doc_id'] == case['input']['doc_id']
    assert raw['question'] == case['input']['question']
    assert raw['ground_truth'] == case['input']['answer']
    assert tuple(raw.get('evidence_pages', [])) == tuple(case['input'].get('evidence_pages', []))
    explanation = json.loads(raw['explanation'])
    assert raw['score'] == score['raw_judge_score'] == score['score'] == explanation['binary_correctness']


def terminal_class(result, events):
    """Mutually exclusive observed status; HTTP is not automatically causal."""
    if result['execution_status'] != 'success':
        if any(event.get('status_code') != 200 for event in events):
            return 'execution_failure_http_observed'
        if result.get('final_finish_reason') == 'length':
            return 'execution_failure_length_without_terminal'
        if result['final_extraction'].get('response_type') == 'no_raw_response':
            return 'execution_failure_no_raw_response'
        return 'execution_failure_missing_terminal_stop_or_other'
    if result['final_extraction'].get('response_type') == 'not_answerable':
        return 'completed_tagged_not_answerable'
    return 'completed_answer'


def pair_table(cases, key):
    table = defaultdict(lambda: {'wins': 0, 'losses': 0, 'sample_ids': {'wins': [], 'losses': []}})
    for row in cases:
        group = row[key]
        direction = 'wins' if row['local_minus_official'] == 1 else 'losses'
        table[group][direction] += 1
        table[group]['sample_ids'][direction].append(row['sample_id'])
    for value in table.values():
        value['net'] = value['wins'] - value['losses']
    return dict(table)


def main():
    input_paths = [HISTORY / 'cohort.jsonl', HISTORY / 'run_freeze.json',
                   ROOT / 'evaluation/evaluate_responses.py',
                   ROOT / 'research/results/T022/provenance/pdf_resource_audit.json',
                   ROOT / 'research/results/T022/diagnostic/reviewed72.jsonl', Path(__file__)]
    assert sha(ROOT / 'evaluation/evaluate_responses.py') == EVALUATOR_SHA
    cohort = unique_index(rows(input_paths[0]))
    assert len(cohort) == 1091
    results, scores, events = {}, {}, {}
    all_events = {}
    for method in METHODS:
        result_path = HISTORY / 'revision_v2/formal' / method / 'results.jsonl'
        score_path = result_path.with_name('scores.jsonl')
        event_path = HISTORY / 'formal' / method / 'requests.jsonl'
        input_paths.extend([result_path, score_path, event_path])
        results[method] = unique_index(rows(result_path))
        scores[method] = unique_index(rows(score_path))
        assert results[method].keys() == scores[method].keys() == cohort.keys()
        ledger = rows(event_path)
        starts = {event['request_id'] for event in ledger if event['event'] == 'start'}
        ends = [event for event in ledger if event['event'] == 'end']
        assert starts == {event['request_id'] for event in ends}
        assert len(starts) == len(ends)
        all_events[method] = ends
        events[method] = defaultdict(list)
        for event in ends:
            events[method][event['sample_id']].append(event)
        for sid, case in cohort.items():
            verify_score(results[method][sid], scores[method][sid], case, method)
    discordant = [sid for sid in cohort if scores['sdp'][sid]['score'] != scores['sd'][sid]['score']]
    wins = [sid for sid in discordant if scores['sdp'][sid]['score'] == 1]
    losses = [sid for sid in discordant if scores['sd'][sid]['score'] == 1]
    assert (len(discordant), len(wins), len(losses)) == (224, 130, 94)

    pdf_audit = json.loads(input_paths[3].read_text())
    frozen_dependencies = json.loads((HISTORY / 'run_freeze.json').read_text())['config']['dependencies']
    pdf_audit_index = {row['file']: row for row in pdf_audit['files']}
    old_reviews = unique_index(rows(input_paths[4]))
    documents = {}
    for sid in discordant:
        doc_id = cohort[sid]['input']['doc_id']
        if doc_id in documents:
            continue
        path = ROOT / 'data/MMLongBench/documents' / doc_id
        previous = pdf_audit_index.get(doc_id)
        record = {'doc_id': doc_id, 'path': str(path), 'exists': path.is_file(),
                  'historical_T022_identity_record_present': previous is not None}
        if path.is_file():
            record.update(sha256=sha(path), bytes=path.stat().st_size)
            record['same_bytes_as_T022_audit'] = previous is not None and record['sha256'] == previous['sha256']
            record['matches_cached_HF_hash'] = previous.get('hash_matches_cached_hf_lfs') if previous else None
            record['matches_cached_HF_size'] = previous.get('bytes_match_cached_hf_size') if previous else None
        if doc_id == 'mi_phone.pdf':
            record['identity_status'] = 'KNOWN_ANOMALY_phone_name_contains_NYU_pdf'
        elif doc_id == 'dr-vorapptchapter1emissionsources-121120210508-phpapp02_95.pdf':
            record['identity_status'] = 'KNOWN_ANOMALY_emission_name_contains_digitalmarketing_pdf_and_cached_size_hash_contradiction'
        elif previous and record.get('same_bytes_as_T022_audit') and previous.get('hash_matches_cached_hf_lfs') and previous.get('bytes_match_cached_hf_size'):
            record['identity_status'] = 'matches_preserved_HF_pointer_hash_and_size_content_semantics_not_manually_certified'
        else:
            record['identity_status'] = 'UNKNOWN_or_changed_resource_requires_review'
        record['summary_resources'] = {}
        for method, directory in [('sd', ART / 'SimpleDoc/outputs/qwen35_9b/summaries'),
                                  ('sdp', ART / 'mmlb/qwen35_9b/summaries')]:
            summary = directory / (doc_id + '.json')
            item = {'path': str(summary), 'exists': summary.is_file()}
            if summary.is_file():
                data = json.loads(summary.read_text())
                item.update(sha256=sha(summary), pages=len(data.get('pages', {})))
                asset = 'sd_summaries' if method == 'sd' else 'sdp_docmemo_page_summaries'
                expected = frozen_dependencies['static_assets'][asset]['files'].get(summary.name)
                item['T021_frozen_sha256'] = expected['sha256'] if expected else None
                item['matches_T021_frozen_summary'] = expected is not None and item['sha256'] == expected['sha256']
            record['summary_resources'][method] = item
        documents[doc_id] = record

    case_records, review_mapping = [], []
    full_population = {}
    for method in METHODS:
        population = results[method]
        table = Counter()
        for sid, result in population.items():
            label = 'NA' if is_na(cohort[sid]) else 'answerable'
            table[(label, result['execution_status'], result['final_extraction']['response_type'], scores[method][sid]['score'])] += 1
        full_population[method] = {
            'correct': sum(row['score'] for row in scores[method].values()),
            'execution_status': dict(Counter(row['execution_status'] for row in population.values())),
            'response_type': dict(Counter(row['final_extraction']['response_type'] for row in population.values())),
            'observed_terminal_class': dict(Counter(terminal_class(row, events[method][sid]) for sid, row in population.items())),
            'answerability_execution_response_score': [dict(answerability=k[0], execution_status=k[1], response_type=k[2], score=k[3], cases=v) for k, v in sorted(table.items())],
            'physical_request_http_status_counts': dict(Counter(str(event.get('status_code')) for event in all_events[method])),
            'execution_zero_with_retained_raw_object_not_current_final_judgment': sum(
                row['execution_failure'] and row.get('raw_result') is not None
                for row in scores[method].values()),
            'http_error_requests': [{key: event.get(key) for key in ['sample_id', 'request_id', 'status_code', 'image_count', 'server_error']} for event in all_events[method] if event.get('status_code') != 200],
        }
    assert full_population['sd']['correct'] == 628 and full_population['sdp']['correct'] == 664
    for sid in discordant:
        case = cohort[sid]
        winner = 'sdp' if sid in wins else 'sd'
        loser = 'sd' if winner == 'sdp' else 'sdp'
        losing_class = terminal_class(results[loser][sid], events[loser][sid])
        answerability = 'NA' if is_na(case) else 'answerable'
        if losing_class.startswith('execution_failure'):
            difference_kind = 'execution_completion_difference'
        elif answerability == 'NA':
            difference_kind = 'NA_handling_with_completed_loser'
        elif losing_class == 'completed_tagged_not_answerable':
            difference_kind = 'answerable_tagged_refusal_with_completed_loser'
        else:
            difference_kind = 'answerable_completed_answer_content_difference_requires_fact_review'
        record = {'sample_id': sid, 'dataset_index': case['dataset_index'],
                  'doc_id': case['input']['doc_id'], 'question': case['input']['question'],
                  'group': case['group'], 'answerability': answerability,
                  'local_minus_official': 1 if winner == 'sdp' else -1,
                  'winner': winner, 'loser': loser, 'loser_terminal_class': losing_class,
                  'terminal_by_answerability': answerability + '|' + losing_class,
                  'observed_difference_kind': difference_kind,
                  'resource_identity_status': documents[case['input']['doc_id']]['identity_status'],
                  'methods': {}}
        for method in METHODS:
            result = results[method][sid]
            path = Path(result['trace_path'])
            trace = {'path': str(path), 'exists': path.is_file(), 'expected_sha256': result['trace_sha256']}
            if path.is_file():
                trace['sha256'] = sha(path)
                trace['hash_matches_result'] = trace['sha256'] == result['trace_sha256']
                body = json.loads(path.read_text())
                trace['public_input_matches'] = all(body.get('input', {}).get(key) == case['input'][key] for key in ['doc_id', 'question'])
            physical = events[method][sid]
            record['methods'][method] = {
                'score': scores[method][sid]['score'], 'execution_status': result['execution_status'],
                'final_extraction': result['final_extraction'], 'final_finish_reason': result['final_finish_reason'],
                'observed_terminal_class': terminal_class(result, physical),
                'any_length_choice_count': result['length_choices'],
                'http_error_requests': [event['request_id'] for event in physical if event.get('status_code') != 200],
                'generation_fingerprint': scores[method][sid]['generation_fingerprint'],
                'judgment_source': scores[method][sid].get('judgment_source'),
                'trace': trace,
                'physical_request_file_exists': all(Path(event['request_path']).is_file() for event in physical),
                'physical_response_file_exists': all(Path(event['response_path']).is_file() for event in physical),
            }
        if sid in old_reviews:
            prior = old_reviews[sid]
            matches = (prior['doc_id'] == case['input']['doc_id']
                       and prior['question'] == case['input']['question']
                       and prior['trace_sha256'] == results['sdp'][sid]['trace_sha256']
                       and prior['pdf_sha256'] == documents[case['input']['doc_id']].get('sha256')
                       and prior['v2_score'] == scores['sdp'][sid]['score'])
            review_mapping.append({'sample_id': sid, 'review_source': str(input_paths[4]),
                                   'cohort_index': prior['cohort_index'], 'bindings_match': matches,
                                   'primary_failure_stage': prior['primary_failure_stage'],
                                   'review_status': prior['review_status'],
                                   'original_evidence_items': len(prior.get('original_evidence', [])),
                                   'reuse_scope': 'Only prior fixed SDP-side original-document observations; independently inspect SD counterpart and first divergence. Never inherit prior causal labels or assign new correctness.'})
            record['existing_72_review'] = review_mapping[-1]
        case_records.append(record)

    protected_resources = [record['methods'][method]['trace'] for record in case_records for method in METHODS]
    summary = {
        'version': 'T025_immutable_source_score_audit_v1',
        'created_utc': datetime.now(timezone.utc).isoformat(),
        'policy': 'No generation, judge, GPU or score changes; retain every fixed discordance including known resource-identity anomalies.',
        'full_population': {'cases': 1091, 'strata': dict(Counter(case['group'] for case in cohort.values())),
                            'answerability': {'NA': sum(is_na(case) for case in cohort.values()),
                                              'answerable': sum(not is_na(case) for case in cohort.values())},
                            'methods': full_population},
        'paired_discordances': {'cases': 224, 'wins': 130, 'losses': 94, 'net': 36,
                               'loser_terminal_class': pair_table(case_records, 'loser_terminal_class'),
                               'answerability': pair_table(case_records, 'answerability'),
                               'group': pair_table(case_records, 'group'),
                               'answerability_cross_loser_terminal': pair_table(case_records, 'terminal_by_answerability'),
                               'mutually_exclusive_observed_difference_kind': pair_table(case_records, 'observed_difference_kind')},
        'classification_notes': [
            'Terminal categories are observed protocol states, not manually assigned correctness or causal explanations.',
            'HTTP errors have highest priority only when execution failed; an observed HTTP event alone need not have caused failure.',
            'Length category means final_finish_reason=length and no accepted terminal. Any earlier length choices are separate and may recover.',
            'Tagged refusal means accepted response_type=not_answerable, not semantic reclassification of ordinary answers.',
            'Historical execution-zero raw_result objects can be evaluator-shaped placeholders or retained earlier-extraction judgments; execution_failure takes precedence and these are not counted as correctness judgments of the current empty final.',
            'Execution/NA/refusal differences do not establish that an extra necessary fact was found or read. Ordinary completed-answer differences still require original-document fact and reasoning review.',
            'Answerability and terminal-class tables overlap; only the observed_difference_kind table is an additive high-level decomposition.',
        ],
        'resource_availability': {
            'unique_discordant_documents': len(documents),
            'pdf_missing': [key for key, value in documents.items() if not value['exists']],
            'pdf_identity_status_counts': dict(Counter(value['identity_status'] for value in documents.values())),
            'known_anomaly_discordances': [record['sample_id'] for record in case_records if record['resource_identity_status'].startswith('KNOWN_ANOMALY')],
            'known_anomaly_case_table': pair_table([record for record in case_records if record['resource_identity_status'].startswith('KNOWN_ANOMALY')], 'resource_identity_status'),
            'summary_missing': [{key: value for key, value in [('doc_id', doc), ('method', method), ('path', item['path'])]} for doc, value in documents.items() for method, item in value['summary_resources'].items() if not item['exists']],
            'summary_changed_from_T021_freeze': [{key: value for key, value in [('doc_id', doc), ('method', method), ('path', item['path'])]} for doc, value in documents.items() for method, item in value['summary_resources'].items() if item['exists'] and not item['matches_T021_frozen_summary']],
            'trace_references': len(protected_resources),
            'trace_missing_or_hash_mismatch': [value for value in protected_resources if not value['exists'] or not value.get('hash_matches_result')],
            'trace_public_input_mismatch': [value for value in protected_resources if value['exists'] and not value.get('public_input_matches')],
            'wire_file_missing_cases': [record['sample_id'] for record in case_records if any(not record['methods'][method]['physical_request_file_exists'] or not record['methods'][method]['physical_response_file_exists'] for method in METHODS)],
            'identity_limitation': 'Matching preserved HF pointer metadata establishes object identity only, not semantic validity of annotations. T022 known anomalies remain in the 130/94 denominator. StudentSupport duplicate names are source-identical and are not automatically corrupt.'},
        'existing_72_review_reuse_mapping': review_mapping,
        'known_T022_identity_anomalies_in_full1091': {
            'affected_cases': len(pdf_audit['affected_samples']),
            'sample_ids': [item['sample_id'] for item in pdf_audit['affected_samples']],
            'discordant_224_intersection': [item['sample_id'] for item in pdf_audit['affected_samples'] if item['sample_id'] in discordant],
            'exclusion_performed': False,
            'note': 'All known anomalous-resource cases remain in the original full1091 universe; none belongs to the fixed 130-win/94-loss discordance set.'},
        'documents': list(documents.values()), 'cases': case_records,
        'verified_score_bindings': 2182,
        'new_model_calls': 0, 'new_judge_calls': 0, 'gpu_used': False,
        'input_sha256': {str(path): sha(path) for path in input_paths},
    }
    assert all(item['bindings_match'] for item in review_mapping)
    OUT.mkdir(parents=True, exist_ok=True)
    target = OUT / 'source_and_score_audit.json'
    target.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps({'cases': 224, 'wins': 130, 'losses': 94, 'net': 36,
                      'difference_kind': summary['paired_discordances']['mutually_exclusive_observed_difference_kind'],
                      'documents': len(documents), 'known_anomaly_cases': summary['resource_availability']['known_anomaly_discordances'],
                      'reusable_72_review_items': len(review_mapping), 'output': str(target)}, ensure_ascii=False))


if __name__ == '__main__':
    main()
