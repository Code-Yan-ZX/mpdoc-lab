"""Export the preregistered first six answerable discordant review packets.

This is a post-generation, read-only evidence extraction utility. It does not
generate predictions, send API requests, assign correctness, or infer necessary
facts. Existing standing-judge scores select the preregistered cases. An
execution-failure zero is labelled separately from an actual raw judge result.
PDF text extraction and optional local rendering are descriptive evidence only.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'research/results/T024'
ART = Path('/home/yzx/doct/artifacts/T024/mechanism')
ARMS = ('cached', 'online')
EXPECTED_REVIEW = 'first6 answerable correctness-discordant cases in frozen order'
REGISTERED_REVIEW = ('first6 answerable correctness-discordant cases in frozen order; '
                     'original PDFs/summaries/navigation/QA, no manual score changes')


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(body):
    return hashlib.sha256(body).hexdigest()


def digest(value):
    return sha(json.dumps(value, sort_keys=True, ensure_ascii=False,
                          separators=(',', ':')).encode())


def resolve(path):
    path = Path(path)
    return path if path.is_absolute() else ROOT / path


def read_rows(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def immutable(path, body):
    """Idempotent evidence export; never replace a different prior packet."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        require(path.read_bytes() == body, f'Existing evidence export differs: {path}')
    else:
        with path.open('xb') as handle:
            handle.write(body)
    return {'path': str(path), 'sha256': sha(body), 'bytes': len(body)}


def save(path, value):
    return immutable(path, (json.dumps(value, ensure_ascii=False, indent=2) + '\n').encode())


def fingerprint(row, case):
    return digest(dict(sample_id=row['sample_id'], arm=row['arm'], input=case['input'],
                       predicted_answer=row['predicted_answer'],
                       execution_status=row['execution_status'],
                       plan_sha256=row['plan_sha256'],
                       trace_sha256=row.get('trace_sha256'),
                       request_ids=row.get('request_ids')))


def normalized_pages(value):
    if value is None:
        return []
    require(isinstance(value, list), 'Page annotations must be a list')
    return [int(page) for page in value]


def file_identity(path, expected=None):
    path = resolve(path)
    body = path.read_bytes()
    actual = sha(body)
    require(expected is None or actual == expected, f'Input hash differs: {path}')
    return {'path': str(path), 'sha256': actual, 'bytes': len(body)}


def frozen_resource(path, frozen):
    path = resolve(path)
    resources = {str(resolve(key)): value.get('sha256') if isinstance(value, dict) else value
                 for key, value in frozen['resources'].items()}
    require(str(path) in resources, f'Review input was not frozen: {path}')
    return file_identity(path, resources[str(path)])


def read_wire(row, kind):
    path = resolve(row[f'{kind}_path'])
    stored = path.read_bytes()
    body = gzip.decompress(stored) if path.suffix == '.gz' else stored
    require(sha(body) == row[f'{kind}_sha256'], f'Physical {kind} bytes differ: {path}')
    stored_hash = row.get(f'{kind}_stored_sha256')
    require(stored_hash is None or sha(stored) == stored_hash, f'Stored {kind} bytes differ: {path}')
    try:
        value = json.loads(body)
    except ValueError:
        require(kind == 'response', f'Physical request is not JSON: {path}')
        value = {'_non_json_response_text': body.decode('utf-8', errors='replace')}
    return value, {'path': str(path), 'http_body_sha256': sha(body),
                   'stored_sha256': sha(stored), 'http_body_bytes': len(body)}


def text_messages(payload):
    """Keep actual prompt text verbatim, without duplicating image data URIs."""
    messages = []
    for message in payload.get('messages', []):
        content = message.get('content')
        if isinstance(content, str):
            messages.append({'role': message.get('role'), 'text': content})
        elif isinstance(content, list):
            messages.append({'role': message.get('role'),
                             'text_parts': [part['text'] for part in content if part.get('type') == 'text'],
                             'image_parts': sum(part.get('type') == 'image_url' for part in content)})
        else:
            raise ValueError('Unknown physical prompt content format')
    return messages


def validate_score(score, result, case, plan_hash, evaluator_hash):
    key = (case['sample_id'], result['arm'])
    require(score.get('plan_sha256') == plan_hash and result.get('plan_sha256') == plan_hash,
            f'Judgment or generation plan differs: {key}')
    require(score.get('generation_fingerprint') == fingerprint(result, case),
            f'Judgment does not bind generated answer: {key}')
    require(score.get('predicted_answer') == result['predicted_answer'], f'Prediction mismatch: {key}')
    require(score.get('score') in (0, 1) and not score.get('unresolved_judge'),
            f'Unresolved judgment prevents preregistered case selection: {key}')
    require(score.get('evaluator_sha256') == evaluator_hash, f'Evaluator differs: {key}')
    if score.get('execution_failure'):
        require(result['execution_status'] == 'failed' and score['score'] == 0
                and score.get('raw_result') is None,
                f'Invalid execution-failure zero: {key}')
        return
    raw, sample = score.get('raw_result'), case['input']
    require(isinstance(raw, dict) and not score.get('judge_truncated'), f'Missing usable raw judgment: {key}')
    require(score.get('judge_model') == 'gpt-6-luna' and score.get('judge_max_tokens') == 512
            and score.get('judge_temperature') == 0 and score.get('add_notanswerable') is True,
            f'Standing-judge configuration differs: {key}')
    require(raw.get('score') == score['score'] == score.get('raw_judge_score')
            and raw.get('doc_id') == sample['doc_id'] and raw.get('question') == sample['question']
            and raw.get('ground_truth') == sample['answer']
            and raw.get('predicted_answer') == result['predicted_answer']
            and normalized_pages(raw.get('evidence_pages', [])) == normalized_pages(sample.get('evidence_pages', [])),
            f'Raw standing-judge identity differs: {key}')


def inputs(output):
    plan_path, freeze_path, cohort_path = [output / name for name in ('plan.json', 'freeze.json', 'cohort.jsonl')]
    plan, frozen = json.loads(plan_path.read_text()), json.loads(freeze_path.read_text())
    plan_hash = sha(plan_path.read_bytes())
    require(frozen['plan_sha256'] == plan_hash, 'Plan does not match the pre-generation freeze')
    require(frozen['cohort_sha256'] == sha(cohort_path.read_bytes()), 'Frozen cohort changed')
    code_path = Path(__file__).resolve()
    source_bindings = {str(resolve(key)): value.get('sha256') if isinstance(value, dict) else value
                       for key, value in frozen['sources'].items()}
    if str(code_path) in source_bindings:
        require(source_bindings[str(code_path)] == sha(code_path.read_bytes()),
                'Frozen mechanism extractor source changed')
    else:
        require(code_path.name in frozen.get('independent_analysis_excluded_from_generation_sources', []),
                'Unfrozen mechanism extractor is not explicitly excluded as independent analysis')
    require(plan['analysis']['mechanism_review'] == EXPECTED_REVIEW, 'Preregistered review rule differs')
    require(plan['selection']['mechanism_review'] == REGISTERED_REVIEW,
            'Registered mechanism scope differs')
    cohort = read_rows(cohort_path)
    require(cohort == plan['cases'], 'Cohort differs from plan case order')
    previous = read_rows(ROOT / 'research/results/T023/cohort.jsonl')
    require(len(cohort) == len(previous) == 80, 'Review requires the unchanged 80-case cohort')
    for case, old in zip(cohort, previous):
        common = {key: value for key, value in case.items() if key != 'candidate_pages_by_arm'}
        expected = {key: value for key, value in old.items() if key != 'candidate_pages'}
        require(common == expected, 'T024 metadata/membership/order differs from frozen T023 cohort')
        require(case['candidate_pages_by_arm']['cached'] == old['candidate_pages'],
                'Cached intervention differs from inherited candidate list')
    require(len({case['sample_id'] for case in cohort}) == len(cohort), 'Duplicate case identity')
    sources = {str(path): file_identity(path) for path in (plan_path, freeze_path, cohort_path)}
    sources[str(ROOT / 'research/results/T023/cohort.jsonl')] = file_identity(ROOT / 'research/results/T023/cohort.jsonl')
    manifest_path, retrieval_path, provenance_path = [output / name for name in
        ('online_source_manifest.json', 'retrieval_freeze_v2.json', 'candidate_provenance.jsonl')]
    for path in (manifest_path, retrieval_path, provenance_path):
        sources[str(path)] = frozen_resource(path, frozen)
    manifest = json.loads(manifest_path.read_text())
    require(manifest['version'] == 'T024_candidate_resource_provenance_v2_docmemo_environment'
            and manifest['runtime_environment']['T021_SD_environment_match'] is True
            and Path(manifest['runtime_environment']['sys_executable']).parent == Path('/home/yzx/doct/artifacts/envs/docmemo/bin'),
            'Online provenance is not the corrected fixed-SD docmemo environment')
    provenance = read_rows(provenance_path)
    require(len(provenance) == len(cohort) and len({row['sample_id'] for row in provenance}) == len(cohort),
            'Online provenance is incomplete or duplicated')
    provenance = {row['sample_id']: row for row in provenance}
    for case in cohort:
        row = provenance[case['sample_id']]
        require(row['source_manifest_sha256'] == sha(manifest_path.read_bytes())
                and row['retrieval_freeze_sha256'] == sha(retrieval_path.read_bytes())
                and row['candidate_pages'] == case['candidate_pages_by_arm']['online']
                and row['cached_candidate_pages'] == case['candidate_pages_by_arm']['cached'],
                'Candidate provenance differs from the frozen arm input')
    score_path = output / 'judgments.jsonl'
    sources[str(score_path)] = file_identity(score_path)
    scores = {}
    for score in read_rows(score_path):
        key = score['sample_id'], score['arm']
        require(key not in scores, f'Duplicate judgment: {key}')
        scores[key] = score
    results, request_ends = {}, {}
    for arm in ARMS:
        result_path, request_path = [output / 'arms' / arm / name for name in ('results.jsonl', 'requests.jsonl')]
        sources[str(result_path)] = file_identity(result_path)
        sources[str(request_path)] = file_identity(request_path)
        for row in read_rows(result_path):
            key = row['sample_id'], row['arm']
            require(row['arm'] == arm and key not in results, 'Duplicate or misplaced generation result')
            results[key] = row
        ledger = read_rows(request_path)
        starts = {row['request_id']: row for row in ledger if row['event'] == 'start'}
        ends = {row['request_id']: row for row in ledger if row['event'] == 'end'}
        require(len(starts) == sum(row['event'] == 'start' for row in ledger), 'Duplicate physical start')
        require(len(ends) == sum(row['event'] == 'end' for row in ledger), 'Duplicate physical end')
        require(starts.keys() == ends.keys(), 'Unsettled generation request prevents evidence export')
        require(all(row.get('outcome') != 'unknown' for row in ends.values()), 'Unknown generation request prevents export')
        request_ends[arm] = ends
    expected = {(case['sample_id'], arm) for case in cohort for arm in ARMS}
    require(set(results) == expected and set(scores) == expected,
            'Wait for all frozen paired generations and judgments before selecting review cases')
    evaluator_hash = plan['config']['evaluator_sha256']
    for case in cohort:
        for arm in ARMS:
            key = case['sample_id'], arm
            validate_score(scores[key], results[key], case, plan_hash, evaluator_hash)
    discordant = [case for case in cohort if case['input']['answer'] != 'Not answerable'
                  and scores[case['sample_id'], 'cached']['score'] != scores[case['sample_id'], 'online']['score']]
    return plan, frozen, results, scores, request_ends, discordant, sources


def arm_packet(output, arm, case, result, score, ledger, plan, frozen):
    trace_path = resolve(result['trace_path'])
    trace_identity = file_identity(trace_path, result['trace_sha256'])
    trace = json.loads(trace_path.read_text())
    require(trace['arm'] == arm and trace['sample_id'] == case['sample_id']
            and trace['plan_sha256'] == result['plan_sha256'], 'Trace identity differs')
    summary_path = resolve(plan['config']['summary_dir']) / (case['input']['doc_id'] + '.json')
    summary_identity = frozen_resource(summary_path, frozen)
    summaries = json.loads(summary_path.read_text())['pages']
    pages = normalized_pages(result.get('pages_for_qa', []))
    evidence = normalized_pages(case['input'].get('evidence_pages', []))
    candidate_pages = case['candidate_pages_by_arm'][arm]
    reviewed_summaries = sorted(set(candidate_pages) | set(pages) | set(evidence))
    summary_records = [{'page': page, 'in_arm_candidates': page in candidate_pages,
                        'annotated_evidence': page in evidence, 'selected_for_qa': page in pages,
                        'page_summary_record': summaries.get(str(page)),
                        'page_summary_record_sha256': digest(summaries.get(str(page)))}
                       for page in reviewed_summaries]
    wire_records = []
    for rid in result['request_ids']:
        row = ledger[rid]
        require(row['sample_id'] == case['sample_id'] and row['arm'] == arm
                and row['plan_sha256'] == result['plan_sha256'], 'Physical request identity differs')
        payload, request_identity = read_wire(row, 'request')
        response, response_identity = read_wire(row, 'response')
        wire_records.append({'request_id': rid, 'stage': row['stage'],
                             'stage_attempt': row['stage_attempt'],
                             'request_source': request_identity, 'response_source': response_identity,
                             'prompt_text': text_messages(payload),
                             'image_sha256': [image['sha256'] for image in row.get('images', [])],
                             'sampling': {key: value for key, value in payload.items() if key != 'messages'},
                             'status_code': row.get('status_code'), 'usage': row.get('usage'),
                             'choices': response.get('choices', []), 'server_error': response.get('error'),
                             'non_json_response_text': response.get('_non_json_response_text')})
    return {'arm': arm, 'predicted_answer': result['predicted_answer'],
            'candidate_pages': candidate_pages,
            'retrieval_prompt_sha256': result['retrieval_prompt_sha256'],
            'wire_navigation_prompt_sha256': sorted({digest(record['prompt_text'])
                 for record in wire_records if record['stage'] == 'retrieval'}),
            'execution_status': result['execution_status'],
            'standing_score': score['score'],
            'score_kind': 'execution_failure_zero' if score['execution_failure'] else 'standing_judge',
            'raw_standing_judgment': score.get('raw_result'),
            'judgment_source': score['judgment_source'],
            'generation_fingerprint': score['generation_fingerprint'],
            'final_extraction': result['final_extraction'],
            'final_finish_reason': result.get('final_finish_reason'),
            'selected_navigation_pages': normalized_pages(trace.get('relevant_pages', [])),
            'selected_qa_pages': pages,
            'generated_document_summary': trace.get('document_summary', ''),
            'raw_navigation_events': [event for event in trace.get('trace', [])
                                      if event['event'] in ('candidates', 'retrieval_raw')],
            'raw_qa_events': [event for event in trace.get('trace', [])
                              if event['event'] in ('qa_images', 'qa_input', 'qa_raw')],
            'trace_source': trace_identity, 'summary_source': summary_identity,
            'page_summaries': summary_records, 'physical_calls': wire_records}


def extract(output, *, render=False):
    plan, frozen, results, scores, ledger, discordant, sources = inputs(output)
    selected = discordant[:6]
    plan_hash = sha((output / 'plan.json').read_bytes())
    code_identity = file_identity(Path(__file__).resolve())
    records = []
    import fitz

    for review_index, case in enumerate(selected, 1):
        sid, sample = case['sample_id'], case['input']
        arms = {arm: arm_packet(output, arm, case, results[sid, arm], scores[sid, arm],
                                ledger[arm], plan, frozen) for arm in ARMS}
        selected_by_arm = {arm: arms[arm]['selected_qa_pages'] for arm in ARMS}
        candidate_by_arm = case['candidate_pages_by_arm']
        same_candidates = set(candidate_by_arm['cached']) == set(candidate_by_arm['online'])
        actual_prompts = {arm: arms[arm]['wire_navigation_prompt_sha256'] for arm in ARMS}
        same_prompt = bool(actual_prompts['cached'] and actual_prompts['online']
                           and actual_prompts['cached'] == actual_prompts['online'])
        if same_candidates and all(actual_prompts.values()):
            require(same_prompt, 'Equal candidate sets yielded unequal actual navigation prompts')
        evidence = normalized_pages(sample.get('evidence_pages', []))
        pdf_path = ROOT / 'data/MMLongBench/documents' / sample['doc_id']
        pdf_identity = frozen_resource(pdf_path, frozen)
        page_numbers = sorted(set(evidence) | {page for pages in selected_by_arm.values() for page in pages})
        pdf_pages = []
        with fitz.open(pdf_path) as pdf:
            for number in page_numbers:
                require(1 <= number <= len(pdf), f'Invalid original PDF page: {sid}/{number}')
                page = pdf[number - 1]
                text = page.get_text('text')
                record = {'page': number, 'annotated_evidence': number in evidence,
                          'in_candidates_by_arms': [arm for arm in ARMS if number in candidate_by_arm[arm]],
                          'selected_by_arms': [arm for arm in ARMS if number in selected_by_arm[arm]],
                          'original_pdf_text': text, 'text_utf8_sha256': sha(text.encode()),
                          'text_extraction': 'PyMuPDF Page.get_text("text"); full text, no OCR or truncation'}
                if render:
                    image = page.get_pixmap(dpi=150, alpha=False).tobytes('png')
                    record['page_image'] = immutable(ART / sid / f'page-{number:04d}-150dpi.png', image)
                pdf_pages.append(record)
        text_path = ROOT / 'data/MMLongBench/text_doc' / sample['doc_id'].replace('.pdf', '.txt')
        text_identity = frozen_resource(text_path, frozen) if text_path.exists() else None
        qa_text = json.loads(text_path.read_text()) if text_path.exists() else None
        packet = {'version': 'T024_descriptive_mechanism_packet_v1',
                  'review_index': review_index, 'sample_id': sid,
                  'plan_sha256': plan_hash, 'preregistered_review_rule': EXPECTED_REVIEW,
                  'frozen_case_index': next(index for index, row in enumerate(plan['cases']) if row['sample_id'] == sid),
                  'annotations': sample, 'candidate_pages_by_arm': candidate_by_arm,
                  'same_candidate_set': same_candidates,
                  'same_navigation_prompt': same_prompt,
                  'exclusive_candidate_pages': {arm: sorted(set(candidate_by_arm[arm]) - set(candidate_by_arm[other]))
                                                for arm, other in [('cached', 'online'), ('online', 'cached')]},
                  'candidate_source_scope': 'Historical cached GPU/bfloat16 versus corrected fixed-SD docmemo CPU/float32 official online ranking; same existing local page summaries.',
                  'arms': arms, 'original_pdf_source': pdf_identity,
                  'original_pdf_pages': pdf_pages,
                  'qa_cached_text_source': text_identity,
                  'qa_cached_page_text': ([{'page': number, 'text': str(qa_text[number - 1])}
                                          for number in page_numbers if number <= len(qa_text)]
                                         if isinstance(qa_text, list) else None),
                  'input_sources': sources, 'extraction_utility_source': code_identity,
                  'notes': ['This packet copies existing scores; the extraction utility assigns no correctness.',
                            'Evidence-page annotations and overlap describe labels, not a demonstrated mechanism.',
                            'Execution-failure zeros lack an actual raw judge result and are explicitly labelled.',
                            'Original PDF text may omit visual facts; consult the original PDF or optional local render.',
                            'Page-summary resource content remains verbatim, including formatting and empty summaries.',
                            'Equal candidate sets produce identical complete navigation prompts: a correctness difference then reflects this pair of fresh same-input generations, not differential candidate exposure.',
                            'Different candidate sets and annotated-page overlaps are descriptive; causal attribution is assessed by the complete preregistered paired pilot.',
                            'This utility is frozen before generation and cannot generate answers or substitute correctness judgments.']}
        saved = save(ART / 'packets' / (sid + '.json'), packet)
        records.append({'review_index': review_index, 'sample_id': sid,
                        'cached_score': scores[sid, 'cached']['score'],
                        'online_score': scores[sid, 'online']['score'],
                        'score_kinds': {arm: arms[arm]['score_kind'] for arm in ARMS},
                        'same_candidate_set': same_candidates, 'same_navigation_prompt': same_prompt,
                        'exclusive_candidate_pages': packet['exclusive_candidate_pages'],
                        'selected_qa_pages': selected_by_arm, 'annotated_evidence_pages': evidence,
                        'packet': saved})
    body = ''.join(json.dumps(record, ensure_ascii=False) + '\n' for record in records).encode()
    index = immutable(output / 'mechanism_cases.jsonl', body)
    manifest = {'version': 'T024_descriptive_mechanism_manifest_v1', 'plan_sha256': plan_hash,
                'preregistered_rule': EXPECTED_REVIEW, 'all_paired_judgments_complete': True,
                'selection_uses_correctness_labels_only_for_preregistered_discordance': True,
                'answerable_discordant_count': len(discordant),
                'answerable_discordant_ids_in_frozen_order': [case['sample_id'] for case in discordant],
                'selected_ids': [case['sample_id'] for case in selected], 'index': index,
                'rendered': render, 'render_dpi': 150 if render else None,
                'extraction_utility_source': code_identity, 'input_sources': sources,
                'network_requests': 0, 'new_model_predictions': 0, 'new_judge_scores': 0,
                'interpretation': 'Mechanical evidence only; no asserted mechanism or substituted correctness judgment.'}
    save(output / 'mechanism_manifest.json', manifest)
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=OUT,
                        help='Frozen T024 result directory; all paired judgments must already be complete')
    parser.add_argument('--render', action='store_true',
                        help='Also locally render selected QA and annotated evidence pages to artifacts/T024/mechanism')
    args = parser.parse_args()
    manifest = extract(args.output.resolve(), render=args.render)
    print(json.dumps({'selected_ids': manifest['selected_ids'],
                      'answerable_discordant_count': manifest['answerable_discordant_count'],
                      'index': manifest['index'], 'network_requests': 0,
                      'new_judge_scores': 0}, ensure_ascii=False))


if __name__ == '__main__':
    main()
