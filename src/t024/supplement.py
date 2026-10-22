"""Independent CPU-only cohort, complete-wire inventory and realized-cost audit.

Read existing local results only. No model calls, judge calls, correctness labels,
or claims that annotation overlap proves a mechanism are produced here.
"""
from __future__ import annotations

import argparse
import base64
from collections import Counter, defaultdict
import gzip
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'research/results/T024'
ART = Path('/home/yzx/doct/artifacts/T024')
ARMS = ('cached', 'online')


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(body):
    return hashlib.sha256(body).hexdigest()


def digest(value):
    return sha(json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(',', ':')).encode())


def rows(path):
    path = Path(path)
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()] if path.exists() else []


def resolve(path):
    path = Path(path)
    return path if path.is_absolute() else ROOT / path


def wire_bytes(row, kind):
    path = resolve(row[kind + '_path'])
    stored = path.read_bytes()
    body = gzip.decompress(stored)
    require(sha(stored) == row[kind + '_stored_sha256'], f'Stored wire hash differs: {path}')
    require(sha(body) == row[kind + '_sha256'], f'HTTP wire hash differs: {path}')
    return path, body


def inline_images(payload):
    result = []
    for message in payload.get('messages', []):
        content = message.get('content')
        if not isinstance(content, list):
            continue
        for part in content:
            if part.get('type') == 'image_url':
                url = part.get('image_url', {}).get('url', '')
                require(url.startswith('data:') and ';base64,' in url, 'Nonlocal image in physical request')
                body = base64.b64decode(url.split(';base64,', 1)[1], validate=True)
                result.append({'sha256': sha(body), 'bytes': len(body)})
    return result


def summary_prompt(case, arm, plan):
    public = case['input']
    summary = json.loads((resolve(plan['config']['summary_dir']) / (public['doc_id'] + '.json')).read_text())['pages']
    candidates = case['candidate_pages_by_arm'][arm]
    formatted = ''.join(f"Page {page}: {summary[str(page)]['summary']}\n\n"
                        for page in sorted(candidates)
                        if str(page) in summary and summary[str(page)].get('summary'))
    template = (ROOT / 'prompts/page_retrieval_prompt.txt').read_text()
    return template.format(PAGE_SUMMARIES=formatted, USER_QUERY=public['question'])


def analyze(output):
    output = Path(output).resolve()
    plan_path = output / 'plan.json'
    plan, frozen = json.loads(plan_path.read_text()), json.loads((output / 'freeze.json').read_text())
    plan_hash = sha(plan_path.read_bytes())
    require(frozen['plan_sha256'] == plan_hash, 'Plan differs from generation freeze')
    require(frozen['cohort_sha256'] == sha((output / 'cohort.jsonl').read_bytes()), 'Frozen cohort differs')
    bindings = {str(resolve(path)): spec.get('sha256') if isinstance(spec, dict) else spec
                for group in ['sources', 'resources'] for path, spec in frozen[group].items()}
    code_path = Path(__file__).resolve()
    if str(code_path) in bindings:
        require(bindings[str(code_path)] == sha(code_path.read_bytes()), 'Frozen supplement source changed')
    else:
        require(code_path.name in frozen.get('independent_analysis_excluded_from_generation_sources', []),
                'Unfrozen supplement is not explicitly excluded as independent analysis')
    cases = rows(output / 'cohort.jsonl')
    previous_path = ROOT / 'research/results/T023/cohort.jsonl'
    previous = rows(previous_path)
    require(cases == plan['cases'] and len(cases) == len(previous) == 80, 'Cohort must contain all original 80 cases')
    for case, old in zip(cases, previous):
        require({k: v for k, v in case.items() if k != 'candidate_pages_by_arm'} ==
                {k: v for k, v in old.items() if k != 'candidate_pages'}, 'T023 metadata/member/order changed')
        require(case['candidate_pages_by_arm']['cached'] == old['candidate_pages'], 'Original cache ranking changed')
    by_id = {case['sample_id']: case for case in cases}
    require(len(by_id) == 80, 'Duplicate frozen identity')
    manifest_path = output / 'online_source_manifest.json'
    retrieval_path = output / 'retrieval_freeze_v2.json'
    provenance_path = output / 'candidate_provenance.jsonl'
    for path in (previous_path, manifest_path, retrieval_path, provenance_path):
        require(bindings.get(str(path)) == sha(path.read_bytes()), f'Resource not frozen or changed: {path}')
    manifest = json.loads(manifest_path.read_text())
    require(manifest['version'] == 'T024_candidate_resource_provenance_v2_docmemo_environment'
            and manifest['runtime_environment']['T021_SD_environment_match'] is True
            and Path(manifest['runtime_environment']['sys_executable']).parent == Path('/home/yzx/doct/artifacts/envs/docmemo/bin'),
            'Official online candidate resource used the wrong runtime environment')
    provenance = rows(provenance_path)
    require(len(provenance) == len({r['sample_id'] for r in provenance}) == 80, 'Incomplete online candidate provenance')
    for row in provenance:
        case = by_id[row['sample_id']]
        require(row['source_manifest_sha256'] == sha(manifest_path.read_bytes())
                and row['retrieval_freeze_sha256'] == sha(retrieval_path.read_bytes())
                and row['candidate_pages'] == case['candidate_pages_by_arm']['online']
                and row['cached_candidate_pages'] == case['candidate_pages_by_arm']['cached'],
                'Online candidate provenance differs from frozen arm input')
    costs, outcomes, overlap, referenced, all_results, prompts = {}, {}, {}, set(), {}, {}
    for arm in ARMS:
        events = rows(output / 'arms' / arm / 'requests.jsonl')
        starts = {r['request_id']: r for r in events if r['event'] == 'start'}
        ends = {r['request_id']: r for r in events if r['event'] == 'end'}
        require(len(starts) == sum(r['event'] == 'start' for r in events), 'Duplicate physical request start')
        require(len(ends) == sum(r['event'] == 'end' for r in events), 'Duplicate physical request end')
        require(starts.keys() == ends.keys(), 'Unsettled physical request')
        results = rows(output / 'arms' / arm / 'results.jsonl')
        require(len(results) == len({r['sample_id'] for r in results}) == 80, 'Incomplete or duplicated arm results')
        results = {r['sample_id']: r for r in results}
        require(set(results) == set(by_id), 'Arm result identities differ from frozen cohort')
        all_results[arm], prompts[arm] = results, defaultdict(set)
        request_ids = []
        for sid, result in results.items():
            require(result['arm'] == arm and result['plan_sha256'] == plan_hash and result['input'] == by_id[sid]['input'],
                    'Arm result input/plan identity differs')
            require(result['candidate_pages'] == by_id[sid]['candidate_pages_by_arm'][arm], 'Result candidate list differs')
            request_ids.extend(result['request_ids'])
        require(len(request_ids) == len(set(request_ids)) and set(request_ids) == set(ends), 'Result request IDs differ from ledger')
        for rid, end in ends.items():
            start = starts[rid]
            require(all(end.get(k) == v for k, v in start.items() if k != 'event'), 'Start/end request identity differs')
            require(end.get('outcome') != 'unknown' and end['arm'] == arm and end['plan_sha256'] == plan_hash,
                    'Unknown outcome or mismatched request plan/arm')
            sid, stage = end['sample_id'], end['stage']
            require(sid in by_id and stage in ('retrieval', 'qa'), 'Physical request is outside frozen stage/case')
            request_path, request_body = wire_bytes(start, 'request')
            response_path, response_body = wire_bytes(end, 'response')
            require(request_path.is_relative_to(ART / 'wire' / arm / sid) and response_path.is_relative_to(ART / 'wire' / arm / sid),
                    'Physical wire stored outside owned task/arm/case directory')
            for path in (request_path, response_path):
                require(path not in referenced, 'A wire file is multiply referenced')
                referenced.add(path)
            payload = json.loads(request_body)
            require(payload['model'] == 'docmemo-model' and payload['max_tokens'] == 16384
                    and payload['seed'] == 20261022 + by_id[sid]['dataset_index']
                    and payload['chat_template_kwargs']['enable_thinking'] is False,
                    'Actual model/cap/seed/thinking differs')
            expected_sampling = (0.6, 0.95) if stage == 'retrieval' else (0.1, 0.001)
            require((payload['temperature'], payload['top_p']) == expected_sampling, 'Stage sampling differs')
            images = inline_images(payload)
            require(images == end['images'] and len(images) == end['image_count'], 'Actual physical image inventory differs')
            require((stage == 'retrieval' and not images) or (stage == 'qa' and len(images) <= 9), 'Image budget differs')
            if stage == 'retrieval':
                require(payload['messages'] == [{'role': 'user', 'content': summary_prompt(by_id[sid], arm, plan)}],
                        'Actual navigation prompt differs from shared summaries and frozen candidate subset')
                prompts[arm][sid].add(digest(payload['messages']))
            try:
                response = json.loads(response_body)
            except ValueError:
                require(end.get('non_json_response') is True, 'Non-JSON physical response not labelled')
            else:
                require(response.get('usage') == end.get('usage'), 'Response usage differs from ledger')
                actual_choices = [{'index': c.get('index'), 'finish_reason': c.get('finish_reason'), 'message': c.get('message')}
                                  for c in response.get('choices', [])]
                require(actual_choices == end.get('choices', []), 'Physical response choices differ from ledger')
        costs[arm] = {}
        for stage in ('retrieval', 'qa'):
            records = [r for r in ends.values() if r['stage'] == stage]
            costs[arm][stage] = {'calls': len(records),
                'prompt_tokens': sum((r.get('usage') or {}).get('prompt_tokens', 0) for r in records),
                'completion_tokens': sum((r.get('usage') or {}).get('completion_tokens', 0) for r in records),
                'total_tokens': sum((r.get('usage') or {}).get('total_tokens', 0) for r in records),
                'image_exposures': sum(r['image_count'] * r.get('n', 1) for r in records),
                'length_choices': sum(c.get('finish_reason') == 'length' for r in records for c in r.get('choices', [])),
                'unknown_usage_calls': sum(not r.get('usage') for r in records),
                'model_http_seconds': sum(r['elapsed_seconds'] for r in records),
                'http_status': dict(Counter(str(r.get('status_code')) for r in records))}
        outcomes[arm] = {key: dict(Counter(str(r.get(key)) for r in results.values()))
                        for key in ('execution_status', 'final_finish_reason')}
        outcomes[arm]['final_extraction_status'] = dict(Counter(r['final_extraction'].get('status') for r in results.values()))
        outcomes[arm]['final_extraction_reason'] = dict(Counter(str(r['final_extraction'].get('reason')) for r in results.values()))
        outcomes[arm]['stage_calls'] = dict(Counter(json.dumps(r['stage_calls'], sort_keys=True) for r in results.values()))
        descriptions = []
        for case in cases:
            sid = case['sample_id']
            annotations = {p for p in case['input'].get('evidence_pages', []) if type(p) is int and p > 0}
            candidates, selected = set(case['candidate_pages_by_arm'][arm]), set(results[sid]['pages_for_qa'])
            descriptions.append({'sample_id': sid, 'answerable_annotation': case['input']['answer'] != 'Not answerable',
                'annotated_evidence_pages': sorted(annotations), 'candidate_pages': sorted(candidates), 'qa_pages': sorted(selected),
                'annotated_in_candidate_pages': sorted(annotations & candidates),
                'annotated_in_qa_pages': sorted(annotations & selected),
                'annotated_missing_from_candidates': sorted(annotations - candidates),
                'qa_pages_outside_candidate_set': sorted(selected - candidates),
                'all_annotated_in_candidates': bool(annotations) and annotations <= candidates,
                'all_annotated_in_qa': bool(annotations) and annotations <= selected})
        overlap[arm] = {'per_case': descriptions,
                       'all_annotated_in_candidates_count': sum(r['all_annotated_in_candidates'] for r in descriptions),
                       'all_annotated_in_qa_count': sum(r['all_annotated_in_qa'] for r in descriptions),
                       'interpretation': 'Descriptive annotation overlap only; no claim of necessary facts, correctness, answerability, or a causal mechanism.'}
    actual = {path.resolve() for path in (ART / 'wire').rglob('*') if path.is_file()}
    require(actual == referenced, 'Wire inventory differs from ledger: ' + json.dumps({
        'unreferenced': sorted(map(str, actual - referenced)), 'missing': sorted(map(str, referenced - actual))}))
    same_set, same_prompt, different_prompt, same_qa = [], [], [], []
    for case in cases:
        sid = case['sample_id']
        if set(case['candidate_pages_by_arm']['cached']) == set(case['candidate_pages_by_arm']['online']):
            same_set.append(sid)
            if prompts['cached'][sid] and prompts['online'][sid]:
                require(prompts['cached'][sid] == prompts['online'][sid], 'Equal candidate sets have unequal full navigation prompts')
        if prompts['cached'][sid] and prompts['online'][sid]:
            (same_prompt if prompts['cached'][sid] == prompts['online'][sid] else different_prompt).append(sid)
        if set(all_results['cached'][sid]['pages_for_qa']) == set(all_results['online'][sid]['pages_for_qa']):
            same_qa.append(sid)
    sessions = rows(output / 'online_sessions.jsonl')
    require(all(r['source_manifest_sha256'] == sha(manifest_path.read_bytes()) and r['retrieval_freeze_sha256'] == sha(retrieval_path.read_bytes())
                and r['status'] == 'complete' and r.get('network_attempts') == 0 and r.get('llm_requests') == 0 for r in sessions),
            'Online source sessions do not match corrected runtime or contain nonterminal/network activity')
    source_cost = {'online_queries': len(provenance), 'session_count': len(sessions),
        'process_wall_seconds': sum(r['process_wall_seconds'] for r in sessions),
        'model_load_wall_seconds': sum(r.get('model_load_wall_seconds') or 0 for r in sessions),
        'cache_read_wall_seconds': sum(r.get('cache_read_wall_seconds') or 0 for r in sessions),
        'query_wall_seconds': sum(r['wall_seconds'] for r in provenance),
        'query_cpu_seconds': sum(r['cpu_seconds'] for r in provenance),
        'timing': {key: sum(r.get('timing', {}).get(key, 0) for r in provenance)
                   for key in sorted({key for r in provenance for key in r.get('timing', {})})},
        'cached_lookup_wall_seconds': sum(r['timing'].get('cached_lookup_wall_seconds', 0) for r in provenance),
        'excluded_mpdoc_preflight_wall_seconds': max((r.get('excluded_mpdoc_preflight_wall_seconds', 0) for r in sessions), default=0),
        'historical_cache_preparation_cost': 'not measured; original historical preprocessing is not rerun',
        'scope': 'Fresh docmemo CPU online source cost is separate from downstream LLM HTTP time; injected candidate-file reading is not reported as online retrieval cost.'}
    output_value = {'version': 'T024_supplement_v1', 'source_sha256': sha(Path(__file__).read_bytes()), 'plan_sha256': plan_hash,
        'passed': True, 'model_or_judge_calls': 0, 'metadata_exact_T023_membership_order_and_fields': True,
        'case_pairs': len(cases), 'documents': len({c['input']['doc_id'] for c in cases}),
        'strata': dict(Counter(c['group'] for c in cases)), 'wire_files': len(actual),
        'wire_inventory_equals_ledger': True, 'all_wire_body_and_stored_hashes_checked': True,
        'expected_wire_files_if_two_calls_per_job': 640, 'observed_exactly_640_wire_files': len(actual) == 640,
        'stage_costs': costs, 'candidate_source_cost': source_cost, 'outcomes': outcomes,
        'same_candidate_set_ids': same_set, 'same_actual_navigation_prompt_ids': same_prompt,
        'different_actual_navigation_prompt_ids': different_prompt, 'same_actual_qa_page_set_ids': same_qa,
        'annotation_overlap_descriptive': overlap,
        'interpretation': 'Same-candidate-set pairs have equal complete navigation prompts. Fresh same-input generation differences do not establish differential candidate exposure.'}
    destination = output / 'supplement.json'
    body = (json.dumps(output_value, ensure_ascii=False, indent=2) + '\n').encode()
    if destination.exists():
        require(destination.read_bytes() == body, 'Existing complete supplement differs; inspect before replacing')
    else:
        with destination.open('xb') as handle:
            handle.write(body)
    return output_value


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=OUT)
    args = parser.parse_args()
    value = analyze(args.output)
    print(json.dumps({key: value[key] for key in ['passed', 'case_pairs', 'wire_files',
        'metadata_exact_T023_membership_order_and_fields', 'wire_inventory_equals_ledger']}, ensure_ascii=False))


if __name__ == '__main__':
    main()
