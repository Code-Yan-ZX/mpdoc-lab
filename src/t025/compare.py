"""Read-only paired mechanical comparison of the fixed T021-v2 discordances.

Reads original saved HTTP bytes and traces; never imports a model client, calls
an API, recomputes embeddings, assigns correctness, or modifies old artifacts.
Earliest observable input differences are descriptive locations, not causes.
"""
from __future__ import annotations

import argparse
import base64
from collections import Counter
import gzip
import hashlib
import json
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'research/results/T025'
OLD = ROOT / 'research/results/T021'
METHODS = ('sd', 'sdp')


def require(value, message):
    if not value:
        raise ValueError(message)


def sha(body):
    return hashlib.sha256(body).hexdigest()


def digest(value):
    return sha(json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(',', ':')).encode())


def rows(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def resolve(path):
    path = Path(path)
    return path if path.is_absolute() else ROOT / path


def read_json(path, expected=None):
    path = resolve(path)
    stored = path.read_bytes()
    body = gzip.decompress(stored) if path.suffix == '.gz' else stored
    require(expected is None or sha(body) == expected, f'Original content hash changed: {path}')
    return json.loads(body), {'path': str(path), 'body_sha256': sha(body), 'stored_sha256': sha(stored), 'body_bytes': len(body)}


def text_of(payload):
    texts = []
    for message in payload.get('messages', []):
        content = message.get('content')
        if isinstance(content, str):
            texts.append(content)
        elif isinstance(content, list):
            texts.extend(part['text'] for part in content if part.get('type') == 'text')
    return '\n'.join(texts)


def tag(text, name):
    match = re.search(r'<' + re.escape(name) + r'>(.*?)</' + re.escape(name) + r'>', text, re.S)
    return match.group(1) if match else None


def masked(text, names):
    for name in names:
        text = re.sub(r'(<' + re.escape(name) + r'>).*?(</' + re.escape(name) + r'>)',
                      lambda match: match[1] + '{' + name.upper() + '}' + match[2], text, flags=re.S)
    return text


def body_records(body, header):
    matches = list(re.finditer(header, body, re.M))
    records, sequence = {}, []
    for index, match in enumerate(matches):
        page = int(match[1])
        end = matches[index + 1].start() if index + 1 < len(matches) else len(body)
        content = body[match.end():end]
        # Each upstream formatter appends exactly two separator newlines.
        content = content[:-2] if content.endswith('\n\n') else content
        sequence.append(page)
        if page not in records:
            records[page] = {'sha256': sha(content.encode()), 'chars': len(content),
                             'start_character': match.end(), 'end_character_including_separator': end}
    return records, sequence, len(sequence) == len(set(sequence))


def retrieval_view(payload):
    text = text_of(payload)
    region = tag(text, 'page_summaries')
    require(region is not None, 'Retrieval request lacks actual page_summaries')
    records, sequence, unambiguous = body_records(region, r'^Page ([0-9]+): ')
    return {'request_payload_sha256_canonical': digest(payload),
            'summary_region_sha256': sha(region.encode()), 'summary_region_chars': len(region),
            'presented_pages': sequence, 'summary_blocks': {str(k): v for k, v in records.items()},
            'summary_header_parse_unambiguous': unambiguous,
            'outside_summary_prompt_sha256': sha(masked(text, ['page_summaries']).encode()),
            'query': tag(text, 'user_query'),
            'parameters': {key: value for key, value in payload.items() if key != 'messages'},
            'parameters_sha256': digest({key: value for key, value in payload.items() if key != 'messages'}),
            'message_roles': [message.get('role') for message in payload.get('messages', [])]}


def qa_view(payload, row):
    text = text_of(payload)
    retrieved = tag(text, 'retrieved_pages')
    require(retrieved is not None, 'QA physical request lacks retrieved_pages')
    pages = [int(n) for n in re.findall(r'\d+', retrieved)]
    image_order = []
    for message in payload.get('messages', []):
        content = message.get('content')
        if not isinstance(content, list):
            continue
        for part in content:
            if part.get('type') == 'image_url':
                url = part['image_url']['url']
                require(url.startswith('data:') and ';base64,' in url, 'Unexpected remote image')
                body = base64.b64decode(url.split(';base64,', 1)[1], validate=True)
                image_order.append({'sha256': sha(body), 'bytes': len(body), 'detail': part['image_url'].get('detail')})
    require(len(image_order) == len(row.get('images', [])), 'Actual image count differs from physical ledger')
    require(all(image['sha256'] == record.get('sha256') for image, record in zip(image_order, row.get('images', []))),
            'Actual image order/hash differs from physical ledger')
    require(len(pages) == len(image_order), 'Physical QA page labels/image count do not align')
    text_region = tag(text, 'page_text')
    require(text_region is not None, 'QA physical request lacks page_text')
    text_records, text_order, unambiguous = body_records(text_region, r'^--- Page ([0-9]+) Text ---\n')
    summary = tag(text, 'document_summary')
    return {'request_payload_sha256_canonical': digest(payload), 'pages_in_actual_prompt_order': pages,
            'image_hashes_in_actual_order': [r['sha256'] for r in image_order],
            'images': [dict(page=page, **image) for page, image in zip(pages, image_order)],
            'document_summary': summary, 'document_summary_sha256': sha((summary or '').encode()),
            'page_text_sha256': sha(text_region.encode()), 'page_text_chars': len(text_region),
            'page_text_blocks': {str(k): v for k, v in text_records.items()}, 'text_header_order': text_order,
            'text_header_parse_unambiguous': unambiguous,
            'question': tag(text, 'question'),
            'outside_dynamic_prompt_sha256': sha(masked(text, ['retrieved_pages', 'page_text', 'document_summary']).encode()),
            'parameters': {key: value for key, value in payload.items() if key != 'messages'},
            'parameters_sha256': digest({key: value for key, value in payload.items() if key != 'messages'})}


def selected_pages(raw):
    start, end = raw.find('<selected_pages>'), raw.find('</selected_pages>')
    return ([int(n) for n in re.findall(r'\d+', raw[start + len('<selected_pages>'):end].strip())]
            if start != -1 else [])


def initial_navigation(trace):
    for event in trace.get('trace', []):
        if event['event'] == 'retrieval_raw' and isinstance(event.get('raw_content'), str):
            raw = event['raw_content']
            return {'raw_sha256': sha(raw.encode()), 'raw_characters': len(raw),
                    'selected_pages_before_cap': selected_pages(raw),
                    'document_summary': (tag(raw, 'document_summary') or '').strip(),
                    'raw_content_for_binding': raw}
    return None


def method_view(method, result, score, ledger):
    trace, trace_ref = read_json(result['trace_path'])
    require(sha(resolve(result['trace_path']).read_bytes()) == result['trace_sha256'], 'Original trace stored hash changed')
    require(trace.get('sample_id') == result['sample_id'] and trace.get('method') == method, 'Trace identity differs')
    events = trace.get('trace', [])
    candidates = [event for event in events if event['event'] == 'candidates']
    qa_inputs = [event for event in events if event['event'] == 'qa_input']
    qa_images = [event for event in events if event['event'] == 'qa_images']
    nav = initial_navigation(trace)
    calls, retrievals, qa = [], [], []
    first_accepted_binding = None
    for request_index, rid in enumerate(result['request_ids']):
        require(rid in ledger['starts'] and rid in ledger['ends'], 'Original physical request is unsettled')
        start, end = ledger['starts'][rid], ledger['ends'][rid]
        require(start['sample_id'] == result['sample_id'] and start['method'] == method, 'Original request identity differs')
        payload, request_ref = read_json(start['request_path'], start['request_sha256'])
        response, response_ref = read_json(end['response_path'], end['response_sha256'])
        content = text_of(payload)
        stage = 'retrieval' if '<page_summaries>' in content else 'qa' if '<retrieved_pages>' in content else 'unknown'
        require(stage != 'unknown', 'Unknown original physical generation stage')
        choices = response.get('choices', [])
        raw = ((choices[0].get('message') or {}).get('content') if choices else None)
        record = {'request_index': request_index, 'request_id': rid, 'stage': stage,
                  'actual_endpoint_from_ledger': start.get('url'),
                  'actual_wire_seed_present': 'seed' in payload,
                  'actual_wire_seed': payload.get('seed'),
                  'actual_messages_sha256_canonical': digest(payload.get('messages')),
                  'request_source': request_ref, 'response_source': response_ref,
                  'http_status': end.get('status_code'), 'response_finish_reasons': [c.get('finish_reason') for c in choices],
                  'response_content_sha256': sha(raw.encode()) if isinstance(raw, str) else None,
                  'response_content_characters': len(raw) if isinstance(raw, str) else 0,
                  'response_literal_tag_markers': [{'tag': match[0], 'position': match.start()}
                       for match in re.finditer(r'</?(?:scratchpad|think|analysis|answer|not_answerable|query_update|notes)>', raw or '', re.I)],
                  'response_closed_terminal_blocks': [{'tag': match[1], 'start': match.start(),
                       'chars': len(match[2]), 'content_sha256': sha(match[2].encode()), 'verbatim_first300': match[2][:300]}
                       for match in re.finditer(r'<(answer|not_answerable|query_update)>(.*?)</\1>', raw or '', re.S | re.I)],
                  'response_usage': response.get('usage'), 'physical_http_seconds': end.get('elapsed_seconds'),
                  'response_server_error': response.get('error')}
        calls.append(record)
        if stage == 'retrieval':
            view = retrieval_view(payload)
            retrievals.append(dict(record, **view))
            if nav and first_accepted_binding is None and raw == nav['raw_content_for_binding']:
                first_accepted_binding = rid
        else:
            view = qa_view(payload, end)
            qa.append(dict(record, **view))
    require(len(calls) == result['calls'], 'Terminal physical-call count differs')
    if nav:
        require(first_accepted_binding is not None, 'Accepted first retrieval raw is not bound to original HTTP response')
        nav.pop('raw_content_for_binding')
        nav['bound_request_id'] = first_accepted_binding
        nav['selected_pages_after_cap_before_alignment'] = qa_images[0]['requested_pages'] if qa_images else []
        nav['actual_first_qa_pages'] = qa[0]['pages_in_actual_prompt_order'] if qa else []
        nav['configured_max_pages'] = trace.get('config', {}).get('max_pages')
        nav['cap_effective'] = method == 'sdp'
        nav['cap_removed_pages'] = (nav['selected_pages_before_cap'][trace.get('config', {}).get('max_pages', 9):]
                                    if method == 'sdp' else [])
    require(len(qa) == len(qa_inputs), 'QA invocation/physical request count differs; inspect retries explicitly')
    retry_counts = {'physical_generation_calls': len(calls), 'retrieval_http_calls': len(retrievals), 'qa_http_calls': len(qa),
                    'candidate_event_count': len(candidates), 'qa_input_event_count': len(qa_inputs),
                    'retrieval_accepted_response_events': sum(e['event'] == 'retrieval_raw' for e in events),
                    'qa_raw_response_events': sum(e['event'] == 'qa_raw' for e in events),
                    'retrieval_calls_beyond_normal_two_turns': max(0, len(retrievals) - 2),
                    'qa_calls_beyond_normal_single_turn': max(0, len(qa) - 1)}
    for index, view in enumerate(qa):
        require(view['pages_in_actual_prompt_order'] == qa_inputs[index]['pages_for_qa'], 'Actual QA order differs from original trace')
    return {'trace_source': trace_ref, 'original_trace_stored_sha256': result['trace_sha256'],
            'first_candidate_rank': candidates[0].get('candidates', []) if candidates else [],
            'first_candidate_source': candidates[0].get('candidate_source') if candidates else None,
            'first_retrieval': retrievals[0] if retrievals else None,
            'all_retrieval_requests': retrievals, 'first_accepted_navigation': nav,
            'all_qa_requests': qa, 'all_physical_requests': calls, 'physical_counts': retry_counts,
            'terminal': {'execution_status': result['execution_status'], 'execution_failure_zero': bool(score.get('execution_failure')),
                         'score': score['score'], 'score_kind': 'execution_failure_zero' if score.get('execution_failure') else 'existing_standing_judge',
                         'raw_judge_score': score.get('raw_judge_score'),
                         'final_finish_reason': result.get('final_finish_reason'), 'final_truncated': result.get('final_truncated'),
                         'final_extraction': result.get('final_extraction'), 'predicted_answer_v2': result['predicted_answer'],
                         'predicted_answer_v2_sha256': sha(result['predicted_answer'].encode()),
                         'method_response_type': result.get('method_response_type'), 'error': result.get('error')},
            'terminal_raw_tag_inventory': [dict(request_id=r['request_id'],
                 response_source=r['response_source'], finish_reasons=r['response_finish_reasons'],
                 literal_tag_markers=r['response_literal_tag_markers'],
                 closed_terminal_blocks=r['response_closed_terminal_blocks'])
                 for r in qa],
            'source_configuration': {key: trace.get('config', {}).get(key) for key in
                ['source', 'source_commit', 'summaries_dir', 'max_pages', 'max_rounds', 'max_iter', 'max_call_retries',
                 'seed', 'use_maxsim_scores', 'force_top5_maxsim', 'maxsim_budget_replace']}}


def compare_blocks(first, second):
    first, second = first or {}, second or {}
    common = sorted(set(first) & set(second), key=int)
    return {'common_page_count': len(common),
            'same_exact_wire_string_pages': [int(p) for p in common if first[p]['sha256'] == second[p]['sha256']],
            'different_exact_wire_string_pages': [int(p) for p in common if first[p]['sha256'] != second[p]['sha256']],
            'sd_only_pages': sorted(map(int, set(first) - set(second))), 'sdp_only_pages': sorted(map(int, set(second) - set(first)))}


def pair(methods):
    sd, sdp = [methods[method] for method in METHODS]
    a, b = sd['first_retrieval'], sdp['first_retrieval']
    candidate = {'same_set': set(sd['first_candidate_rank']) == set(sdp['first_candidate_rank']),
                 'same_rank': sd['first_candidate_rank'] == sdp['first_candidate_rank'],
                 'sd_only_pages': sorted(set(sd['first_candidate_rank']) - set(sdp['first_candidate_rank'])),
                 'sdp_only_pages': sorted(set(sdp['first_candidate_rank']) - set(sd['first_candidate_rank']))}
    retrieval = None
    if a and b:
        retrieval = {'same_presented_order': a['presented_pages'] == b['presented_pages'],
            'same_presented_set': set(a['presented_pages']) == set(b['presented_pages']),
            'rank_only_metadata_difference': candidate['same_set'] and not candidate['same_rank'],
            'rank_order_is_not_itself_prompt_presentation': True,
            'same_summary_region_bytes': a['summary_region_sha256'] == b['summary_region_sha256'],
            'common_page_summary_strings': compare_blocks(a['summary_blocks'], b['summary_blocks']),
            'same_outside_summary_prompt': a['outside_summary_prompt_sha256'] == b['outside_summary_prompt_sha256'],
            'same_sampling_and_request_parameters': a['parameters'] == b['parameters'],
            'parameter_differences': {key: {'sd': a['parameters'].get(key), 'sdp': b['parameters'].get(key)}
                for key in sorted(set(a['parameters']) | set(b['parameters'])) if a['parameters'].get(key) != b['parameters'].get(key)},
            'same_complete_actual_first_retrieval_payload': a['request_payload_sha256_canonical'] == b['request_payload_sha256_canonical']}
    qa_comparisons = []
    for index in range(max(len(sd['all_qa_requests']), len(sdp['all_qa_requests']))):
        if index >= len(sd['all_qa_requests']) or index >= len(sdp['all_qa_requests']):
            qa_comparisons.append({'qa_index': index, 'both_have_request': False})
            continue
        first, second = sd['all_qa_requests'][index], sdp['all_qa_requests'][index]
        by_page = [{image['page']: image['sha256'] for image in r['images']} for r in (first, second)]
        common = sorted(set(by_page[0]) & set(by_page[1]))
        qa_comparisons.append({'qa_index': index, 'both_have_request': True,
            'same_page_order': first['pages_in_actual_prompt_order'] == second['pages_in_actual_prompt_order'],
            'same_page_set': set(first['pages_in_actual_prompt_order']) == set(second['pages_in_actual_prompt_order']),
            'same_image_order': first['image_hashes_in_actual_order'] == second['image_hashes_in_actual_order'],
            'same_image_set': set(first['image_hashes_in_actual_order']) == set(second['image_hashes_in_actual_order']),
            'common_page_images_equal': [p for p in common if by_page[0][p] == by_page[1][p]],
            'common_page_images_different': [p for p in common if by_page[0][p] != by_page[1][p]],
            'same_document_summary': first['document_summary'] == second['document_summary'],
            'same_page_text_region': first['page_text_sha256'] == second['page_text_sha256'],
            'common_page_text_strings': compare_blocks(first['page_text_blocks'], second['page_text_blocks']),
            'same_outside_dynamic_prompt': first['outside_dynamic_prompt_sha256'] == second['outside_dynamic_prompt_sha256'],
            'same_sampling_and_parameters': first['parameters'] == second['parameters'],
            'same_complete_actual_messages_including_images': first['actual_messages_sha256_canonical'] == second['actual_messages_sha256_canonical'],
            'same_complete_actual_qa_payload': first['request_payload_sha256_canonical'] == second['request_payload_sha256_canonical']})
    first_input = {'stage': None, 'components': [], 'interpretation': 'Earliest observable request input divergence, not attribution of outcome cause.'}
    if not a or not b:
        first_input.update(stage='before_first_retrieval', components=['missing_request'])
    elif not retrieval['same_complete_actual_first_retrieval_payload']:
        components = []
        if not retrieval['same_presented_set']: components.append('presented_candidate_page_set')
        if retrieval['common_page_summary_strings']['different_exact_wire_string_pages']: components.append('shared_page_summary_strings')
        if not retrieval['same_summary_region_bytes'] and not components: components.append('summary_region_order_or_format')
        if not retrieval['same_outside_summary_prompt']: components.append('prompt_outside_summary_field')
        if not retrieval['same_sampling_and_request_parameters']: components.append('sampling_or_other_request_parameters')
        first_input.update(stage='first_retrieval_request', components=components or ['message_structure'])
    else:
        differing_qa = next((r for r in qa_comparisons if not r.get('same_complete_actual_qa_payload')), None)
        if differing_qa:
            first_input.update(stage='qa_request', qa_index=differing_qa['qa_index'], components=[key for key, value in differing_qa.items() if key.startswith('same_') and value is False])
        else:
            first_input.update(stage='no_observed_input_divergence_before_terminal', components=[])
    return {'candidate_comparison': candidate, 'first_retrieval_comparison': retrieval,
            'qa_request_comparisons': qa_comparisons,
            'first_accepted_navigation_comparison': {'same_document_summary': bool(sd['first_accepted_navigation'] and sdp['first_accepted_navigation'] and
                sd['first_accepted_navigation']['document_summary'] == sdp['first_accepted_navigation']['document_summary']),
                'same_selected_pages_before_cap': bool(sd['first_accepted_navigation'] and sdp['first_accepted_navigation'] and
                sd['first_accepted_navigation']['selected_pages_before_cap'] == sdp['first_accepted_navigation']['selected_pages_before_cap'])},
            'earliest_observable_input_divergence': first_input,
            'earliest_metadata_divergence': 'candidate_set' if not candidate['same_set'] else 'candidate_rank_only' if not candidate['same_rank'] else 'none_in_candidate_metadata',
            'same_final_v2_answer': sd['terminal']['predicted_answer_v2'] == sdp['terminal']['predicted_answer_v2'],
            'same_execution_status': sd['terminal']['execution_status'] == sdp['terminal']['execution_status']}


def immutable(path, body):
    if path.exists():
        require(path.read_bytes() == body, f'Existing T025 output differs: {path}')
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open('xb') as handle: handle.write(body)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cohort', type=Path, default=OUT / 'cohort.jsonl')
    parser.add_argument('--output', type=Path, default=OUT / 'mechanical_comparison.jsonl')
    args = parser.parse_args()
    cohort = rows(args.cohort)
    require(len(cohort) == len({r['sample_id'] for r in cohort}) == 224, 'T025 must retain all 224 fixed discordances')
    ledgers = {}
    for method in METHODS:
        events = rows(OLD / 'formal' / method / 'requests.jsonl')
        ledgers[method] = {'starts': {r['request_id']: r for r in events if r['event'] == 'start'},
                           'ends': {r['request_id']: r for r in events if r['event'] == 'end'}}
    audit_path = ROOT / 'research/results/T022/provenance/pdf_resource_audit.json'
    pdf_audit = json.loads(audit_path.read_text())
    pdf_records = {row['file']: row for row in pdf_audit['files']}
    server_path = OLD / 'server.json'
    server = json.loads(server_path.read_text())
    comparisons = []
    for index, case in enumerate(cohort):
        methods = {}
        for method in METHODS:
            result, score = case['results_by_method'][method], case['scores_by_method'][method]
            require(result['input'] == case['input'] and result['sample_id'] == score['sample_id'] == case['sample_id'], 'Original paired case identity differs')
            methods[method] = method_view(method, result, score, ledgers[method])
        doc = case['input']['doc_id']; original = pdf_records[doc]
        duplicates = next((files for files in pdf_audit['duplicate_groups'].values() if doc in files), [])
        comparisons.append({'version': 'T025_original_wire_pair_comparison_v1', 'sample_id': case['sample_id'],
            'dataset_index': case['dataset_index'], 'direction': case['direction'], 'input': case['input'],
            'score_delta_sdp_minus_sd': case['baseline_scores']['sdp'] - case['baseline_scores']['sd'],
            'pdf_resource_flags': {'file': doc, 'known_identity_anomaly': doc in ['mi_phone.pdf', 'dr-vorapptchapter1emissionsources-121120210508-phpapp02_95.pdf'],
                'hash_matches_cached_hf_lfs': original.get('hash_matches_cached_hf_lfs'),
                'bytes_match_cached_hf_size': original.get('bytes_match_cached_hf_size'),
                'duplicate_content_files': duplicates, 'source_audit': str(audit_path), 'source_audit_sha256': sha(audit_path.read_bytes()),
                'no_case_or_score_removed': True},
            'methods': methods, **pair(methods),
            'historical_server_provenance': {'path': str(server_path), 'sha256': sha(server_path.read_bytes()),
                'gpu': server.get('gpu', server.get('gpu_id')), 'port': server.get('port'),
                'model_command': server.get('command'),
                'scope': 'Historical owned-server record is provenance metadata; each request endpoint and transmitted seed are read directly from its original ledger/wire.'},
            'interpretation_limits': ['Observed differences are locations for later original-PDF fact review, not single-component causal effects.',
                'Summary differences are extracted from actual historical request strings and may be pervasive; prevalence does not attribute advantage.',
                'Rank-only metadata differences do not establish a different numerically sorted presentation.',
                'No new scores or answers are produced; execution-failure zeros remain distinct from existing raw judgments.']})
        if (index + 1) % 25 == 0: print(json.dumps({'completed_pairs': index + 1, 'model_or_api_calls': 0}), flush=True)
    body = ''.join(json.dumps(record, ensure_ascii=False) + '\n' for record in comparisons).encode()
    immutable(args.output, body)
    execution_related = [r for r in comparisons if any(r['methods'][m]['terminal']['execution_failure_zero'] for m in METHODS)]
    summary = {'version': 'T025_mechanical_summary_v1', 'source_sha256': sha(Path(__file__).read_bytes()),
        'cohort_sha256': sha(args.cohort.read_bytes()), 'comparison_sha256': sha(body), 'case_pairs': len(comparisons),
        'directions': dict(Counter(r['direction'] for r in comparisons)),
        'earliest_observable_input_divergence': dict(Counter(r['earliest_observable_input_divergence']['stage'] for r in comparisons)),
        'same_candidate_sets': sum(r['candidate_comparison']['same_set'] for r in comparisons),
        'same_candidate_rank': sum(r['candidate_comparison']['same_rank'] for r in comparisons),
        'same_numeric_presented_order': sum(r['first_retrieval_comparison']['same_presented_order'] for r in comparisons),
        'same_actual_first_retrieval_request': sum(r['first_retrieval_comparison']['same_complete_actual_first_retrieval_payload'] for r in comparisons),
        'same_actual_summary_region': sum(r['first_retrieval_comparison']['same_summary_region_bytes'] for r in comparisons),
        'same_prompt_outside_summary': sum(r['first_retrieval_comparison']['same_outside_summary_prompt'] for r in comparisons),
        'same_actual_retrieval_parameters': sum(r['first_retrieval_comparison']['same_sampling_and_request_parameters'] for r in comparisons),
        'execution_zero_related_pairs': len(execution_related), 'execution_zero_related_net_sdp': sum(r['score_delta_sdp_minus_sd'] for r in execution_related),
        'both_success_net_sdp': sum(r['score_delta_sdp_minus_sd'] for r in comparisons if r not in execution_related),
        'status_by_direction': dict(Counter(str((r['methods']['sd']['terminal']['execution_status'], r['methods']['sdp']['terminal']['execution_status'], r['direction'])) for r in comparisons)),
        'physical_generation_calls': {m: sum(r['methods'][m]['physical_counts']['physical_generation_calls'] for r in comparisons) for m in METHODS},
        'qa_calls_beyond_single_turn': {m: sum(r['methods'][m]['physical_counts']['qa_calls_beyond_normal_single_turn'] for r in comparisons) for m in METHODS},
        'actual_wire_seed_present_requests': {m: sum(call['actual_wire_seed_present'] for r in comparisons for call in r['methods'][m]['all_physical_requests']) for m in METHODS},
        'actual_wire_endpoints': {m: dict(Counter(call['actual_endpoint_from_ledger'] for r in comparisons for call in r['methods'][m]['all_physical_requests'])) for m in METHODS},
        'pdf_identity_anomaly_case_ids': [r['sample_id'] for r in comparisons if r['pdf_resource_flags']['known_identity_anomaly']],
        'model_or_api_calls': 0, 'new_judgments': 0, 'causal_claims': False}
    immutable(args.output.with_name('mechanical_summary.json'), (json.dumps(summary, ensure_ascii=False, indent=2) + '\n').encode())
    print(json.dumps(summary, ensure_ascii=False), flush=True)


if __name__ == '__main__': main()
