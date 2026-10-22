"""Audit retained T021 failures without generating, rescoring, or changing results.

The output distinguishes explicit terminal suffixes that can be reviewed for
offline recovery from truncated output, query continuations, and exceptions.
It does not assert that a recoverable candidate is correct or change the frozen
terminal contract. Run with Python 3 from the repository root.
"""
import argparse
from collections import Counter, defaultdict
from datetime import datetime
import gzip
import hashlib
import json
from pathlib import Path
import re
import sys
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.t021.response import outside_analysis

OUT = ROOT / 'research/results/T021'
METHODS = ('sd', 'sdp', 'docmemo', 'doclens')
TERMINAL = re.compile(r'^[ \t]*<(answer|not_answerable)>(.*?)</\1>', re.M | re.S | re.I)
QUERY = re.compile(r'<(query_update|visual_query)>(.*?)</\1>', re.S | re.I)
PAGE_FOOTER = re.compile(r'<(useful_pages|irrelevant_pages)>.*?</\1>', re.S | re.I)


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def read_rows(path):
    raw = Path(path).read_bytes()
    if raw and not raw.endswith(b'\n'):
        raise RuntimeError(f'Incomplete input journal: {path}')
    return [json.loads(line) for line in raw.splitlines() if line.strip()], dict(
        path=str(path), bytes=len(raw), sha256=sha(raw))


def read_trace(row):
    path = Path(row['trace_path'])
    stored = path.read_bytes()
    digest = sha(stored)
    recorded = row.get('trace_sha256')
    if recorded and recorded != digest:
        raise RuntimeError(f'Trace hash mismatch: {path}')
    raw = gzip.decompress(stored) if path.suffix == '.gz' else stored
    return json.loads(raw), dict(path=str(path), sha256=digest, recorded_sha256=recorded,
                                 recorded_hash_matches=recorded == digest if recorded else None)


def request_kind(event):
    error = str(event.get('error') or '')
    server = event.get('server_error') or {}
    message = str(server.get('message') or '') if isinstance(server, dict) else str(server)
    if 'ReadTimeout' in error:
        return 'read_timeout'
    if 'exceeds' in message.lower() and 'context' in message.lower():
        return 'context_overflow'
    if event.get('status_code') == 500:
        return 'http_500'
    if event.get('status_code') != 200 or error or server:
        return 'other_request_error'
    return None


def final_raw(row, trace):
    if row['method'] == 'doclens':
        return row.get('raw_final_response') or ''
    responses = [event.get('raw_content') or '' for event in trace.get('trace', [])
                 if event.get('event') == 'qa_raw']
    return responses[-1] if responses else ''


def extraction_review_flags(row, trace):
    """Lexical warning flags are review leads, not proof of invalid extraction."""
    raw = final_raw(row, trace)
    flags = []
    if row.get('final_truncated'):
        flags.append('final_length')
    opens = re.findall(r'<(?:scratchpad|think)>', raw, re.I)
    if len(opens) > 1:
        flags.append('lexical_repeated_analysis_openers')
    depth, maximum = 0, 0
    for match in re.finditer(r'<(/?)(?:scratchpad|think)>', raw, re.I):
        depth = max(0, depth - 1) if match.group(1) else depth + 1
        maximum = max(maximum, depth)
    if maximum > 1:
        flags.append('lexical_nested_analysis_tags')
    if len([match for match in TERMINAL.finditer(raw) if match.group(2).strip()]) > 1:
        flags.append('multiple_line_anchored_terminal_blocks')
    answer = row.get('predicted_answer') or ''
    if re.search(r'</?(?:scratchpad|think|answer|not_answerable|query_update|visual_query)>', answer, re.I):
        flags.append('extracted_answer_contains_protocol_tags')
    if re.search(r'\b(?:One final check|This is the right choice)\b', answer, re.I):
        flags.append('extracted_answer_contains_analysis_cue')
    return flags, maximum


def classify(row, trace, ends, common):
    events = trace.get('trace', [])
    qa = [(index, event.get('raw_content') or '') for index, event in enumerate(events)
          if event.get('event') == 'qa_raw']
    raw = final_raw(row, trace)
    clean, repaired = outside_analysis(raw)
    terminals = [match for match in TERMINAL.finditer(raw) if match.group(2).strip()]
    queries = [match for match in QUERY.finditer(raw) if match.group(2).strip()]
    last_terminal = terminals[-1] if terminals else None
    last_query = queries[-1] if queries else None
    tail = raw[last_terminal.end():].strip() if last_terminal else None
    terminal_suffix = bool(last_terminal and not PAGE_FOOTER.sub('', tail).strip())
    tag_counts = {tag: dict(open=len(re.findall(fr'<{tag}>', raw, re.I)),
                           close=len(re.findall(fr'</{tag}>', raw, re.I)))
                  for tag in ('scratchpad', 'think')}
    one_unclosed_scratchpad = (raw.lstrip().startswith('<scratchpad>')
                              and tag_counts['scratchpad'] == dict(open=1, close=0)
                              and tag_counts['think'] == dict(open=0, close=0))
    kinds = Counter(kind for event in ends if (kind := request_kind(event)))
    qa_responses = [(event, choice) for event in ends for choice in event.get('choices', [])
                    if raw and (choice.get('message', {}).get('content') or '') == raw]
    matching_end, choice = qa_responses[-1] if qa_responses else ({}, {})
    finish = row.get('final_finish_reason')
    if choice and choice.get('finish_reason') != finish:
        raise RuntimeError(f'Final finish reason mismatch: {row["method"]}/{row["sample_id"]}')
    analysis_after = [event['event'] for event in events[qa[-1][0] + 1:]
                      if event.get('event') in ('candidates', 'retrieval_raw', 'retrieval_input', 'selected_pages')] if qa else []
    recovery_candidate = bool(
        finish == 'stop' and terminal_suffix and one_unclosed_scratchpad
        and not re.search(r'</?(?:think|scratchpad)>', last_terminal.group(2), re.I))
    status = row['final_extraction']['status']
    if status == 'exception':
        cause = 'read_timeout_exception' if 'ReadTimeout' in trace.get('traceback', '') else 'other_exception'
    elif row.get('final_truncated'):
        cause = 'final_output_length'
    elif not raw:
        cause = 'context_overflow_empty_qa' if kinds['context_overflow'] else (
            'http_500_empty_qa' if kinds['http_500'] else 'empty_qa_other')
    elif last_query and (not last_terminal or last_query.start() > last_terminal.start()):
        cause = 'query_update_at_chat_boundary'
    elif recovery_candidate:
        cause = 'explicit_terminal_suffix_offline_recovery_candidate'
    elif last_terminal:
        cause = 'complete_terminal_followed_by_more_analysis'
    else:
        cause = 'other_missing_terminal'
    return dict(method=row['method'], sample_id=row['sample_id'], common200=row['sample_id'] in common,
                group=row['group'], cause=cause, execution_status=row['execution_status'],
                extraction_status=status, original_error=row.get('error'),
                final_finish_reason=finish, final_truncated=row.get('final_truncated'),
                last_qa_max_tokens=matching_end.get('max_tokens'),
                last_qa_completion_tokens=(matching_end.get('usage') or {}).get('completion_tokens'),
                question_completion_tokens=row.get('completion_tokens'),
                raw_chars=len(raw), raw_sha256=sha(raw.encode()), qa_raw_count=len(qa),
                post_qa_retrieval_events=analysis_after,
                configured_chat_max_round=trace.get('config', {}).get('max_rounds'),
                analysis_tag_counts=tag_counts, existing_delimiter_repair=repaired,
                complete_terminal_blocks=len(terminals), complete_query_blocks=len(queries),
                query_visible_outside_analysis=bool(QUERY.search(clean)),
                terminal_suffix=terminal_suffix, terminal_tail_kind=(
                    'empty' if tail == '' else 'page_footer' if terminal_suffix else 'more_content') if last_terminal else None,
                offline_recovery_candidate=recovery_candidate,
                candidate_answer_sha256=sha(last_terminal.group(2).strip().encode()) if recovery_candidate else None,
                candidate_answer_chars=len(last_terminal.group(2).strip()) if recovery_candidate else None,
                request_errors=dict(kinds), trace_error_type=trace.get('error_type'))


def audit(destination):
    common_rows, common_source = read_rows(OUT / 'common200.jsonl')
    common = {row['sample_id'] for row in common_rows}
    sources = {'common200': common_source}
    summaries, cases = {}, []
    for method in METHODS:
        results, sources[method + '_results'] = read_rows(OUT / 'formal' / method / 'results.jsonl')
        requests, sources[method + '_requests'] = read_rows(OUT / 'formal' / method / 'requests.jsonl')
        ends = defaultdict(list)
        for event in requests:
            if event.get('event') == 'end':
                ends[event['sample_id']].append(event)
        failed = [row for row in results if row['execution_status'] == 'failed']
        method_cases, success_review_cases = [], []
        for row in results:
            trace, trace_source = read_trace(row)
            review_flags, lexical_depth = extraction_review_flags(row, trace)
            if row['execution_status'] != 'failed' and not review_flags:
                continue
            case = classify(row, trace, ends[row['sample_id']], common)
            case['trace_source'] = trace_source
            case['extraction_review_flags'] = review_flags
            case['lexical_maximum_analysis_depth'] = lexical_depth
            if row['execution_status'] == 'failed':
                case['case_kind'] = 'failed'
                method_cases.append(case)
            else:
                case['case_kind'] = 'success_flagged_for_extraction_review'
                case['observed_raw_classification'] = case['cause']
                case['cause'] = 'success_flagged_for_extraction_review'
                answer = row.get('predicted_answer') or ''
                case['extracted_answer_sha256'] = sha(answer.encode())
                case['extracted_answer_chars'] = len(answer)
                success_review_cases.append(case)
        cases.extend(method_cases)
        cases.extend(success_review_cases)
        transport = Counter()
        transport_samples = defaultdict(set)
        for sid, events in ends.items():
            for event in events:
                kind = request_kind(event)
                if kind:
                    transport[kind] += 1
                    transport_samples[kind].add(sid)
        summaries[method] = dict(
            total=len(results), failed=len(failed),
            failed_common200=sum(row['sample_id'] in common for row in failed),
            causes_all=dict(Counter(case['cause'] for case in method_cases)),
            causes_common200=dict(Counter(case['cause'] for case in method_cases if case['common200'])),
            failed_final_truncated=sum(bool(row.get('final_truncated')) for row in failed),
            all_final_truncated=sum(bool(row.get('final_truncated')) for row in results),
            all_traces_read_for_extraction_review=len(results),
            successful_rows_flagged_for_extraction_review=len(success_review_cases),
            successful_review_flag_counts=dict(Counter(flag for case in success_review_cases
                                                        for flag in case['extraction_review_flags'])),
            successful_final_truncated_ids=[row['sample_id'] for row in results
                                            if row['execution_status'] == 'success' and row.get('final_truncated')],
            request_errors_all=dict(transport),
            samples_with_request_errors={kind: sorted(ids) for kind, ids in transport_samples.items()},
            recovery_candidate_ids=[case['sample_id'] for case in method_cases if case['offline_recovery_candidate']],
            query_boundary_qa_counts=dict(Counter(case['qa_raw_count'] for case in method_cases
                                                  if case['cause'] == 'query_update_at_chat_boundary')),
            query_boundary_chat_max_round_counts=dict(Counter(case['configured_chat_max_round'] for case in method_cases
                                                  if case['cause'] == 'query_update_at_chat_boundary')),
            query_boundary_with_post_qa_retrieval=sum(bool(case['post_qa_retrieval_events']) for case in method_cases
                                                  if case['cause'] == 'query_update_at_chat_boundary'),
            query_boundary_visible_outside_analysis=sum(case['query_visible_outside_analysis'] for case in method_cases
                                                  if case['cause'] == 'query_update_at_chat_boundary'))
    for relative in ('src/t021/response.py', 'src/t021/baselines.py', 'src/t021/worker.py',
                     'research/results/T021/run_freeze.json'):
        path = ROOT / relative
        sources[relative] = dict(path=str(path), sha256=sha(path.read_bytes()))
    script = Path(__file__)
    summary = dict(schema_version=1, created_local=datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(),
                   purpose='Read-only structural failure audit; no generation, judging, result edits, or correctness claims.',
                   candidate_definition=('Original final finish_reason=stop; one unclosed opening scratchpad; '
                       'complete line-anchored answer/not_answerable block at the output suffix, allowing only page-tag footers; '
                       'no analysis tags inside its body. Candidates require review before any offline extraction amendment.'),
                   classification_order=['exception', 'final_output_length', 'empty_qa_transport_error',
                       'last_explicit_query_after_any_terminal', 'strict_terminal_suffix_candidate',
                       'terminal_followed_by_more_analysis', 'other_missing_terminal'],
                   notes=['Cause counts are mutually exclusive observations, not proof of answer correctness.',
                          'Question completion_tokens sum multiple calls; last_qa_completion_tokens comes from the matching physical response.',
                          'all_final_truncated includes successful rows; failed_final_truncated counts failures only.',
                          'A query at the preserved chat boundary does not prove that further retrieval would solve the question.',
                          'All successful rows are also scanned for repeated/nested lexical analysis tags, multiple terminal blocks, protocol tags/analysis cues in extracted answers, and final length.',
                          'Success review flags can include quoted tags or legitimate content; they require extraction review and never automatically change scores.'],
                   methods=summaries, sources=sources, script_sha256=sha(script.read_bytes()))
    destination.mkdir(parents=True, exist_ok=True)
    cases_body = ''.join(json.dumps(case, ensure_ascii=False) + '\n' for case in cases)
    (destination / 'cases.jsonl').write_text(cases_body)
    summary['cases_sha256'] = sha(cases_body.encode())
    (destination / 'summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2) + '\n')
    return summary


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, default=OUT / 'failure_causes_audit')
    args = parser.parse_args()
    value = audit(args.output_dir)
    print(json.dumps({'output_dir': str(args.output_dir), 'methods': value['methods']}, ensure_ascii=False, indent=2))
