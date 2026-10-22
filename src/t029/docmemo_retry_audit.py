"""Read-only attribution of original DocMemo QA retries; no new judging."""
from collections import Counter, defaultdict
from datetime import datetime, timezone
import gzip
import hashlib
import json
from pathlib import Path
from src.t021_revision.response import extract_final

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'research/results/T029'


def rows(p):
    return [json.loads(v) for v in Path(p).read_text().splitlines() if v.strip()]


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def wire(event, kind):
    body = gzip.decompress(Path(event[kind + '_path']).read_bytes())
    assert hashlib.sha256(body).hexdigest() == event[kind + '_sha256']
    return json.loads(body)


def main():
    inventory_path = OUT / 'docmemo_resources.json'
    inventory = json.loads(inventory_path.read_text())
    ledger_path = ROOT / 'research/results/T021/formal/docmemo/requests.jsonl'
    result_path = ROOT / 'research/results/T021/revision_v2/formal/docmemo/results.jsonl'
    score_path = ROOT / 'research/results/T021/revision_v2/formal/docmemo/scores.jsonl'
    results = {v['sample_id']: v for v in rows(result_path)}
    scores = {v['sample_id']: v for v in rows(score_path)}
    starts, ends = defaultdict(list), {}
    for event in rows(ledger_path):
        if event['event'] == 'start' and event['image_count'] > 0:
            starts[event['sample_id']].append(event)
        elif event['event'] == 'end':
            assert event['request_id'] not in ends
            ends[event['request_id']] = event
    proof, counts = [], Counter()
    for sid, item in inventory['cases'].items():
        qa_starts = sorted(starts[sid], key=lambda v: v['started_unix'])
        assert len(qa_starts) == item['qa_calls']
        if len(qa_starts) == 1:
            continue
        assert 1 < len(qa_starts) <= 3
        attempts = []
        for index, start in enumerate(qa_starts, 1):
            end = ends[start['request_id']]
            wire(start, 'request')
            response = wire(end, 'response') if end.get('response_path') else None
            choices = (response or {}).get('choices') or []
            choice = choices[0] if choices else {}
            raw = (choice.get('message') or {}).get('content')
            finish = choice.get('finish_reason')
            if response:
                recorded_choice = (end.get('choices') or [{}])[0]
                assert (recorded_choice.get('message') or {}).get('content') == raw
                assert recorded_choice.get('finish_reason') == finish
            attempts.append(dict(attempt=index, request_id=start['request_id'],
                                 request_path=start['request_path'], request_sha256=start['request_sha256'],
                                 status_code=end.get('status_code'),
                                 outcome='HTTP_response_received' if response else 'client_transport_exception_no_response',
                                 error=end.get('error'), elapsed_seconds=end['elapsed_seconds'],
                                 response_path=end.get('response_path'), response_sha256=end.get('response_sha256'),
                                 finish_reason=finish, raw_content=raw,
                                 raw_content_sha256=hashlib.sha256(raw.encode()).hexdigest() if raw is not None else None,
                                 final_extraction_v2=extract_final(raw or '', finish_reason=finish)))
        assert len({v['request_sha256'] for v in attempts}) == 1, (sid, 'QA input changed across retries')
        # Original document_qa returns immediately after the first delivered
        # completion. There is no answer-quality test between attempts.
        received = [v for v in attempts if v['raw_content'] is not None]
        assert len(received) <= 1 and (not received or received[0]['attempt'] == len(attempts))
        first, last = attempts[0], attempts[-1]
        final_raw = last['raw_content'] or ''
        parsed = extract_final(final_raw, finish_reason=last['finish_reason'])
        result, score = results[sid], scores[sid]
        assert parsed['answer'] == result['predicted_answer'] == score['predicted_answer']
        assert parsed['status'] == result['final_extraction']['status']
        assert sha(item['original_trace_path']) == item['original_trace_sha256']
        trace = json.loads(Path(item['original_trace_path']).read_text())
        qa_raw_events = [v for v in trace.get('trace', []) if v['event'] == 'qa_raw']
        if received:
            assert len(qa_raw_events) == 1 and qa_raw_events[0]['raw_content'] == final_raw
        else:
            assert not qa_raw_events and 'failed after 3 attempts' in trace['error']
        saved_http = not first['status_code'] and last['status_code'] == 200
        saved_terminal = saved_http and parsed['status'] == 'success'
        counts['cases'] += 1; counts[f"attempts_{len(attempts)}"] += 1
        counts['extra_attempts'] += len(attempts)-1
        counts['first_client_timeouts'] += first['error'] == "ReadTimeout('timed out')"
        counts['HTTP_response_recovered'] += saved_http
        counts['all_attempts_client_timeout'] += all(v['error'] == "ReadTimeout('timed out')" for v in attempts)
        counts['valid_terminal_recovered_v2'] += saved_terminal
        counts['response_but_no_valid_terminal_v2'] += bool(received) and parsed['status'] != 'success'
        counts['still_failed_v2'] += result['execution_status'] == 'failed'
        counts['observed_model_answer_replaced'] += sum(v['raw_content'] is not None for v in attempts[:-1]) > 0
        counts['existing_v2_score_correct'] += score['score']
        proof.append(dict(sample_id=sid, doc_id=item['doc_id'], question=item['question'],
                          QA_attempt_count=len(attempts), extra_attempts=len(attempts)-1,
                          all_QA_request_bytes_identical=True, attempts=attempts,
                          client_HTTP_execution_recovered=saved_http, valid_terminal_recovered_v2=saved_terminal,
                          observed_earlier_model_answer_replaced=False,
                          actual_used_raw_source=last['response_path'] if received else None,
                          actual_used_raw_matches_trace=bool(received),
                          final_raw_content=final_raw, original_v2_execution_status=result['execution_status'],
                          original_v2_final_extraction=result['final_extraction'], original_v2_score=score['score'],
                          original_score_source=score.get('judgment_source'),
                          original_trace_path=item['original_trace_path'], original_trace_sha256=item['original_trace_sha256']))
    assert len(proof) == 32 and counts['extra_attempts'] == 46
    assert len(starts) == 1091 and sum(map(len, starts.values())) == 1137
    source = Path('/home/yzx/doct/artifacts/DocMemo/modules/document_qa.py')
    assert 'for attempt in range(3):' in source.read_text()
    result = dict(passed=True, version='T029_old_DocMemo_QA_retry_infrastructure_audit_v1',
                  created_utc=datetime.now(timezone.utc).isoformat(), new_API_calls=0, new_judge_calls=0,
                  old_results_and_scores_modified=False, old_logical_cases=1091, old_physical_QA_attempts=1137,
                  old_QA_attempt_distribution=dict(Counter(map(len, starts.values()))), retry_case_statistics=dict(counts),
                  old_original_manual_QA_max_attempts=3, new_T029_common_QA_max_attempts=1,
                  first_attempt_failures_are_client_observed=True,
                  timeout_server_outcome='Unknown: no response was delivered/stored; hidden server work cannot be inferred',
                  answer_replacement_conclusion='No delivered earlier model answer was replaced: every retry followed a client ReadTimeout with no stored response, and requests were byte-identical',
                  interpretation='Separate infrastructure/retry budget from N/O/Q method effects. The old retry path delivered 20 responses, of which 11 yielded valid v2 terminals and 3 were correct by the unchanged existing judge; 12 cases exhausted timeouts and 9 delivered responses still lacked valid terminals. This is an observed historical execution attribution, not a counterfactual correctness estimate for unobserved first-attempt outputs.',
                  source_bindings={str(p):sha(p) for p in [Path(__file__),inventory_path,ledger_path,result_path,score_path,source]},
                  cases=proof)
    target=OUT/'docmemo_retry_audit.json';temporary=target.with_suffix('.tmp')
    temporary.write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n');temporary.replace(target)
    print(json.dumps({k:v for k,v in result.items() if k not in {'cases','source_bindings'}},ensure_ascii=False))


if __name__ == '__main__':
    main()
