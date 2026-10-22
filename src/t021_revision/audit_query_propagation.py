"""Check actual retrieval wire inputs, rather than the model's returned labels."""
from collections import Counter
import json
import re

from src.t021_revision.pilot import OUT, raw_json, verify
from src.t021_revision.reextract import ORIGINAL, read_rows, write_json


def audit():
    plan = verify()
    rows = {(method, row['sample_id']): row for method in ('sd','sdp','docmemo')
            for row in read_rows(ORIGINAL / 'formal' / method / 'results.jsonl')}
    requests = {method: {event['request_id']: event for event in
                        read_rows(ORIGINAL / 'formal' / method / 'requests.jsonl')
                        if event['event'] == 'end'} for method in ('sd','sdp','docmemo')}
    cases = []
    for case in plan['cases']:
        if not case['purpose'].startswith('query'):
            continue
        source = rows[(case['method'], case['sample_id'])]
        retrieval = [requests[case['method']][request_id] for request_id in source['request_ids']
                     if requests[case['method']][request_id].get('status_code') == 200
                     and requests[case['method']][request_id].get('image_count') == 0]
        if len(retrieval) != 2:
            raise ValueError('Expected the two retained retrieval requests')
        wire = []
        for request in retrieval:
            payload = raw_json(request['request_path'], request['request_sha256'])
            texts = []
            for message in payload['messages']:
                content = message.get('content', '')
                texts += [content] if isinstance(content, str) else [part['text'] for part in content if part.get('type') == 'text']
            queries = re.findall(r'<user_query>(.*?)</user_query>', '\n'.join(texts), re.S)
            if not queries:
                raise ValueError('Retained retrieval has no explicit query field')
            wire.append(dict(request_id=request['request_id'], request_path=request['request_path'],
                             request_sha256=request['request_sha256'], question=queries[-1].strip()))
        question, update = case['input']['question'], case['continuation']['actual_query_update']
        if update.strip() == question.strip() and wire[-1]['question'].strip() == question.strip():
            category = 'update_equals_original_not_distinguishable'
        elif wire[-1]['question'].strip() == update.strip():
            category = 'confirmed_changed_query_in_actual_request'
        elif wire[-1]['question'].strip() == question.strip():
            category = 'confirmed_original_question_repeated'
        else:
            category = 'other_actual_question'
        cases.append(dict(case_id=case['case_id'], method=case['method'], sample_id=case['sample_id'],
            category=category, original_question=question, proposed_update=update,
            model_returned_question=case['continuation']['second_selection_question'],
            original_plan_boolean=case['continuation']['second_selection_used_updated_query'],
            payloads_identical=wire[0]['request_sha256'] == wire[1]['request_sha256'], requests=wire))
    result = dict(counts=dict(Counter(case['category'] for case in cases)), cases=cases,
        note='The frozen plan remains unchanged. Its returned-question equality flag alone does not establish actual changed-query propagation. Question comparisons ignore boundary whitespace only; physical payload hashes compare exact bytes.')
    write_json(OUT / 'query_propagation_audit.json', result)
    return result


if __name__ == '__main__':
    print(json.dumps(audit(), ensure_ascii=False, indent=2))
