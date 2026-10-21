"""Terminal-only parsing, including the observed T019 delimiter mismatch.

Prompted scratchpad and method query-update messages remain method internals.
Only complete terminal blocks outside analysis can become evaluated answers.
"""
import re
import json


def outside_analysis(raw):
    raw = raw or ""
    repaired = False
    if raw.lstrip().startswith('<scratchpad>') and '<think>' not in raw and '</think>' in raw:
        head, tail = raw.rsplit('</think>', 1)
        if head.rfind('<scratchpad>') > head.rfind('</scratchpad>'):
            raw = head + '</scratchpad>' + tail
            repaired = True
    for tag in ('think', 'scratchpad'):
        raw = re.sub(fr'<{tag}>.*?</{tag}>', '', raw, flags=re.S | re.I)
        raw = re.sub(fr'<{tag}>.*$', '', raw, flags=re.S | re.I)
    return raw, repaired


def extract_final(raw):
    # Parse structured finals before touching their analysis strings. An XML
    # example quoted inside a JSON analysis is not a terminal answer.
    def structured(text):
        candidate = re.sub(r'^```(?:json)?\s*|\s*```$', '', (text or '').strip(), flags=re.I)
        try:
            value = json.loads(candidate)
        except ValueError:
            return None
        if not isinstance(value, dict):
            return None
        for field in ('prediction', 'final_answer'):
            answer = value.get(field)
            if isinstance(answer, (str, int, float)) and not isinstance(answer, bool) and str(answer).strip():
                return dict(answer=str(answer).strip(), status='success', response_type='json_' + field,
                            delimiter_repair=False)
        return dict(answer='', status='missing_terminal', response_type='missing_terminal', delimiter_repair=False)

    result = structured(raw)
    if result is not None:
        return result
    clean, repaired = outside_analysis(raw)
    result = structured(clean)
    if result is not None:
        result['delimiter_repair'] = repaired
        return result
    if clean.strip().startswith(('{', '```')):
        return dict(answer='', status='missing_terminal', response_type='malformed_json', delimiter_repair=repaired)
    matches = [m for m in re.finditer(r'<(answer|not_answerable)>(.*?)</\1>', clean,
                                     re.S | re.I) if m.group(2).strip()]
    if not matches:
        return dict(answer='', status='missing_terminal', response_type='missing_terminal',
                    delimiter_repair=repaired)
    match = matches[-1]
    return dict(answer=match.group(2).strip(), status='success',
                response_type=match.group(1).lower(), delimiter_repair=repaired)


def postprocess_answer(raw):
    parsed = extract_final(raw)
    if parsed['status'] == 'success':
        return parsed['answer'], parsed['response_type']
    clean, _ = outside_analysis(raw)
    # A query is navigation, never an answer; retain the method's tuple contract.
    for tag in ('visual_query', 'query_update'):
        matches = list(re.finditer(fr'<{tag}>(.*?)</{tag}>', clean, re.S | re.I))
        if matches and matches[-1].group(1).strip():
            text = matches[-1].group(1).strip()
            if tag == 'query_update':
                notes = list(re.finditer(r'<notes>(.*?)</notes>', clean, re.S | re.I))
                return (text, notes[-1].group(1).strip() if notes else ''), tag
            return text, tag
    return '', 'missing_terminal'


def contract_checks():
    cases = [
        ('analysis_tag', '<scratchpad><answer>draft</answer></scratchpad><answer>final</answer>', 'final'),
        ('native_tag', '<think><answer>draft</answer></think><answer>final</answer>', 'final'),
        ('mismatched_close', '<scratchpad>draft</think><answer>final</answer>', 'final'),
        ('truncated', '<answer>final', ''),
        ('analysis_only', '<scratchpad><answer>draft</answer>', ''),
        ('query_only', '<query_update>next</query_update><notes>N</notes>', ''),
        ('NA', '<not_answerable>Not answerable</not_answerable>', 'Not answerable'),
        ('doclens_json', '{"analysis":"draft", "prediction":"final"}', 'final'),
        ('doclens_no_prediction', '{"analysis":"draft"}', ''),
        ('doclens_analysis_xml', '{"analysis":"draft <answer>wrong</answer>","prediction":"right"}', 'right'),
        ('doclens_analysis_only_xml', '{"analysis":"draft <answer>wrong</answer>"}', ''),
    ]
    rows = []
    for name, raw, expected in cases:
        result = extract_final(raw)
        assert result['answer'] == expected, (name, result)
        rows.append(dict(name=name, raw=raw, **result))
    assert postprocess_answer('<query_update>next</query_update><notes>N</notes>') == (('next', 'N'), 'query_update')
    return rows
