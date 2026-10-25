"""CPU-only proposals for real-PDF evidence swaps; proposals are never labels.

Answers enter this offline mining tool only. Its outputs contain private labels
and must not be used as natural-QA inference inputs. Real mining requires an
external freeze binding the cohort, labels, rules and this source file.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import re
import os
import tempfile
import unicodedata


RULES = {
    'version': 't039_cpu_swap_proposals_v1',
    'max_cases': 80,
    'minimum_cases': 40,
    'minimum_pdfs': 40,
    'max_candidates_per_case': 4,
    'bm25': {'k1': 1.5, 'b': .75, 'idf': 'log(1+(N-df+.5)/(df+.5))'},
    'tokenizer': 'NFKC_casefold_unicode_word_tokens_v1_no_stemming',
    'answer_matching': 'NFKC_casefold_whitespace_literal_with_token_numeric_boundaries',
    'slots': ['same_answer_all_subject_year_present',
              'same_answer_missing_subject_year',
              'answer_absent_all_subject_year_present_other_number',
              'highest_remaining_bm25'],
    'tie_break': 'bm25_desc_then_physical_page_ascending',
    'fallback': 'remaining_nonannotated_pages_by_bm25_to_four',
    'certification_status': 'unknown',
    'unannotated_is_negative': False,
    'answer_literals_are_offline_proposals_only': True,
    'entity_presence_rule': 'entity_all_content_tokens_anywhere_on_page',
    'year_presence_rule': 'normalized_complete_year_literal',
    'invalid_reference_policy': 'retain_full_source_and_lexical_diagnostics_zero_candidates_unknown_case',
    'answer_component_rule': 'one_numeric_prefix_optional_currency_then_unit_suffix_at_most48chars',
    'alternative_number_limit': 32,
    'year_like_numbers_excluded_from_alternatives': [1800, 2199],
}
STOPWORDS = frozenset(('a an and are as at be been by did do does for from had has have '
                      'how i in into is it its of on or than that the their there these '
                      'this those to was were what when where which who why with would').split())
RULES['stopwords'] = sorted(STOPWORDS)
NUMBER = re.compile(r'(?<![\w.+\-−])[-+−]?\d+(?:,\d{3})*(?:\.\d+)?(?:[eE][-+−]?\d+)?%?(?!\w|[.,]\d)')
YEAR = re.compile(r'(?<!\d)(?:18|19|20|21)\d{2}(?!\d)')
YEAR_VALUES = frozenset(str(year) for year in range(1800, 2200))


def encoded(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(',', ':'),
                      allow_nan=False).encode()


def digest(value):
    return hashlib.sha256(encoded(value)).hexdigest()


def sha(path):
    hasher = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            hasher.update(block)
    return hasher.hexdigest()


def rows(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    body = encoded(value) + b'\n'
    if path.exists():
        if path.read_bytes() != body:
            raise ValueError('Existing frozen mining artifact differs; never overwrite it')
        return
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=path.name + '.', delete=False) as stream:
        temporary = Path(stream.name)
        stream.write(body)
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)


def normalize(text):
    return ' '.join(unicodedata.normalize('NFKC', text).casefold().split())


def tokens(text):
    return re.findall(r'\w+(?:[.,]\d+)*', normalize(text), flags=re.UNICODE)


def _positive_bbox(box):
    return (isinstance(box, (list, tuple)) and len(box) == 4
            and all(type(v) in (int, float) and math.isfinite(v) for v in box)
            and box[0] < box[2] and box[1] < box[3])


def extract_pdf(path, expected_sha256):
    """Retain every native text span and its original one-based physical page."""
    import pymupdf
    if sha(path) != expected_sha256:
        raise ValueError('PDF differs from frozen cohort')
    pages = []
    with pymupdf.open(path) as document:
        for page_number, page in enumerate(document, 1):
            spans, lines = [], []
            for block_index, block in enumerate(page.get_text('dict', sort=True)['blocks']):
                if block.get('type') != 0:
                    continue
                for line_index, line in enumerate(block.get('lines', [])):
                    line_spans = []
                    for span_index, source in enumerate(line.get('spans', [])):
                        text = source.get('text', '')
                        if not isinstance(text, str):
                            raise ValueError('Unexpected native PDF span text')
                        box = list(source.get('bbox', []))
                        valid = bool(text.strip()) and _positive_bbox(box)
                        span = dict(span_id=f'p{page_number}:b{block_index}:l{line_index}:s{span_index}',
                                    page_1based=page_number, block_index=block_index,
                                    line_index=line_index, span_index=span_index, text=text,
                                    bbox=box if valid else None, source_valid=valid)
                        spans.append(span)
                        line_spans.append(span['span_id'])
                    lines.append(line_spans)
            by_id = {span['span_id']: span for span in spans}
            text = '\n'.join(''.join(by_id[key]['text'] for key in line) for line in lines)
            pages.append(dict(page_1based=page_number, width=page.rect.width,
                              height=page.rect.height, text=text, spans=spans, lines=lines,
                              native_text_status='available' if any(s['source_valid'] for s in spans)
                              else 'unknown_no_valid_native_text'))
    if sha(path) != expected_sha256:
        raise ValueError('PDF changed during native extraction')
    return dict(pdf_path=str(Path(path).resolve()), pdf_sha256=expected_sha256, pages=pages,
                extraction='PyMuPDF_native_spans_no_OCR_no_model')


def searchable(page):
    """Normalized search text with a provenance span ID for every character."""
    by_id = {span['span_id']: span for span in page['spans']}
    chars, provenance = [], []
    for line in page['lines']:
        for key in line:
            for char in unicodedata.normalize('NFKC', by_id[key]['text']).casefold():
                if char.isspace():
                    if chars and chars[-1] != ' ':
                        chars.append(' '); provenance.append(key)
                else:
                    chars.append(char); provenance.append(key)
        if chars and chars[-1] != ' ':
            chars.append(' '); provenance.append(None)
    if chars and chars[-1] == ' ':
        chars.pop(); provenance.pop()
    return ''.join(chars), provenance


def _boundary(text, start, end, literal):
    if start and literal[0].isalnum() and (text[start - 1].isalnum() or text[start - 1] == '_'):
        return False
    if end < len(text) and literal[-1].isalnum() and (text[end].isalnum() or text[end] == '_'):
        return False
    # A numeric answer 10 must not match 110, -10, 10.5 or 1,010.
    if literal[0].isdigit() and start:
        previous = text[start - 1]
        if previous in '+-−' or (previous in '.,' and start > 1 and text[start - 2].isdigit()):
            return False
    if literal[-1].isdigit() and end + 1 < len(text) and text[end] in '.,' and text[end + 1].isdigit():
        return False
    return True


def literal_hits(page, literal, index=None):
    literal = normalize(literal)
    if not literal:
        return []
    text, provenance = index if index is not None else searchable(page)
    by_id = {span['span_id']: span for span in page['spans']}
    result, position = [], 0
    while True:
        start = text.find(literal, position)
        if start < 0:
            break
        end = start + len(literal)
        position = start + 1
        if not _boundary(text, start, end, literal):
            continue
        ids = list(dict.fromkeys(key for key in provenance[start:end] if key is not None))
        anchors = [by_id[key] for key in ids]
        result.append(dict(literal=literal, page_1based=page['page_1based'],
                           normalized_start=start, normalized_end=end, span_ids=ids,
                           spans=[dict(span_id=s['span_id'], text=s['text'], bbox=s['bbox'],
                                       source_valid=s['source_valid']) for s in anchors],
                           source_valid=bool(anchors) and all(s['source_valid'] for s in anchors)))
    return result


def answer_literals(answer):
    """Never stringify objects/lists; preserve native answer and component paths."""
    result = []
    def visit(value, path, component):
        if isinstance(value, str):
            value = value.strip()
            if value and len(value) <= 128:
                result.append(dict(text=value, answer_path=path, component_only=component,
                                   kind='native_string'))
            normalized = normalize(value)
            matches = list(NUMBER.finditer(normalized))
            if len(matches) == 1:
                match = matches[0]
                prefix, suffix = normalized[:match.start()].strip(), normalized[match.end():].strip()
                simple_unit = (prefix in ('', '$', '€', '£', '¥') and len(suffix) <= 48
                               and not any(char.isdigit() for char in suffix)
                               and re.fullmatch(r'[\w%‰°/ .()\-]*', suffix) is not None)
                numeric_component = match.group().removesuffix('%')
                if simple_unit and numeric_component != normalized:
                    result.append(dict(text=numeric_component, answer_path=path, component_only=True,
                                       kind='numeric_component_of_native_string'))
        elif type(value) in (int, float) and (type(value) is int or math.isfinite(value)):
            result.append(dict(text=json.dumps(value, allow_nan=False), answer_path=path,
                               component_only=component, kind='native_numeric_surface'))
        elif isinstance(value, list):
            for i, item in enumerate(value):
                if isinstance(item, str):
                    visit(item, path + '/' + str(i), True)
    visit(answer, '', False)
    return result


def conditions(case):
    raw = case.get('eligibility', {}).get('explicit_conditions', [])
    if not isinstance(raw, list) or not raw:
        raise ValueError('Frozen eligibility must include nonempty explicit question conditions')
    result = []
    for i, condition in enumerate(raw):
        if (not isinstance(condition, dict) or condition.get('type') not in ('entity', 'year', 'metric', 'scope')
                or not isinstance(condition.get('text'), str) or not condition['text'].strip()):
            raise ValueError('Conditions must be typed literal spans from the frozen question')
        text = condition['text']
        if text not in case['question']:
            raise ValueError('A frozen question condition is not a literal question substring')
        offset = condition.get('offset')
        if 'start' in condition or 'end' in condition:
            offset = [condition.get('start'), condition.get('end')]
        if offset is not None and (not isinstance(offset, list) or len(offset) != 2
                                  or any(type(value) is not int for value in offset)
                                  or not 0 <= offset[0] < offset[1] <= len(case['question'])
                                  or case['question'][offset[0]:offset[1]] != text):
            raise ValueError('Question condition character offsets differ')
        result.append(dict(condition_id=f'c{i}', type=condition['type'], text=text))
    return result


def bm25_scores(pages, query):
    documents = [Counter(tokens(page['text'])) for page in pages]
    lengths = [sum(document.values()) for document in documents]
    n = len(documents)
    average = sum(lengths) / n if n else 0
    query_terms = sorted(set(tokens(query)) - STOPWORDS)
    frequencies = {term: sum(term in document for document in documents) for term in query_terms}
    scores = []
    for document, length in zip(documents, lengths):
        score = 0.
        for term in query_terms:
            count = document[term]
            if not count:
                continue
            df = frequencies[term]
            inverse = math.log(1 + (n - df + .5) / (df + .5))
            denominator = count + 1.5 * (1 - .75 + .75 * length / average)
            score += inverse * count * 2.5 / denominator
        scores.append(score)
    return dict(zip((page['page_1based'] for page in pages), scores))


def _numeric_hits(page, query_years, literals, index):
    text = index[0]
    excluded = {normalize(item['text']) for item in literals} | query_years
    hits = []
    for surface in dict.fromkeys(match.group() for match in NUMBER.finditer(text)):
        if surface not in excluded and surface not in YEAR_VALUES:
            hits.extend(literal_hits(page, surface, index))
        if len(hits) >= 32:
            break
    # This is a proposal clue, never an asserted answer value.
    return hits[:32]


def condition_profile(page, condition, index=None, page_tokens=None):
    """The strong lexical rule does not require an entity's word order/layout."""
    index = searchable(page) if index is None else index
    page_tokens = set(tokens(page['text'])) if page_tokens is None else page_tokens
    exact_hits = literal_hits(page, condition['text'], index)
    content = sorted(set(tokens(condition['text'])) - STOPWORDS)
    coverage = [dict(token=term, present=term in page_tokens) for term in content]
    native_available = page['native_text_status'] == 'available'
    entity = condition['type'] == 'entity'
    evaluable = native_available and (bool(content) if entity else bool(normalize(condition['text'])))
    present = evaluable and (all(item['present'] for item in coverage) if entity else bool(exact_hits))
    return dict(condition, present=present, rule_evaluable=evaluable,
        presence_rule=RULES['entity_presence_rule'] if entity else 'normalized_complete_literal',
        exact_phrase_present=bool(exact_hits), exact_phrase_hits=exact_hits,
        content_token_presence=coverage,
        all_content_tokens_present=bool(content) and all(item['present'] for item in coverage),
        hits=([hit for term in content for hit in literal_hits(page, term, index)] if entity else exact_hits))


def reference_profile(native_pages, total_pages):
    """Validate annotations without repairing them or asserting sufficient support.

    The valid subset is only a list of physical pages that may safely be rendered.
    It does not become a replacement positive reference set when any entry fails.
    """
    reasons = []
    if not isinstance(native_pages, list):
        reasons.append('reference_not_a_list_or_missing')
        valid_subset = []
    else:
        if not native_pages:
            reasons.append('empty_reference_list')
        if any(type(page) is not int for page in native_pages):
            reasons.append('noninteger_reference_page')
        if any(type(page) is int and not 1 <= page <= total_pages for page in native_pages):
            reasons.append('reference_page_out_of_bounds')
        integers = [page for page in native_pages if type(page) is int]
        if len(set(integers)) != len(integers):
            reasons.append('duplicate_reference_page')
        valid_subset = sorted({page for page in integers if 1 <= page <= total_pages})
    valid = not reasons
    return dict(valid=valid,
        status='valid_indices_not_semantically_certified' if valid else 'unknown_invalid_or_missing_reference',
        reasons=reasons, valid_render_page_ids=valid_subset,
        reference_page_ids=valid_subset if valid else [])


def mine_case(case, label, source):
    if any(case[key] != label[key] for key in ('sample_id', 'question_sha256', 'pdf_sha256')):
        raise ValueError('Public cohort/label identity mismatch')
    if digest(case['question']) != case['question_sha256']:
        raise ValueError('Frozen question hash mismatch')
    if label.get('answer_sha256') is not None and digest(label['answer']) != label['answer_sha256']:
        raise ValueError('Native official answer hash differs')
    if source['pdf_sha256'] != case['pdf_sha256']:
        raise ValueError('Source PDF identity differs')
    pages = source['pages']
    if len(pages) != case['total_pages']:
        raise ValueError('Frozen physical page count differs')
    native_reference = label.get('evidence_pages_1based')
    reference_validation = reference_profile(native_reference, len(pages))
    reference = reference_validation['reference_page_ids']
    render_reference = reference_validation['valid_render_page_ids']
    constraints, literals = conditions(case), answer_literals(label['answer'])
    scores = bm25_scores(pages, case['question'])
    query_years = set(YEAR.findall(normalize(case['question'])))
    proposals, all_features = [], []
    for page in pages:
        index = searchable(page)
        page_tokens = set(tokens(page['text']))
        presence = [condition_profile(page, condition, index, page_tokens) for condition in constraints]
        subject_year = [entry for entry in presence if entry['type'] in ('entity', 'year')]
        rule_evaluable = bool(subject_year) and all(entry['rule_evaluable'] for entry in subject_year)
        all_subject_year = rule_evaluable and all(entry['present'] for entry in subject_year)
        all_conditions = bool(presence) and all(entry['present'] for entry in presence)
        hits = [dict(hit, answer_path=item['answer_path'], component_only=item['component_only'],
                     answer_literal_kind=item['kind']) for item in literals
                for hit in literal_hits(page, item['text'], index)]
        other_numbers = _numeric_hits(page, query_years, literals, index)
        same = bool(hits)
        slots = ([0] if same and all_subject_year else [1] if same else [])
        if not same and all_subject_year and other_numbers:
            slots.append(2)
        all_features.append(dict(page_1based=page['page_1based'], bm25=scores[page['page_1based']],
            annotated_evidence_page=page['page_1based'] in render_reference,
            annotated_reference_usable=reference_validation['valid'],
            native_text_status=page['native_text_status'],
            answer_literal_present=same,
            complete_answer_literal_present=any(not hit['component_only'] for hit in hits),
            component_answer_literal_present=any(hit['component_only'] for hit in hits),
            all_subject_year_present=all_subject_year, all_conditions_present=all_conditions,
            subject_year_presence_rule_evaluable=rule_evaluable,
            subject_year_presence_rule_pass=all_subject_year,
            condition_presence=presence, proposal_slot_eligibility=list(slots)))
        if not reference_validation['valid'] or page['page_1based'] in reference:
            continue
        tags = []
        if same:
            tags.append('same_answer_different_applicability_candidate')
        if same and all_subject_year:
            tags.extend(['all_subject_year_literals_present_relation_unresolved',
                         'natural_equivalent_support_candidate'])
        if 2 in slots:
            tags.append('different_answer_same_conditions_candidate')
        proposals.append(dict(candidate_id='t039-' + digest(dict(sample_id=case['sample_id'],
                              pdf_sha256=case['pdf_sha256'], page_1based=page['page_1based']))[:24],
                              sample_id=case['sample_id'], pdf_path=source['pdf_path'],
                              pdf_sha256=case['pdf_sha256'], reference_page_ids=sorted(reference),
                              candidate_page_id=page['page_1based'], proposal_tags=tags,
                              certification_status='unknown', candidate_is_negative=None,
                              lexical=dict(bm25=scores[page['page_1based']], answer_literal_hits=hits,
                                  condition_presence=presence, all_subject_year_present=all_subject_year,
                                  all_conditions_present=all_conditions,
                                  subject_year_presence_rule_evaluable=rule_evaluable,
                                  subject_year_presence_rule_pass=all_subject_year,
                                  subject_year_presence_count=sum(entry['present'] for entry in subject_year),
                                  subject_year_condition_count=len(subject_year), other_numeric_hits=other_numbers),
                              native_text_status=page['native_text_status'], _slots=slots))
    ranked = sorted(proposals, key=lambda p: (-p['lexical']['bm25'], p['candidate_page_id']))
    selected = []
    for slot in range(3):
        available = [p for p in ranked if slot in p['_slots'] and p not in selected]
        if available:
            item = available[0]
            selected.append(item)
            item['selection_slot'] = RULES['slots'][slot]
    for item in ranked:
        if len(selected) >= 4:
            break
        if item not in selected:
            selected.append(item)
            item['selection_slot'] = RULES['slots'][3]
    for rank, item in enumerate(selected, 1):
        item.pop('_slots')
        item['candidate_rank'] = rank
        keys = ('bm25', 'native_text_status', 'condition_presence', 'all_subject_year_present',
                'subject_year_presence_rule_evaluable', 'subject_year_presence_rule_pass')
        item['reference_lexical'] = {str(p['page_1based']): {key: p[key] for key in keys}
                                    for p in all_features if p['page_1based'] in reference}
        item['candidate_sha256'] = digest(item)
    return dict(sample_id=case['sample_id'], question_sha256=case['question_sha256'],
                pdf_sha256=case['pdf_sha256'], reference_page_ids=sorted(reference),
                reference_annotation_native=native_reference, reference_validation=reference_validation,
                reference_render_page_ids=render_reference,
                mining_status='mined_unknown_candidates' if reference_validation['valid']
                    else 'unknown_invalid_or_missing_reference',
                reference_certification_status='unknown_until_full_source_review' if reference_validation['valid']
                    else 'unknown_invalid_or_missing_reference',
                native_answer=label['answer'], answer_literals=literals,
                answer_literal_status='available' if literals else 'unknown_unsupported_native_answer',
                nonannotated_pages=len(proposals) if reference_validation['valid'] else None,
                total_physical_pages=len(pages), candidates=selected,
                lexical_page_ranking=sorted(all_features, key=lambda p: (-p['bm25'], p['page_1based'])))


def load_inputs(cohort_path, labels_path):
    cohort, labels = rows(cohort_path), rows(labels_path)
    if not 40 <= len(cohort) <= 80 or len({case['sample_id'] for case in cohort}) != len(cohort):
        raise ValueError('Frozen cohort must contain40to80 unique questions')
    if len({case['pdf_sha256'] for case in cohort}) < 40:
        raise ValueError('Frozen cohort requires at least40 physical PDFs')
    if max(Counter(case['pdf_sha256'] for case in cohort).values()) > 2:
        raise ValueError('Frozen cohort permits at most2 questions per physical PDF')
    by_id = {label['sample_id']: label for label in labels}
    if len(by_id) != len(labels) or set(by_id) != {case['sample_id'] for case in cohort}:
        raise ValueError('Private labels must join exactly the frozen question identities')
    for case in cohort:
        label = by_id[case['sample_id']]
        if (any(case[key] != label[key] for key in ('sample_id', 'question_sha256', 'pdf_sha256'))
                or digest(case['question']) != case['question_sha256']):
            raise ValueError('Public cohort/label question or PDF identity mismatch')
        if label.get('answer_sha256') is not None and digest(label['answer']) != label['answer_sha256']:
            raise ValueError('Native official answer hash differs')
        conditions(case)
    return cohort, by_id


def execute(args):
    frozen = json.loads(Path(args.freeze).read_text())
    if (frozen.get('cohort_sha256') != sha(args.cohort)
            or frozen.get('labels_sha256') != sha(args.labels)
            or frozen.get('rules_sha256') != digest(RULES)
            or frozen.get('mine_source_sha256') != sha(__file__)):
        raise ValueError('Mining requires an external freeze of exact cohort, labels, rules and source')
    cohort, labels = load_inputs(args.cohort, args.labels)
    if args.mode == 'check':
        return dict(status='READY', questions=len(cohort), pdfs=len({c['pdf_sha256'] for c in cohort}),
                    max_candidates=4, model_calls=0, gpu_calls=0, rules_sha256=digest(RULES))
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    results, extracted, flat_candidates = [], {}, []
    for case in cohort:  # Preserve every frozen cohort row, including unproductive cases.
        pdf_hash = case['pdf_sha256']
        if pdf_hash not in extracted:
            source = extract_pdf(case['pdf_path'], pdf_hash)
            source_path = output / 'source' / (pdf_hash + '.json')
            if source_path.exists() and json.loads(source_path.read_text()) != source:
                raise ValueError('Existing native source extraction differs; never replace it')
            save(source_path, source)
            extracted[pdf_hash] = (source, source_path, sha(source_path))
        source, source_path, source_hash = extracted[pdf_hash]
        result = mine_case(case, labels[case['sample_id']], source)
        result['source_index_path'], result['source_index_sha256'] = str(source_path.resolve()), source_hash
        for candidate in result['candidates']:
            candidate.pop('candidate_sha256')
            candidate['source_index_path'] = str(source_path.resolve())
            candidate['source_index_sha256'] = source_hash
            candidate['candidate_sha256'] = digest(candidate)
            flat_candidates.append(candidate)
        target = output / 'cases' / (digest(case['sample_id']) + '.json')
        if target.exists() and json.loads(target.read_text()) != result:
            raise ValueError('Existing mining result differs; no outcome-directed remine')
        save(target, result)
        results.append(dict(sample_id=case['sample_id'], pdf_sha256=pdf_hash,
                            path=str(target.resolve()), sha256=sha(target),
                            candidates=len(result['candidates']), mining_status=result['mining_status']))
    candidate_path = output / 'candidates.jsonl'
    candidate_bytes = b''.join(encoded(candidate) + b'\n' for candidate in flat_candidates)
    if candidate_path.exists() and candidate_path.read_bytes() != candidate_bytes:
        raise ValueError('Existing fixed candidates differ; never remine based on review outcomes')
    if not candidate_path.exists():
        with tempfile.NamedTemporaryFile(dir=output, prefix='candidates.', delete=False) as stream:
            temporary = Path(stream.name)
            stream.write(candidate_bytes)
            stream.flush()
            os.fsync(stream.fileno())
        temporary.replace(candidate_path)
    receipt = dict(status='MINED_PROPOSALS_NOT_LABELS', questions=len(results), pdfs=len(extracted),
                   candidates=sum(r['candidates'] for r in results), cases=results,
                   candidates_path=str(candidate_path.resolve()), candidates_sha256=sha(candidate_path),
                   rules=RULES, rules_sha256=digest(RULES), cohort_sha256=sha(args.cohort),
                   labels_sha256=sha(args.labels), model_calls=0, gpu_calls=0,
                   unknown_cases=sum(result['mining_status'] == 'unknown_invalid_or_missing_reference'
                                     for result in results),
                   certified_positive_pairs=0, certified_negative_pairs=0)
    save(output / 'mining_index.json', receipt)
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('check', 'run'))
    parser.add_argument('--cohort', type=Path, required=True)
    parser.add_argument('--labels', type=Path, required=True)
    parser.add_argument('--freeze', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(execute(args), ensure_ascii=False))


if __name__ == '__main__':
    main()
