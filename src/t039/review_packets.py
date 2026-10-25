"""Mechanically freeze original-page review packets without certifying sources.

All questions, official training labels, native text and images stay artifact-side.
Templates attest to nothing: viewed pages are empty, independence is unset, and
every source judgment is unknown until an independent reviewer supplies it.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import re

from src.t039 import audit, mine


ORDER_RULES = dict(version='t039_review_order_v1', seed=3901, dpi=150,
    pdf_order="sha256('3901|'+pdf_sha256)_ascending_then_pdf_sha256",
    within_pdf='selection_slot_index_then_candidate_id',
    across_pdfs='one_candidate_per_pdf_per_round_until_exhausted',
    slots=mine.RULES['slots'], include_all_candidates=True,
    missing_slot='reject', semantic_filtering=False)


def read(path):
    return json.loads(Path(path).read_text())


def write_rows_once(path, values):
    path = Path(path)
    body = b''.join(mine.encoded(value) + b'\n' for value in values)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if path.read_bytes() != body:
            raise ValueError('Existing frozen review rows differ; never reorder after review')
        return
    # Use the same atomic write-once primitive as JSON objects.
    import os
    import tempfile
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=path.name + '.', delete=False) as stream:
        temporary = Path(stream.name)
        stream.write(body); stream.flush(); os.fsync(stream.fileno())
    temporary.replace(path)


def canonical_focus(case):
    """Only join pre-frozen literal question spans; never infer source relations."""
    constraints = mine.conditions(case)
    mapping = dict(subject='entity', time='year', metric='metric', scope='scope')
    focus = {key: None for key in audit.RELATION_FIELDS}
    for field, kind in mapping.items():
        strings = list(dict.fromkeys(c['text'] for c in constraints if c['type'] == kind))
        if strings:
            focus[field] = ' || '.join(strings)
    # unit/polarity are not independently specified by the frozen condition schema.
    return focus


def review_order(candidates):
    groups = defaultdict(list)
    seen = set()
    for candidate in candidates:
        if candidate['candidate_id'] in seen:
            raise ValueError('Duplicate candidate identity in review order')
        seen.add(candidate['candidate_id'])
        if candidate['selection_slot'] not in ORDER_RULES['slots']:
            raise ValueError('Unknown pre-frozen mining slot')
        groups[candidate['pdf_sha256']].append(candidate)
    for values in groups.values():
        values.sort(key=lambda c: (ORDER_RULES['slots'].index(c['selection_slot']), c['candidate_id']))
    pdfs = sorted(groups, key=lambda key: (hashlib.sha256(('3901|' + key).encode()).hexdigest(), key))
    return [groups[key][i] for i in range(max((len(values) for values in groups.values()), default=0))
            for key in pdfs if i < len(groups[key])]


def load_mining(cohort, labels, mining_index_path):
    index = read(mining_index_path)
    if index.get('rules_sha256') != mine.digest(mine.RULES):
        raise ValueError('Mining rules differ from the frozen reviewed implementation')
    if index.get('questions') != len(cohort):
        raise ValueError('Mining index question count differs')
    entries = index['cases']
    by_id = {entry['sample_id']: entry for entry in entries}
    if len(by_id) != len(entries) or set(by_id) != {case['sample_id'] for case in cohort}:
        raise ValueError('Mining index must retain the entire frozen cohort')
    records, candidates, sources = {}, [], {}
    for case in cohort:
        sid = case['sample_id']
        entry = by_id[sid]
        if mine.sha(entry['path']) != entry['sha256']:
            raise ValueError('Frozen per-case mining output changed')
        result = read(entry['path'])
        reference = mine.reference_profile(labels[sid].get('evidence_pages_1based'), case['total_pages'])
        if (result['sample_id'] != sid or result['pdf_sha256'] != case['pdf_sha256']
                or result['question_sha256'] != case['question_sha256']
                or mine.digest(result['native_answer']) != mine.digest(labels[sid]['answer'])
                or result['reference_page_ids'] != reference['reference_page_ids']
                or result.get('reference_validation') != reference
                or mine.digest(result.get('reference_annotation_native'))
                    != mine.digest(labels[sid].get('evidence_pages_1based'))):
            raise ValueError('Mining record differs from cohort/private labels')
        if not reference['valid'] and result['candidates']:
            raise ValueError('An unresolved reference annotation cannot produce review candidates')
        source_path, source_hash = result['source_index_path'], result['source_index_sha256']
        if source_path not in sources:
            if mine.sha(source_path) != source_hash:
                raise ValueError('Native source index changed before review packets')
            sources[source_path] = (source_hash, read(source_path))
        known_hash, source = sources[source_path]
        if source_hash != known_hash:
            raise ValueError('Shared native source index has conflicting hash bindings')
        if (source['pdf_sha256'] != case['pdf_sha256'] or len(source['pages']) != case['total_pages']
                or [p['page_1based'] for p in source['pages']] != list(range(1, case['total_pages'] + 1))):
            raise ValueError('Native index PDF or physical-page mapping differs')
        for candidate in result['candidates']:
            if (candidate['sample_id'] != sid or candidate['candidate_sha256'] != audit.canonical_sha256(candidate)
                    or candidate['pdf_sha256'] != case['pdf_sha256']
                    or candidate['reference_page_ids'] != result['reference_page_ids']
                    or candidate['certification_status'] != 'unknown' or candidate['candidate_is_negative'] is not None
                    or candidate['source_index_path'] != source_path or candidate['source_index_sha256'] != source_hash):
                raise ValueError('Unknown candidate identity/source binding differs')
            candidates.append(candidate)
        records[sid] = (result, source)
    if (mine.sha(index['candidates_path']) != index['candidates_sha256']
            or mine.rows(index['candidates_path']) != candidates
            or len(candidates) != index['candidates']):
        raise ValueError('Flattened fixed candidates differ from original per-case outputs')
    return index, records, candidates


def render_original_pages(cohort, candidates, output, reference_pages_by_id=None):
    import pymupdf
    cases = {case['sample_id']: case for case in cohort}
    required, pdfs = defaultdict(set), {}
    for case in cohort:
        key = case['pdf_sha256']
        pdfs.setdefault(key, case)
        if reference_pages_by_id is not None:
            required[key].update(reference_pages_by_id[case['sample_id']])
    for candidate in candidates:
        case = cases[candidate['sample_id']]
        if candidate['pdf_sha256'] != case['pdf_sha256']:
            raise ValueError('Candidate PDF differs from the frozen cohort')
        required[case['pdf_sha256']].update(candidate['reference_page_ids'])
        required[case['pdf_sha256']].add(candidate['candidate_page_id'])
    catalog = {}
    for key in sorted(required):
        case = pdfs[key]
        if mine.sha(case['pdf_path']) != key:
            raise ValueError('Original PDF changed before rendering')
        with pymupdf.open(case['pdf_path']) as pdf:
            if len(pdf) != case['total_pages']:
                raise ValueError('Original PDF page count differs')
            for page in sorted(required[key]):
                if type(page) is not int or not 1 <= page <= len(pdf):
                    raise ValueError('Invalid original physical render page')
                pixmap = pdf[page - 1].get_pixmap(dpi=150, colorspace=pymupdf.csRGB, alpha=False)
                body = pixmap.tobytes('png')
                path = Path(output) / 'renders' / key / f'p{page:03d}.png'
                path.parent.mkdir(parents=True, exist_ok=True)
                if path.exists() and path.read_bytes() != body:
                    raise ValueError('Existing original-page render differs')
                if not path.exists():
                    import os
                    import tempfile
                    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=path.name + '.', delete=False) as stream:
                        temporary = Path(stream.name)
                        stream.write(body); stream.flush(); os.fsync(stream.fileno())
                    temporary.replace(path)
                catalog[key, page] = dict(page_id=page, pdf_sha256=key,
                    render_path=str(path.resolve()), render_sha256=mine.sha(path),
                    dpi=150, width_pixels=pixmap.width, height_pixels=pixmap.height,
                    render_recipe='PyMuPDF original physical page RGB alphaFalse; no edits or highlights')
        if mine.sha(case['pdf_path']) != key:
            raise ValueError('Original PDF changed during rendering')
    return catalog


def unknown_template(candidate, reviewer, path, expected_sha, focus):
    """An empty scaffold, not an assertion that pages or sources were reviewed."""
    template = audit.make_review_template(candidate_id=candidate['candidate_id'],
        candidate_sha256=candidate['candidate_sha256'], reviewer_id=reviewer, review_session_id=None,
        review_input_path=str(Path(path).resolve()), review_input_sha256=expected_sha, focus_relation=focus)
    template['notes'] = 'UNREVIEWED; replace only after independent full-source inspection.'
    return template


def build_packets(cohort, labels, mining_index_path, output, reviewers):
    if len(reviewers) != 2 or len(set(reviewers)) != 2 or any(re.fullmatch(r'[A-Za-z0-9_-]+', r) is None for r in reviewers):
        raise ValueError('Exactly two distinct safe independent reviewer IDs required')
    index, records, candidates = load_mining(cohort, labels, mining_index_path)
    output = Path(output)
    catalog = render_original_pages(cohort, candidates, output,
        {sid: result['reference_render_page_ids'] for sid, (result, source) in records.items()})
    case_paths, audit_cohort = {}, []
    for case in cohort:
        sid = case['sample_id']
        result, source = records[sid]
        focus = canonical_focus(case)
        label = labels[sid]
        case_packet = dict(kind='unreviewed_real_source_case', question=case['question'],
            question_only_cohort_record=case, official_training_label=label,
            canonical_focus_relation=focus,
            focus_is_question_target_not_source_certification=True,
            source_index_path=result['source_index_path'], source_index_sha256=result['source_index_sha256'],
            all_native_pages=[dict(page_1based=p['page_1based'], text=p['text'],
                native_text_status=p['native_text_status'], source_index_path=result['source_index_path'],
                source_spans_key=f"pages[{p['page_1based']-1}].spans") for p in source['pages']],
            reference_page_ids=result['reference_page_ids'],
            reference_annotation_native=result['reference_annotation_native'],
            reference_validation=result['reference_validation'],
            reference_render_page_ids=result['reference_render_page_ids'], mining_status=result['mining_status'],
            available_original_pages=[value for (key, page), value in sorted(catalog.items())
                                      if key == case['pdf_sha256']],
            unknown_candidates=result['candidates'])
        path = output / 'cases' / (mine.digest(sid) + '.json')
        mine.save(path, case_packet)
        case_paths[sid] = path
        audit_cohort.append(dict(sample_id=sid, doc_id=case['doc_id'], pdf_path=case['pdf_path'],
            pdf_sha256=case['pdf_sha256'], total_pages=case['total_pages'],
            question_sha256=case['question_sha256'], answer_sha256=mine.digest(label['answer']),
            canonical_focus_relation=focus))
    ordered = review_order(candidates)
    manifest, templates = [], {reviewer: [] for reviewer in reviewers}
    for position, candidate in enumerate(ordered, 1):
        sid, key = candidate['sample_id'], candidate['pdf_sha256']
        case = next(case for case in cohort if case['sample_id'] == sid)
        page_ids = sorted(set(candidate['reference_page_ids']) | {candidate['candidate_page_id']})
        focus = canonical_focus(case)
        packet = dict(kind='unreviewed_real_source_pair', review_position=position,
            question=case['question'], official_training_label=labels[sid],
            candidate=candidate, canonical_focus_relation=focus,
            focus_is_question_target_not_source_certification=True,
            case_packet_path=str(case_paths[sid].resolve()), case_packet_sha256=mine.sha(case_paths[sid]),
            source_index_path=candidate['source_index_path'], source_index_sha256=candidate['source_index_sha256'],
            available_original_pages=[catalog[key, page] for page in page_ids],
            instruction='Inspect all original reference/candidate pages and any required shared context. '
                'Official annotation, answer occurrence and lexical scores are not source judgments. '
                'Do not read another reviewer conclusion before submitting your own.')
        path = output / 'pairs' / (candidate['candidate_id'] + '.json')
        mine.save(path, packet)
        packet_hash = mine.sha(path)
        manifest.append(dict(candidate_id=candidate['candidate_id'], candidate_sha256=candidate['candidate_sha256'],
            sample_id=sid, pdf_sha256=key, review_position=position,
            review_input_path=str(path.resolve()), review_input_sha256=packet_hash,
            case_packet_path=str(case_paths[sid].resolve()), case_packet_sha256=mine.sha(case_paths[sid])))
        for reviewer in reviewers:
            templates[reviewer].append(unknown_template(candidate, reviewer, path, packet_hash, focus))
    manifest_path = output / 'packet_manifest.jsonl'
    write_rows_once(manifest_path, manifest)
    write_rows_once(output/'cohort_for_audit.jsonl', audit_cohort)
    for reviewer, template in templates.items():
        write_rows_once(output/'templates'/f'{reviewer}.jsonl', template)
    receipt = dict(status='PACKETS_READY_ALL_SOURCE_RELATIONS_UNKNOWN',
        case_count=len(cohort), candidate_count=len(candidates), rendered_pages=len(catalog),
        unknown_cases=sum(result['mining_status'] == 'unknown_invalid_or_missing_reference'
                          for result, source in records.values()),
        reviewers=reviewers, order_rules=ORDER_RULES, order_rules_sha256=mine.digest(ORDER_RULES),
        review_order_candidate_ids=[c['candidate_id'] for c in ordered],
        packet_manifest_path=str(manifest_path.resolve()), packet_manifest_sha256=mine.sha(manifest_path),
        cohort_for_audit_path=str((output/'cohort_for_audit.jsonl').resolve()),
        cohort_for_audit_sha256=mine.sha(output/'cohort_for_audit.jsonl'),
        mining_index_sha256=mine.sha(mining_index_path),
        semantic_judgments=0, model_calls=0, gpu_calls=0)
    mine.save(output/'packet_index.json', receipt)
    return receipt


def execute(args):
    freeze = read(args.freeze)
    required = dict(cohort_sha256=mine.sha(args.cohort), labels_sha256=mine.sha(args.labels),
        mining_index_sha256=mine.sha(args.mining_index), order_rules_sha256=mine.digest(ORDER_RULES),
        review_packets_source_sha256=mine.sha(__file__), audit_source_sha256=mine.sha(audit.__file__))
    if any(freeze.get(key) != value for key, value in required.items()):
        raise ValueError('Review packets require external source/input/order freeze')
    if mine.sha(freeze['protocol_path']) != freeze.get('protocol_sha256'):
        raise ValueError('Frozen review-order protocol changed')
    cohort, labels = mine.load_inputs(args.cohort, args.labels)
    index, records, candidates = load_mining(cohort, labels, args.mining_index)
    if index['cohort_sha256'] != required['cohort_sha256'] or index['labels_sha256'] != required['labels_sha256']:
        raise ValueError('Mining index belongs to another frozen cohort or labels')
    if args.mode == 'check':
        return dict(status='READY_FOR_MECHANICAL_PACKETS', cases=len(cohort), candidates=len(candidates),
                    order_rules_sha256=mine.digest(ORDER_RULES), model_calls=0, gpu_calls=0,
                    semantic_judgments=0, output_created=False)
    return build_packets(cohort, labels, args.mining_index, args.output, args.reviewer)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('check', 'run'))
    parser.add_argument('--cohort', type=Path, required=True)
    parser.add_argument('--labels', type=Path, required=True)
    parser.add_argument('--mining-index', type=Path, required=True)
    parser.add_argument('--freeze', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--reviewer', action='append', required=True)
    print(json.dumps(execute(parser.parse_args()), ensure_ascii=False))


if __name__ == '__main__':
    main()
