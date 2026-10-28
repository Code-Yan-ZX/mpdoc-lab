#!/usr/bin/env python3
"""Describe frozen retrieval pages without reading any model or judge output.

This is a post-freeze reporting script, not a generator dependency. Only the
explicit source files below are opened. It neither imports experiment runners
nor accesses payloads, generation/judge logs, responses, or network services.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from fractions import Fraction
import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
OLD_ART = Path('/home/yzx/doct/artifacts/T045')
OUT = ROOT / 'research/results/T046/retrieval_source_diagnostic.json'
GROUPS = ('single', 'multi', 'NA', 'unannotated')
READS = {}


def encoded(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True,
                      separators=(',', ':'), allow_nan=False).encode()


def sha(data):
    return hashlib.sha256(data).hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read(path, expected=None, *, jsonl=False):
    path = Path(path)
    # A hard deny-list protects this source diagnostic from accidental expansion.
    require(not any(part in ('wire', 'traces', 'judge_wire', 'judge_results')
                    for part in path.parts), 'Outcome or payload path forbidden')
    require(path.name not in ('results.jsonl', 'judgments.jsonl',
                             'generation_requests.jsonl', 'judge_requests.jsonl',
                             'public_generations.jsonl'), 'Outcome ledger forbidden')
    data = path.read_bytes()
    actual = sha(data)
    require(expected is None or expected == actual, f'Frozen SHA mismatch: {path}')
    READS[str(path)] = actual
    if jsonl:
        require(not data or data.endswith(b'\n'), f'Incomplete source file: {path}')
        return [json.loads(line) for line in data.splitlines() if line.strip()]
    return json.loads(data)


def index(rows):
    result = {row['sample_id']: row for row in rows}
    require(len(result) == len(rows), 'Repeated source sample id')
    return result


def coverage(annotations, selected):
    if not annotations:
        return None
    hits = sorted(set(annotations) & set(selected))
    return dict(hit_pages=hits, hit_count=len(hits),
                annotated_page_recall=len(hits) / len(annotations),
                all_annotated_pages_covered=len(hits) == len(annotations),
                at_least_one_annotated_page_hit=bool(hits))


def annotation_summary(cases):
    annotated = [c for c in cases if c['annotation_pages']]
    total = sum(len(c['annotation_pages']) for c in annotated)
    result = dict(n=len(cases), annotated_n=len(annotated),
                  undefined_coverage_n=len(cases) - len(annotated),
                  annotation_status_counts=dict(Counter(c['annotation_status'] for c in cases)),
                  annotated_page_occurrences=total,
                  annotation_count_exceeds_reader_budget_n=sum(
                      len(c['annotation_pages']) > c['reader_page_budget'] for c in annotated))
    for arm in ('C_original', 'C2_fallback'):
        values = [c['coverage'][arm] for c in annotated]
        hit_count = sum(v['hit_count'] for v in values)
        macro = sum((Fraction(v['hit_count'], len(c['annotation_pages']))
                     for c, v in zip(annotated, values)), Fraction())
        result[arm] = dict(
            annotated_page_hit_occurrences=hit_count,
            micro_annotated_page_recall=hit_count / total if total else None,
            macro_question_annotated_page_recall=float(macro / len(annotated)) if annotated else None,
            all_annotated_pages_covered_n=sum(v['all_annotated_pages_covered'] for v in values),
            all_annotated_pages_covered_rate=sum(v['all_annotated_pages_covered'] for v in values) / len(values) if values else None,
            at_least_one_annotated_page_hit_n=sum(v['at_least_one_annotated_page_hit'] for v in values),
            at_least_one_annotated_page_hit_rate=sum(v['at_least_one_annotated_page_hit'] for v in values) / len(values) if values else None)
    changes = Counter(c['annotation_recall_change'] for c in annotated)
    result['C2_minus_C_recall_counts'] = dict(improved=changes['improved'],
                                             worsened=changes['worsened'], tied=changes['tied'])
    for name in ('all_annotated_pages_covered', 'at_least_one_annotated_page_hit'):
        improved = sum(not c['coverage']['C_original'][name] and c['coverage']['C2_fallback'][name]
                       for c in annotated)
        worsened = sum(c['coverage']['C_original'][name] and not c['coverage']['C2_fallback'][name]
                       for c in annotated)
        result['C2_minus_C_' + name] = dict(improved=improved, worsened=worsened,
                                           tied=len(annotated) - improved - worsened)
    return result


def group_summary(cases):
    return dict(
        n=len(cases), bm25_all_zero_n=sum(c['bm25_all_zero'] for c in cases),
        pages_changed_n=sum(c['pages_changed'] for c in cases),
        pages_unchanged_n=sum(not c['pages_changed'] for c in cases),
        physical_pdf_clusters=len({c['pdf_sha256'] for c in cases}),
        changed_physical_pdf_clusters=len({c['pdf_sha256'] for c in cases if c['pages_changed']}),
        introduced_page_occurrences=sum(len(c['introduced_reader_pages']) for c in cases),
        dropped_page_occurrences=sum(len(c['dropped_reader_pages']) for c in cases),
        annotated_page_coverage=annotation_summary(cases))


def cluster_summary(cases):
    clusters = defaultdict(list)
    for case in cases:
        clusters[case['pdf_sha256']].append(case)
    records = []
    for pdf_sha, members in sorted(clusters.items()):
        native = members[0]['native_pdf_text']
        require(all(c['native_pdf_text'] == native for c in members),
                'Physical PDF has inconsistent native-text descriptors')
        records.append(dict(pdf_sha256=pdf_sha, n=len(members),
                            bm25_all_zero_n=sum(c['bm25_all_zero'] for c in members),
                            pages_changed_n=sum(c['pages_changed'] for c in members),
                            native_pdf_text=native))
    changed = [r for r in records if r['pages_changed_n']]
    return dict(
        physical_pdf_clusters=len(records), changed_physical_pdf_clusters=len(changed),
        changed_question_count_histogram=dict(sorted(Counter(
            str(r['pages_changed_n']) for r in changed).items(), key=lambda item: int(item[0]))),
        max_changed_questions_per_physical_pdf=max((r['pages_changed_n'] for r in changed), default=0),
        all_changed_pdf_clusters_have_multiple_changed_questions=all(r['pages_changed_n'] > 1 for r in changed),
        records=records)


def unmappable_annotation_input_audit(cases, originals, public_index, original_freeze):
    """Inspect original input metadata only, without replacing any input."""
    import pymupdf

    audit = []
    pdf_cache = {}
    for case in cases:
        if case['annotation_status'] != 'annotation_page_outside_physical_pdf':
            continue
        sid = case['sample_id']
        original, public = originals[sid], public_index[sid]
        path = Path(original['pdf_path'])
        expected = original_freeze['resources'][str(path)]
        require(expected == case['pdf_sha256'], 'Original canonical PDF binding differs')
        if str(path) not in pdf_cache:
            data = path.read_bytes()
            require(sha(data) == expected, 'Original canonical PDF bytes changed')
            READS[str(path)] = expected
            with pymupdf.open(stream=data, filetype='pdf') as pdf:
                pdf_cache[str(path)] = len(pdf)
        doc_root = Path('/home/yzx/doct/artifacts/DocLens/data/MMLongBenchDoc/documents') / Path(original['input']['doc_id']).stem
        jpeg, markdown = {}, {}
        for frozen_path, frozen_sha in original_freeze['resources'].items():
            frozen_path = Path(frozen_path)
            if frozen_path.parent == doc_root and frozen_path.suffix == '.jpeg' and frozen_path.stem.isdigit():
                jpeg[int(frozen_path.stem)] = dict(path=str(frozen_path), sha256=frozen_sha)
            if (frozen_path.parent.parent == doc_root and frozen_path.suffix == '.md'
                    and frozen_path.stem.isdigit()
                    and frozen_path.parent.name == 'MinerU_Page' + frozen_path.stem):
                markdown[int(frozen_path.stem)] = dict(path=str(frozen_path), sha256=frozen_sha)
        require(bool(jpeg) and bool(markdown), 'Frozen OCR page metadata missing')
        physical_n = pdf_cache[str(path)]
        unchanged = (not public['pages_changed'] and public['reuse_generation']
                     and public['target_payload_sha256'] == public['reference_payload_sha256'])
        require(unchanged, 'Unmappable cases unexpectedly have changed C2 inputs')
        audit.append(dict(
            sample_id=sid, group=case['group'], benchmark_filename=original['input']['doc_id'],
            canonical_pdf_path=str(path), pdf_sha256=expected,
            source_annotation_pages=case['source_annotation_pages'], actual_pdf_pages=physical_n,
            native_index_pages=case['native_pdf_text']['total_pages'],
            ranking_pages=case['native_pdf_text']['total_pages'],
            frozen_doclens_jpeg_pages=sorted(jpeg), frozen_mineru_markdown_pages=sorted(markdown),
            all_observed_page_numbers_consistent_with_physical_pdf=(
                sorted(jpeg) == sorted(markdown) == list(range(1, physical_n + 1))
                and case['native_pdf_text']['total_pages'] == physical_n),
            bm25_all_zero=public['bm25_all_zero'], source_rule_unchanged=unchanged,
            target_and_reference_payload_sha256=public['target_payload_sha256'],
            frozen_page_resource_bindings=dict(doclens_jpeg=jpeg, mineru_markdown=markdown),
            interpretation='The canonical PDF has 40 pages and the frozen DocLens/MinerU resource paths enumerate pages 1 through 40. The mapping from annotation pages to this physical input is unknown. This establishes neither a faulty annotation nor a truncated PDF. C2 reuses the identical C input/output by the frozen source rule, so this page-mapping ambiguity cannot change the paired C2-minus-C result for these cases. No outcome was read.'))
    return audit


def build():
    plan_path = ROOT / 'research/results/T046/plan.json'
    freeze_path = ROOT / 'research/results/T046/freeze.json'
    freeze = read(freeze_path)
    plan = read(plan_path, freeze['plan_sha256'])
    artifacts = plan['artifacts']
    public = read(**artifact_args(artifacts['public_cases']), jsonl=True)
    truths = index(read(**artifact_args(artifacts['truth_cases']), jsonl=True))
    originals = index(read(**artifact_args(artifacts['original_cases']), jsonl=True))
    live_originals = index(read(OLD_ART / 'cases.jsonl', artifacts['original_cases']['sha256'], jsonl=True))
    original_freeze = read(**artifact_args(artifacts['original_freeze']))
    require(set(truths) == set(originals) == set(live_originals) == {p['sample_id'] for p in public},
            'Frozen selection identity differs')
    result_cases = []
    for case in public:
        sid = case['sample_id']
        truth, original = truths[sid], originals[sid]
        require(truth['group'] in GROUPS, 'Unexpected original group')
        require(truth['group'] == original['group'] and truth['split'] == original['split'] == case['split'],
                'Group/split differs from original selection')
        require(truth['input'] == original['input'], 'Ground-truth binding differs from original input')
        require(sha(encoded(truth['input'])) == case['input_sha256'], 'Public input SHA mismatch')
        require(truth['pdf_sha256'] == original['pdf_sha256'] == case['pdf_sha256'], 'PDF identity differs')
        ranking_path = Path(case['ranking_path'])
        require(ranking_path == OLD_ART / 'rankings' / (sid + '.json'), 'Unexpected ranking path')
        require(original_freeze['prepared_resources'][str(ranking_path)] == case['ranking_sha256'],
                'Ranking not bound by original freeze')
        ranking = read(ranking_path, case['ranking_sha256'])
        native_path = OLD_ART / 'native' / (sid + '.json')
        native = read(native_path, original_freeze['prepared_resources'][str(native_path)])
        require(ranking['pdf_sha256'] == native['pdf_sha256'] == case['pdf_sha256'], 'Source PDF differs')
        require(ranking['total_pages'] == len(native['pages']) == len(ranking['pages']), 'Page count differs')
        zero = all(p['bm25_score'] == 0 for p in ranking['pages'])
        expected_new = sorted(ranking['colqwen_ranked_pages'][:8]) if zero else ranking['selected_reader_pages']
        old_pages = case['original_reader_pages']
        new_pages = case['selected_reader_pages']
        require(old_pages == ranking['selected_reader_pages'] and new_pages == expected_new,
                'Frozen public selection differs from source-only rule')
        require(case['bm25_all_zero'] == zero and case['pages_changed'] == (old_pages != new_pages),
                'Frozen source descriptor differs')
        source_annotations = truth['input']['evidence_pages']
        require(all(type(p) is int for p in source_annotations), 'Nonnumeric annotation needs explicit handling')
        require(len(source_annotations) == len(set(source_annotations)), 'Repeated annotated page')
        require(not (truth['group'] == 'NA' and source_annotations), 'NA with support annotations needs explicit handling')
        if not source_annotations:
            annotation_status, annotations = 'no_support_annotations', []
        elif truth['group'] == 'unannotated' and source_annotations == [0]:
            annotation_status, annotations = 'unannotated_zero_sentinel', []
        elif not all(1 <= p <= ranking['total_pages'] for p in source_annotations):
            annotation_status, annotations = 'annotation_page_outside_physical_pdf', []
        else:
            annotation_status, annotations = 'valid_support_pages', sorted(source_annotations)
        positions = {p['page_1based']: p for p in ranking['pages']}
        old_coverage, new_coverage = coverage(annotations, old_pages), coverage(annotations, new_pages)
        delta = new_coverage['hit_count'] - old_coverage['hit_count'] if annotations else None
        nonempty = sum(bool(p['text'].strip()) for p in native['pages'])
        available = sum(p['native_text_status'] == 'available' for p in native['pages'])
        require(all(p['page_1based'] == i for i, p in enumerate(native['pages'], 1)), 'Native pages are not contiguous')
        result_cases.append(dict(
            sample_id=sid, split=case['split'], group=truth['group'], pdf_sha256=case['pdf_sha256'],
            source_annotation_pages=source_annotations, annotation_status=annotation_status,
            annotation_pages=annotations, annotation_n=len(annotations),
            annotation_coverage_defined=bool(annotations),
            annotation_count_exceeds_reader_budget=len(annotations) > min(8, ranking['total_pages']),
            reader_page_budget=min(8, ranking['total_pages']), bm25_all_zero=zero,
            pages_changed=case['pages_changed'], original_reader_pages=old_pages, selected_reader_pages=new_pages,
            introduced_reader_pages=sorted(set(new_pages) - set(old_pages)),
            dropped_reader_pages=sorted(set(old_pages) - set(new_pages)),
            annotation_positions=[dict(page_1based=p, original_rrf_rank=positions[p]['rrf_rank'],
                                       colqwen_rank=positions[p]['colqwen_rank'],
                                       original_reader_position=old_pages.index(p) + 1 if p in old_pages else None,
                                       selected_reader_position=new_pages.index(p) + 1 if p in new_pages else None)
                                  for p in annotations],
            coverage=dict(C_original=old_coverage, C2_fallback=new_coverage),
            annotation_recall_change=(None if delta is None else
                                      'improved' if delta > 0 else 'worsened' if delta < 0 else 'tied'),
            native_pdf_text=dict(total_pages=len(native['pages']), nonempty_pages=nonempty,
                                 status_available_pages=available,
                                 raw_characters=sum(len(p['text']) for p in native['pages']),
                                 stripped_characters=sum(len(p['text'].strip()) for p in native['pages']),
                                 all_pages_blank=nonempty == 0, all_pages_status_unavailable=available == 0),
            source_sha256=dict(ranking=case['ranking_sha256'], native=READS[str(native_path)],
                               public_input=case['input_sha256'])))
    counts = Counter(c['split'] for c in result_cases)
    require(counts == {'formal': 160, 'interface': 6}, 'Unexpected denominator')
    by_split = {}
    for split in ('interface', 'formal'):
        cases = [c for c in result_cases if c['split'] == split]
        zero_cases = [c for c in cases if c['bm25_all_zero']]
        changed_cases = [c for c in cases if c['pages_changed']]
        by_split[split] = dict(
            total=group_summary(cases),
            by_group={group: group_summary([c for c in cases if c['group'] == group]) for group in GROUPS},
            by_source_state={name: group_summary(subset) for name, subset in (
                ('bm25_all_zero', zero_cases), ('pages_changed', changed_cases),
                ('pages_unchanged', [c for c in cases if not c['pages_changed']]),
                ('native_pdf_all_pages_blank', [c for c in cases if c['native_pdf_text']['all_pages_blank']]),
                ('native_pdf_has_nonempty_text', [c for c in cases if not c['native_pdf_text']['all_pages_blank']]))},
            zero_bm25_and_native_text=dict(
                bm25_all_zero_n=len(zero_cases),
                all_native_pages_blank_n=sum(c['native_pdf_text']['all_pages_blank'] for c in zero_cases),
                has_nonempty_native_text_n=sum(not c['native_pdf_text']['all_pages_blank'] for c in zero_cases),
                native_all_blank_but_nonzero_bm25_n=sum(c['native_pdf_text']['all_pages_blank'] and not c['bm25_all_zero'] for c in cases)),
            clustering=cluster_summary(cases))
    require(sum(c['pages_changed'] for c in result_cases) == plan['expected_new_generations'],
            'Frozen changed-case count differs')
    anomalies = unmappable_annotation_input_audit(result_cases, originals, index(public), original_freeze)
    for split_report, split in ((by_split['interface'], 'interface'), (by_split['formal'], 'formal')):
        improved = [c for c in result_cases if c['split'] == split and c['annotation_recall_change'] == 'improved']
        split_report['improved_annotation_recall_physical_pdf_clusters'] = len({c['pdf_sha256'] for c in improved})
    return dict(
        experiment='T046', analysis='source_only_retrieval_annotation_diagnostic',
        plan_sha256=freeze['plan_sha256'], script_sha256=sha(Path(__file__).read_bytes()),
        command='/home/yzx/doct/artifacts/envs/mpdoc/bin/python scripts/t046_retrieval_source_diagnostic.py',
        outcome_files_read=False, model_or_judge_calls=0,
        selection_or_method_changed=False, postfreeze_descriptive_analysis=True,
        definitions=dict(
            annotated_page_recall='Number of distinct annotated pages in the reader set divided by annotation count.',
            micro_annotated_page_recall='Sum of annotation-page hits divided by sum of annotation-page occurrences over annotated questions.',
            macro_question_annotated_page_recall='Mean recall over questions with valid physical-page annotations; unannotated, NA without support pages, and unmappable out-of-range annotations excluded as undefined.',
            full_coverage='Every listed annotation page is in the reader set; this does not establish complete evidence or answer sufficiency.',
            native_text='Frozen native PDF text extraction, not OCR. Blank extraction is not evidence that separate OCR is missing.',
            clustering='Physical PDF SHA256; annotation counts are per-question occurrences, not unique physical pages.'),
        limitations=[
            'Source-only descriptive analysis. No answers, correctness labels, generation requests/responses, or judge outputs were used for these metrics.',
            'Ground-truth support-page annotations may be incomplete, coarse, or include pages unnecessary for a particular answer. Coverage is not true evidence sufficiency, rescued answer count, or accuracy improvement.',
            'No support-page annotations means coverage is undefined, including NA; it is never silently scored as zero.',
            'Two formal support annotations exceed the physical input PDF page count (mmlb-0790: page 288 of 40; mmlb-0791: pages 317 and 318 of 40). Their page mapping is unknown, so coverage is undefined. The unannotated [0] sentinel is not a physical support page.',
            'Multiple questions share physical PDFs, and the all-zero lexical channel is strongly associated with empty native extraction. The changed questions are not independent samples.',
            'Strata are post-freeze source descriptors and were not used to change prompts, choose samples, rerun cases, or alter the fixed 160-question primary comparison.',
            'The visual fallback is a conventional retrieval control and does not by itself establish algorithmic novelty or external SOTA.'
        ],
        by_split=by_split, overall_clustering=cluster_summary(result_cases),
        unmappable_annotation_input_audit=anomalies,
        cases=result_cases, source_files_sha256=dict(sorted(READS.items())))


def artifact_args(spec):
    return dict(path=spec['path'], expected=spec['sha256'])


def self_test():
    require(coverage([], [1]) is None, 'Undefined coverage changed')
    require(coverage([1, 3], [1, 2])['annotated_page_recall'] == .5, 'Partial recall wrong')
    require(coverage([1, 3], [1, 3])['all_annotated_pages_covered'], 'Full coverage wrong')
    require(not coverage([3], [1])['at_least_one_annotated_page_hit'], 'No hit wrong')
    require(annotation_summary([])['C_original']['micro_annotated_page_recall'] is None,
            'Empty denominator was scored zero')
    print('5 source-diagnostic checks passed')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--self-test', action='store_true')
    parser.add_argument('--replace', action='store_true', help='Explicitly replace this reporting artifact after a reporting-code change.')
    args = parser.parse_args()
    if args.self_test:
        self_test()
        return
    report = build()
    data = encoded(report) + b'\n'
    if OUT.exists() and OUT.read_bytes() != data:
        require(args.replace, 'Existing diagnostic differs; do not overwrite silently')
        OUT.write_bytes(data)
    elif not OUT.exists():
        OUT.write_bytes(data)
    print(json.dumps(dict(output=str(OUT), sha256=sha(data),
                          formal=report['by_split']['formal']['total'],
                          source_files_read=len(READS)), ensure_ascii=False))


if __name__ == '__main__':
    main()
