"""Reproduce T033's score-blind, existing-cache inventory on CPU.

Only identity, task category, question, frozen selected pages, PDF resource hashes,
and cached layout/source text are accessed. No PDF parsing, model client, scores,
answers, evidence pages, or T032 inventory writer is used. Existing outputs are
accepted only when byte-identical; changed inputs require fresh output paths.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import itertools
import json
from pathlib import Path
import re
import unicodedata


ROOT = Path(__file__).resolve().parents[2]
ART = Path('/home/yzx/doct/artifacts/T033/inventory_v1')
LAYOUT_ROOT = Path('/home/yzx/doct/artifacts/DocLens/data/MMLongBenchDoc/documents')
SOURCE_PATHS = {
    'baseline_contract': 'research/baselines/sd_docmemo_summary_v1.json',
    'cohort': 'research/results/T029/cohort.jsonl',
    'baseline_results': 'research/results/T029_r2/arms/r1/s1c0p0/results.jsonl',
    'pdf_resource_manifest': 'research/results/T029/resource_manifest.json',
    'prior_T030_cases': 'research/results/T030/case_candidates.jsonl',
    'prior_T032_selection': 'research/results/T032/selection.json',
    'known_pdf_anomalies': 'research/results/T022/provenance/pdf_resource_audit.json',
}
PINNED_SHA256 = {
    'baseline_contract': 'b810c0ea9bab7a1c7a09e981bd5929bb6c753bb98c97fecd784373665a7d1ae8',
    'cohort': '038475d46c48e21b1c4ee0d985f009a3915bc45b4268d578defaa3dd4f66970a',
    'baseline_results': '047e45ca8babd6636d92c398d04ba6877e4c94d39b3e87d8552233567e851e1d',
    'pdf_resource_manifest': 'ebe7be53f005d0ebcc67b77df6fec961e81cc94c59f4791daa924087fa7da40e',
    'prior_T030_cases': 'ee229524cd014dfcf5a0b597b088fdd9e04b9d9d255aa8e514ca0d801e70fc12',
    'prior_T032_selection': '71a4a3750d267beef675fa155a5c7c65db9b91ce0f7d1d7b8fc786c28e8b73bc',
    'known_pdf_anomalies': 'aeaf577efa588197514233a5270dfaad536ed46dfb6181ce7b97af72e96ac7f4',
}
STOP = set('the and for total continued notes note source table figure percent percentage '
           'change changes year years all other others amount number unaudited from with '
           'this that these those assets liabilities'.split())
UNIT_PATTERNS = {
    'percent': r'%|\bpercent(?:age)?\b', 'millions': r'\bmillion',
    'thousands': r'\bthousand', 'usd': r'\busd\b|\bu\.s\. dollars\b',
    'eur': r'\beur\b|\beuros?\b',
}
CONTINUATION_PATTERN = r'\bcontinued\b|\bcont\.?d\b|续表|续页'


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def indexed_rows(path):
    with Path(path).open() as stream:
        for line_index, line in enumerate(stream, 1):
            if line.strip():
                yield line_index, json.loads(line)


def json_bytes(value):
    return (json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2) + '\n').encode()


def jsonl_bytes(rows):
    return ''.join(json.dumps(row, ensure_ascii=False, sort_keys=True) + '\n'
                   for row in rows).encode()


def binding(path, data=None):
    path = Path(path)
    return dict(path=str(path), sha256=hashlib.sha256(data).hexdigest() if data is not None
                else sha256(path), bytes=len(data) if data is not None else path.stat().st_size)


def write_checked(outputs):
    """Refuse differing existing bytes before creating any output in this batch."""
    for path, data in outputs.items():
        if path.exists() and path.read_bytes() != data:
            raise ValueError(f'Refusing to overwrite changed output: {path}; use new output paths')
    for path, data in outputs.items():
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open('xb') as stream:
                stream.write(data)


def tokens(text):
    text = unicodedata.normalize('NFKC', text).casefold()
    return {word for word in re.findall(r'[a-z][a-z0-9]+', text)
            if len(word) >= 3 and word not in STOP}


def jaccard(left, right):
    return len(left & right) / max(1, len(left | right))


def unit_keys(text):
    return {unit for unit, pattern in UNIT_PATTERNS.items()
            if re.search(pattern, text.casefold())}


def table_pairs(cache):
    """Fixed exploratory rule; units/continuation alone never qualify a pair."""
    by_page = {page['page']: [] for page in cache['pages']}
    for region in cache['regions']:
        by_page[region['page']].append(region)
    result = []
    for page_a, page_b in itertools.combinations(sorted(by_page), 2):
        left, right = by_page[page_a], by_page[page_b]
        if not all(any(r['role'] == 'table_body' for r in rs) for rs in (left, right)):
            continue
        headers = [tokens(' '.join(r['text'] for r in rs if r['role'] == 'table_header'))
                   for rs in (left, right)]
        labels = [tokens(' '.join(r['text'] for r in rs if r['role'] == 'row_labels'))
                  for rs in (left, right)]
        shared_h, shared_r = headers[0] & headers[1], labels[0] & labels[1]
        header_hint = len(shared_h) >= 2 and jaccard(*headers) >= 0.4
        row_hint = len(shared_r) >= 4 and jaccard(*labels) >= 0.4 and len(shared_h) >= 1
        if not (header_hint or row_hint):
            continue
        units = [unit_keys(' '.join(r['text'] for r in rs
                                   if r['role'] in ('unit', 'table_header', 'caption')))
                 for rs in (left, right)]
        marker = any(re.search(CONTINUATION_PATTERN, r['text'], re.I)
                     for r in left + right
                     if r['role'] in ('table_header', 'caption', 'title', 'row_labels'))
        result.append(dict(
            page_a=page_a, page_b=page_b, header_hint=header_hint, row_hint=row_hint,
            shared_header_tokens=sorted(shared_h), header_jaccard=jaccard(*headers),
            shared_row_tokens=sorted(shared_r), row_jaccard=jaccard(*labels),
            same_unit_keys=sorted(units[0] & units[1]), continuation_marker=marker,
            region_ids_a=[r['id'] for r in left
                          if r['role'] in ('table_body', 'table_header', 'row_labels')],
            region_ids_b=[r['id'] for r in right
                          if r['role'] in ('table_body', 'table_header', 'row_labels')]))
    return result


def population(rows):
    return dict(cases=len(rows), doc_ids=len({r['doc_id'] for r in rows}),
                physical_pdf_sha256=len({r['pdf_sha256'] for r in rows}),
                strata=dict(Counter(r['group'] for r in rows)),
                cached_regions=sum(r['region_cache_exists'] for r in rows))


def cache_population(rows):
    return dict(cases=len(rows), physical_pdfs=len({r['pdf_sha256'] for r in rows}),
                at_least_two_table_pages=sum(len(r['pages_with_table']) >= 2 for r in rows),
                at_least_two_figure_pages=sum(len(r['pages_with_figure']) >= 2 for r in rows),
                at_least_one_native_word=sum(r['native_words'] > 0 for r in rows),
                rotations=sum(r['any_rotation'] for r in rows),
                reported_existing_crosspage_groups=sum(r['existing_crosspage_groups'] for r in rows))


def inventory(root=ROOT, output_dir=None, artifact_dir=ART, layout_root=LAYOUT_ROOT):
    root, artifact_dir, layout_root = Path(root).resolve(), Path(artifact_dir).resolve(), Path(layout_root).resolve()
    output_dir = Path(output_dir).resolve() if output_dir else root / 'research/results/T033'
    paths = {name: root / relative for name, relative in SOURCE_PATHS.items()}
    source_files = {name: binding(path) for name, path in paths.items()}
    for name, expected in PINNED_SHA256.items():
        if source_files[name]['sha256'] != expected:
            raise ValueError(f'Frozen source SHA mismatch: {name}')
    source_files['inventory_code'] = binding(Path(__file__).resolve())
    contract = json.loads(paths['baseline_contract'].read_text())
    ref = contract['reference']
    if (contract['baseline_id'], ref['experiment'], ref['arm'], ref['replica'], ref['questions']) != (
            'sd_docmemo_summary_v1', 'T029', 's1c0p0', 1, 1091):
        raise ValueError('Unexpected baseline contract identity')
    asset_shas = {asset['path']: asset['sha256'] for asset in contract['assets']}
    for name in ('cohort', 'baseline_results', 'pdf_resource_manifest'):
        if asset_shas[SOURCE_PATHS[name]] != source_files[name]['sha256']:
            raise ValueError(f'Baseline asset mismatch: {name}')

    metadata = {}
    for line, row in indexed_rows(paths['cohort']):
        sid = row['sample_id']
        if sid in metadata:
            raise ValueError(f'Duplicate cohort identity: {sid}')
        metadata[sid] = dict(sample_id=sid, dataset_index=row['dataset_index'],
                             cohort_jsonl_line_1based=line, group=row['group'],
                             doc_id=row['input']['doc_id'], question=row['input']['question'])
    pdf_index = {}
    for name, digest in json.loads(paths['pdf_resource_manifest'].read_text()).items():
        if name.endswith('.pdf'):
            doc_id = Path(name).name
            if doc_id in pdf_index and pdf_index[doc_id]['sha256'] != digest:
                raise ValueError(f'Ambiguous frozen PDF identity: {doc_id}')
            pdf_index[doc_id] = dict(path=name, sha256=digest)
    prior30 = [dict(sample_id=r['sample_id'], doc_id=r['doc_id'], pdf_sha256=r['pdf_sha256'],
                    split=r['split'], source_jsonl_line_1based=line)
               for line, r in indexed_rows(paths['prior_T030_cases'])]
    if any(pdf_index[r['doc_id']]['sha256'] != r['pdf_sha256'] for r in prior30):
        raise ValueError('T030 PDF hash disagrees with frozen resource index')
    prior32 = [dict(sample_id=r['sample_id'], doc_id=r['input']['doc_id'], split=r['split'],
                    pdf_sha256=pdf_index[r['input']['doc_id']]['sha256'], source_case_index_0based=i)
               for i, r in enumerate(json.loads(paths['prior_T032_selection'].read_text())['cases'])]
    sha30, sha32 = ({r['pdf_sha256'] for r in prior} for prior in (prior30, prior32))
    excluded = sha30 | sha32
    anomalies = [dict(sample_id=r['sample_id'], doc_id=r['doc_id']) for r in
                 json.loads(paths['known_pdf_anomalies'].read_text())['affected_samples']]
    anomaly_ids = {r['sample_id'] for r in anomalies}
    anomaly_sha = {pdf_index[r['doc_id']]['sha256'] for r in anomalies}
    cache_root = root / 'research/results/T032/candidate_inventory'
    rows = []
    for line, base in indexed_rows(paths['baseline_results']):
        row = dict(metadata[base['sample_id']])
        if row['doc_id'] != base['input']['doc_id']:
            raise ValueError(f'Baseline/cohort PDF mismatch: {row["sample_id"]}')
        pdf = pdf_index[row['doc_id']]
        pages = list(dict.fromkeys(int(page) for page in base['pages_for_qa']))
        cache_path = cache_root / f'{row["sample_id"]}.json'
        row.update(baseline_jsonl_line_1based=line, selected_pages=pages,
                   selected_page_count=len(pages), pdf_path=pdf['path'], pdf_sha256=pdf['sha256'],
                   prior_T030_pdf=pdf['sha256'] in sha30, prior_T032_pdf=pdf['sha256'] in sha32,
                   known_pdf_identity_anomaly=row['sample_id'] in anomaly_ids,
                   known_anomaly_pdf_sha=pdf['sha256'] in anomaly_sha,
                   region_cache_path=str(cache_path), region_cache_exists=cache_path.is_file())
        rows.append(row)
    if len(rows) != 1091 or len({r['sample_id'] for r in rows}) != 1091 or set(metadata) != {r['sample_id'] for r in rows}:
        raise ValueError('Baseline must contain exactly the frozen 1091 cohort identities')
    rows.sort(key=lambda r: r['sample_id'])
    new = [r for r in rows if r['pdf_sha256'] not in excluded]
    new2 = [r for r in new if r['selected_page_count'] >= 2]
    clean = [r for r in new2 if not r['known_anomaly_pdf_sha'] and r['group'] in ('single', 'multi', 'NA')]

    caches, cache_sources, probe = [], [], []
    for row in clean:
        if not row['region_cache_exists']:
            continue
        path = Path(row['region_cache_path'])
        cache = json.loads(path.read_text())
        pages = cache['pages']
        if cache['pdf_sha256'] != row['pdf_sha256'] or {p['page'] for p in pages} != set(row['selected_pages']):
            raise ValueError(f'Cached PDF/page identity mismatch: {row["sample_id"]}')
        info = dict(sample_id=row['sample_id'], doc_id=row['doc_id'], pdf_sha256=row['pdf_sha256'],
                    page_count=len(pages), any_rotation=any(p.get('rotation', 0) for p in pages),
                    cache_pdf_sha_matches=True, cache_pages_match=True,
                    roles=dict(Counter(r['role'] for r in cache['regions'])),
                    pages_with_table=sorted({r['page'] for r in cache['regions'] if r['role'] == 'table_body'}),
                    pages_with_figure=sorted({r['page'] for r in cache['regions'] if r['role'] == 'figure'}),
                    native_words=sum(len(r.get('words', [])) for r in cache['regions']),
                    source_types=dict(Counter(r['source'] for r in cache['regions'])),
                    existing_crosspage_groups=cache['stats'].get('n_cross_page_groups', 0))
        info['region_cache_sha256'] = sha256(path)
        caches.append(info)
        cache_sources.append(dict(sample_id=row['sample_id'], resolved_path=str(path.resolve()), **binding(path)))
        if not info['any_rotation']:
            probe.append(dict(sample_id=row['sample_id'], doc_id=row['doc_id'], group=row['group'],
                              pdf_sha256=row['pdf_sha256'], selected_pages=row['selected_pages'],
                              pairs=table_pairs(cache)))
    matched = [r for r in probe if r['pairs']]

    layout_rows, unique_layout = [], {}
    for row in clean:
        records = []
        for page in row['selected_pages']:
            path = layout_root / Path(row['doc_id']).stem / f'MinerU_Page{page}' / f'{page}_middle.json'
            record = dict(page=page, path=str(path), exists=path.is_file())
            records.append(record)
            key = (row['pdf_sha256'], page)
            if key in unique_layout and unique_layout[key]['path'] != record['path']:
                raise ValueError('A clean physical PDF/page has multiple document paths')
            unique_layout[key] = dict(pdf_sha256=key[0], **record)
        layout_rows.append(dict(sample_id=row['sample_id'], pages=records))
    usable_caches = [r for r in caches if not r['any_rotation']]
    missing_cache = [r for r in clean if not r['region_cache_exists']]
    rotated = [r for r in caches if r['any_rotation']]
    artifacts = {
        'all_identity_selected_pages': (artifact_dir / 'identity_selected_pages.jsonl', jsonl_bytes(rows)),
        'clean_173_whitelist': (artifact_dir / 'clean_whitelist.jsonl', jsonl_bytes(clean)),
        'cached_layout_inventory': (artifact_dir / 'cached_layout_inventory.jsonl', jsonl_bytes(caches)),
        'cached_source_sha_list': (artifact_dir / 'cached_source_sha_list.json', json_bytes(cache_sources)),
        'fixed_blind_pair_probe': (artifact_dir / 'fixed_blind_pair_probe.jsonl', jsonl_bytes(probe)),
        'original_layout_availability': (artifact_dir / 'original_layout_availability.json', json_bytes(dict(
            scope='Existence checks only; original MinerU JSON contents not parsed or hashed',
            cases=layout_rows, unique_physical_pdf_pages=sorted(unique_layout.values(),
                key=lambda r: (r['pdf_sha256'], r['page']))))),
        'pdf_source_index': (artifact_dir / 'pdf_source_index.json', json_bytes(pdf_index)),
        'prior_and_anomaly_source_indices': (artifact_dir / 'prior_and_anomaly_source_indices.json', json_bytes(dict(
            T030=prior30, T032=prior32, anomalies=anomalies,
            anomaly_physical_pdf_sha256=sorted(anomaly_sha)))),
    }
    artifact_bindings = {key: binding(path, data) for key, (path, data) in artifacts.items()}
    indices = dict(schema_version=1, experiment='T033', selection_status='availability_only_not_frozen_cohort',
        source_files=source_files, artifacts=artifact_bindings,
        source_index_columns=['sample_id', 'dataset_index', 'cohort_jsonl_line_1based', 'baseline_jsonl_line_1based'],
        clean_source_indices=[[r[k] for k in ('sample_id', 'dataset_index', 'cohort_jsonl_line_1based',
                                              'baseline_jsonl_line_1based')] for r in clean],
        fixed_blind_candidate_sample_ids=[r['sample_id'] for r in matched],
        prior_excluded_physical_pdf_sha256=sorted(excluded),
        clean_physical_pdf_sha256=sorted({r['pdf_sha256'] for r in clean}))
    indices_path = output_dir / 'selection_source_indices.json'
    indices_data = json_bytes(indices)
    stages = dict(all=population(rows), selected_at_least_2=population([r for r in rows if r['selected_page_count'] >= 2]),
                  excluding_T030_T032=population(new), excluding_T030_T032_selected_at_least_2=population(new2),
                  excluding_prior_pdfs_anomaly_pdfs_unannotated_selected_at_least_2=population(clean))
    summary = dict(schema_version=1, experiment='T033', status='CPU_INVENTORY_COMPLETE_NOT_AUTHENTICITY_VERIFIED',
        baseline=dict(baseline_id=contract['baseline_id'], experiment='T029', arm='s1c0p0', replica=1,
                      selected_pages='Ordered unique pages_for_qa from frozen effective baseline results'),
        source_indices=binding(indices_path, indices_data), inventory_code=source_files['inventory_code'],
        artifacts=artifact_bindings, stages=stages,
        exclusion=dict(rule='Exclude entire physical PDF SHA of both dev AND confirm in T030/T032; '
                           'require at least two selected pages; exclude known anomaly PDF SHA and unannotated tasks',
                       T030_cases=len(prior30), T030_physical_pdfs=len(sha30),
                       T032_cases=len(prior32), T032_physical_pdfs=len(sha32),
                       prior_physical_pdf_intersection=len(sha30 & sha32), prior_physical_pdf_union=len(excluded),
                       known_anomaly_doc_ids=sorted({r['doc_id'] for r in anomalies}),
                       anomaly_pdf_rule='All samples sharing an affected physical PDF, not only listed anomaly sample IDs'),
        cache_summary=cache_population(caches), nonrotated_cache_summary=cache_population(usable_caches),
        fixed_blind_probe=dict(
            assessed_cases=len(probe), assessed_physical_pdfs=len({r['pdf_sha256'] for r in probe}),
            table_overlap_cases=len(matched), table_overlap_physical_pdfs=len({r['pdf_sha256'] for r in matched}),
            table_overlap_strata=dict(Counter(r['group'] for r in matched)),
            table_overlap_page_pairs=sum(len(r['pairs']) for r in matched),
            continuation_marked_cases=sum(any(p['continuation_marker'] for p in r['pairs']) for r in matched),
            candidate_doc_ids=sorted({r['doc_id'] for r in matched}),
            unassessed_missing_cache_cases=len(missing_cache), unassessed_rotated_cache_cases=len(rotated),
            nonqualifying_cases_are_verified_negatives=False,
            rule=dict(normalization='Unicode NFKC then casefold', token_regex=r'[a-z][a-z0-9]+',
                min_token_length=3, stopwords=sorted(STOP), requires_table_body_on_both_pages=True,
                header_shared_tokens_ge=2, header_jaccard_ge=0.4,
                row_shared_tokens_ge=4, row_jaccard_ge=0.4, row_requires_shared_header_ge=1,
                qualify='header_hint OR row_hint', units_alone_qualify=False,
                unit_patterns=UNIT_PATTERNS, continuation_pattern=CONTINUATION_PATTERN,
                units_and_continuation='Reported only; no extra qualifying path',
                questions_used_by_matcher=False, thresholds_tuned_for_target_case_count=False)),
        original_layout_availability=dict(cases=len(clean),
            unique_selected_physical_pdf_pages=len(unique_layout),
            unique_middle_json_available=sum(r['exists'] for r in unique_layout.values()),
            cases_all_selected_pages_cached=sum(all(p['exists'] for p in r['pages']) for r in layout_rows),
            selected_page_count_distribution=dict(Counter(r['selected_page_count'] for r in clean)),
            inspected='Filesystem existence only; no content extraction or source-content hashing'),
        authenticity_gate=dict(required_cases=6, required_physical_pdfs=4,
            required_clear_natural_crosspage_errors=3, verified_cases=None,
            verified_physical_pdfs=None, verified_clear_natural_crosspage_errors=None,
            status='NOT_PASSED_NOT_ASSESSED_BY_THIS_BLIND_INVENTORY',
            static_hint_counts_are_not_verified_cases=True),
        activity=dict(pdf_parses=0, new_ocr=0, model_requests=0, judge_requests=0,
                      answer_fields_accessed=0, evidence_page_fields_accessed=0,
                      prediction_or_correctness_fields_accessed=0, original_mineru_contents_parsed=0),
        interpretation=[
            '173 cases/32 PDFs is input availability, not cross-page demand or a frozen confirmation cohort.',
            'Five cases/two PDFs are fixed coarse-cache hints, not the actual demand upper bound.',
            'Missing caches and rotated cases are unknown; unmatched coarse text is not verified absence.',
            'Multi is the frozen task category, not proof of a necessary cross-page relation.',
            'Old table/header/row/figure roles are coarse and have not been structurally verified here.',
            'The rule tests cached table-family text overlap; it does not cover general figure/legend alignment.',
            'Original MinerU geometry is available, but table blocks may lack structured HTML/cell text.',
            'Physical PDF hashes come from the frozen T029 resource index, without a fresh PDF rehash.',
            'Remaining PDFs are unexposed relative to T030/T032, not all historical MMLongBench development.',
            'First perform reviewed oracle feasibility diagnostics; expand original MinerU only if there is signal.',
        ],
        reproduce=dict(command='/home/yzx/doct/artifacts/envs/mpdoc/bin/python -m src.t033.inventory',
            output_policy='Byte-identical reruns accepted; differing outputs refused. Use fresh --output-dir and '
                          '--artifact-dir after intentional source changes.',
            dependencies='Python standard library, frozen source JSON/JSONL, existing region/layout caches'))
    outputs = {path: data for path, data in artifacts.values()}
    outputs[indices_path] = indices_data
    outputs[output_dir / 'inventory_summary.json'] = json_bytes(summary)
    write_checked(outputs)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repo-root', type=Path, default=ROOT)
    parser.add_argument('--output-dir', type=Path)
    parser.add_argument('--artifact-dir', type=Path, default=ART)
    parser.add_argument('--layout-root', type=Path, default=LAYOUT_ROOT)
    args = parser.parse_args()
    try:
        summary = inventory(args.repo_root, args.output_dir, args.artifact_dir, args.layout_root)
    except (OSError, ValueError, KeyError) as error:
        parser.exit(2, f'T033 inventory: {error}\n')
    print(json.dumps(dict(status=summary['status'], stages=summary['stages'],
                          fixed_blind_probe={k: summary['fixed_blind_probe'][k] for k in (
                              'assessed_cases', 'table_overlap_cases', 'table_overlap_physical_pdfs',
                              'table_overlap_page_pairs', 'unassessed_missing_cache_cases',
                              'unassessed_rotated_cache_cases')}, source_indices=summary['source_indices']),
                     ensure_ascii=False, sort_keys=True))


if __name__ == '__main__':
    main()
