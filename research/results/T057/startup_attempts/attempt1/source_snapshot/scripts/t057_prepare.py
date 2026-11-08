"""CPU-only, outcome-blind preparation for the fixed T057 development pilot.

Commands: select, prepare, verify. No model, retriever, judge or GPU is invoked.
Selection is persisted before the private source join. The generated truth file
is never reopened here; only the later standing judge should consume it.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ART = Path('/home/yzx/doct/artifacts/T057')
PUBLIC_POOL = Path('/home/yzx/doct/artifacts/T054/public_cases.jsonl')
PRIVATE_SOURCE = Path('/home/yzx/doct/artifacts/T045/cases.jsonl')
RETRIEVAL = ROOT / 'research/results/T053/retrieval.jsonl'
MINERU = Path('/home/yzx/doct/artifacts/DocLens/data/MMLongBenchDoc/documents')
SALT = 'T057/cohort/v1:'
SEED_BASE = 20261109
N_INTERFACE, N_FORMAL, TOP_K = 2, 24, 5
FORBIDDEN = {'answer', 'answer_format', 'evidence_pages', 'doc_type', 'group',
             'predicted_answer', 'prediction', 'score', 'accuracy', 'ground_truth'}


def encoded(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True,
                      separators=(',', ':'), allow_nan=False).encode()


def digest(value):
    return hashlib.sha256(encoded(value)).hexdigest()


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def rows(path):
    data = Path(path).read_bytes()
    if data and not data.endswith(b'\n'):
        raise ValueError(f'Incomplete JSONL: {path}')
    return [json.loads(line) for line in data.splitlines() if line.strip()]


def put_bytes(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if path.read_bytes() != data:
            raise ValueError(f'Refusing changed artifact: {path}')
    else:
        with path.open('xb') as stream:
            stream.write(data)


def put_json(path, value):
    put_bytes(path, encoded(value) + b'\n')


def put_jsonl(path, values):
    put_bytes(path, b''.join(encoded(value) + b'\n' for value in values))


def no_labels(value):
    if isinstance(value, dict):
        if FORBIDDEN.intersection(value):
            raise ValueError('Private or outcome field in public artifact')
        for item in value.values():
            no_labels(item)
    elif isinstance(value, list):
        for item in value:
            no_labels(item)


def selection_key(case):
    return hashlib.sha256((SALT + case['sample_id']).encode()).hexdigest()


def select_cases():
    pool = rows(PUBLIC_POOL)
    if (len(pool) != 166 or len({c['sample_id'] for c in pool}) != 166
            or sum(c['split'] == 'interface' for c in pool) != 6
            or sum(c['split'] == 'formal' for c in pool) != 160):
        raise ValueError('Expected the unchanged T045 6-interface/160-formal pool')
    for case in pool:
        no_labels(case)
        if set(case['input']) != {'doc_id', 'question'}:
            raise ValueError('Public input schema differs')
    interface_pool = [c for c in pool if c['split'] == 'interface']
    excluded = {c['pdf_sha256'] for c in interface_pool}
    chosen, seen = [], set()
    for case in sorted(interface_pool, key=lambda c: (selection_key(c), c['sample_id'])):
        if case['pdf_sha256'] in seen:
            continue
        chosen.append(case)
        seen.add(case['pdf_sha256'])
        if len(chosen) == N_INTERFACE:
            break
    seen = set(excluded)
    formal = []
    for case in sorted((c for c in pool if c['split'] == 'formal'),
                       key=lambda c: (selection_key(c), c['sample_id'])):
        if case['pdf_sha256'] in seen:
            continue
        formal.append(case)
        seen.add(case['pdf_sha256'])
        if len(formal) == N_FORMAL:
            break
    chosen += formal
    if len(chosen) != N_INTERFACE + N_FORMAL:
        raise ValueError('Insufficient unique PDFs; no cohort replacement')
    receipt = dict(
        experiment='T057', public_population=str(PUBLIC_POOL),
        public_population_sha256=sha(PUBLIC_POOL), selection_salt=SALT,
        sorting='SHA256(UTF8(selection_salt + sample_id)), ascending; sample_id tie-break',
        interface_rule='First two distinct physical PDFs among six fixed interface IDs',
        formal_rule='First 24 distinct physical PDFs among 160 fixed formal IDs; exclude every interface-pool physical PDF',
        excluded_interface_pool_pdf_sha256=sorted(excluded),
        selected=[dict(sample_id=c['sample_id'], split=c['split'],
                       pdf_sha256=c['pdf_sha256'], selection_sha256=selection_key(c))
                  for c in chosen],
        cohort_frozen_before_private_join=True,
        selection_uses_only_sample_id_split_and_pdf_identity=True,
        used_question_content_for_selection=False,
        used_reference_pages_or_historical_outcomes_for_selection=False,
        historical_exposure='Previously exposed MMLongBench development cohort; not independent confirmation',
        exposure_disclosure={
            'event': 'Initial schema probe printed the first T045 interface input, including its old answer and reference-page fields, before this script was written.',
            'sample_id': 'mmlb-0681',
            'impact': 'No such fields enter the fixed SHA selection, ranking, resource choice or public packets; no selection replacement. The benchmark was already historically exposed.',
            'independent_confirmation_claim': False},
        missing_resource_policy='Keep selected identity and stop with a technical issue; never replace a case',
    )
    return chosen, receipt


def select():
    chosen, receipt = select_cases()
    put_json(ART / 'selection.json', receipt)
    print(json.dumps({'selected': len(chosen), 'interface': N_INTERFACE,
                      'formal': N_FORMAL, 'selection': str(ART / 'selection.json')}))


class Resources:
    def __init__(self):
        self.hashes = {}

    def file(self, path, expected=None):
        path = Path(path).resolve(strict=True)
        key = str(path)
        if key not in self.hashes:
            self.hashes[key] = sha(path)
        actual = self.hashes[key]
        if expected is not None and expected != actual:
            raise ValueError(f'Source identity changed: {path}')
        return {'path': key, 'sha256': actual}


def build_document(case, safe_metadata, resources):
    import pymupdf
    pdf = resources.file(case['pdf_path'], case['pdf_sha256'])
    with pymupdf.open(pdf['path']) as document:
        count = len(document)
    stem = Path(case['input']['doc_id']).stem
    root = MINERU / stem
    pages = []
    for page in range(1, count + 1):
        directory = root / f'MinerU_Page{page}'
        markdown = resources.file(directory / f'{page}.md')
        content = resources.file(directory / f'{page}_content_list.json')
        figures = [resources.file(p) for p in sorted((directory / 'images').glob('*'))
                   if p.is_file()]
        for target in re.findall(r'!\[[^\]]*\]\(([^)]+)\)',
                                 Path(markdown['path']).read_text()):
            target = target.strip().strip('<>')
            if target.startswith(('http://', 'https://', 'data:')):
                raise ValueError(f'External Markdown image is not a frozen local resource: {stem}/{page}')
            resources.file(directory / target)
        pages.append(dict(page=page, markdown=markdown, content_list=content,
                          figures=figures))
    summary = resources.file(safe_metadata['summary_path'], safe_metadata['summary_sha256'])
    return dict(doc_id=case['input']['doc_id'], pdf=pdf, total_pages=count,
                mineru_root=str(root), mineru_pages=pages, doclens_summary=summary,
                summary_role='Existing question-independent Qwen3.5-9B document summary; not a historical prediction',
                historical_mineru_and_summary_compute_cost='unknown; reused and not claimed free')


def render_packet(case, retrieval, document, resources):
    import pymupdf
    from PIL import Image
    sid = case['sample_id']
    if (retrieval['doc_id'] != case['input']['doc_id']
            or retrieval['question'] != case['input']['question']
            or retrieval['question_sha256'] != digest(case['input']['question'])
            or retrieval['pdf_sha256'] != case['pdf_sha256']
            or retrieval['total_pages'] != document['total_pages']):
        raise ValueError(f'Retrieval/source identity differs: {sid}')
    pages = retrieval['fixed_ranked_pages'][:TOP_K]
    if (len(pages) != TOP_K or len(set(pages)) != TOP_K
            or any(type(p) is not int or not 1 <= p <= document['total_pages'] for p in pages)
            or retrieval['arms']['fixed5']['pages'] != pages):
        raise ValueError(f'Invalid fixed MaxSim top5: {sid}')
    directory = ART / 'packets' / sid
    page_entries, baseline = [], []
    with pymupdf.open(case['pdf_path']) as opened:
        for rank, physical in enumerate(pages, 1):
            page = opened[physical - 1]
            original = directory / f'p{physical}.png'
            put_bytes(original, page.get_pixmap(dpi=150, alpha=False).tobytes('png'))
            with Image.open(original) as image:
                original_size = list(image.size)
                resized = image.convert('RGB')
                resized.thumbnail((1024, 1024), Image.Resampling.LANCZOS)
                small_size = list(resized.size)
                buffer = io.BytesIO()
                resized.save(buffer, format='PNG')
            small = directory / f'p{physical}_max1024.png'
            put_bytes(small, buffer.getvalue())
            native = page.get_text('text')
            native_path = directory / f'p{physical}.native.txt'
            put_bytes(native_path, native.encode())
            words = [dict(id=f'p{physical}w{i}', text=w[4],
                          bbox=[round(v, 4) for v in w[:4]])
                     for i, w in enumerate(page.get_text('words'))]
            word_path = directory / f'p{physical}.words.json'
            put_json(word_path, words)
            mineru = document['mineru_pages'][physical - 1]
            md = Path(mineru['markdown']['path']).read_text()
            baseline.extend([f'PHYSICAL PAGE {physical} (MaxSim rank {rank})',
                             'NATIVE PDF TEXT', native, 'MINERU PAGE MARKDOWN', md])
            page_entries.append(dict(
                page=physical, retrieval_rank=rank,
                width=page.rect.width, height=page.rect.height,
                image=str(original), image_sha256=sha(original),
                image_size=original_size, image_dpi=150,
                image_max1024=str(small), image_max1024_sha256=sha(small),
                image_max1024_size=small_size,
                native_text=resources.file(native_path), native_words=resources.file(word_path),
                native_word_count=len(words), mineru=mineru))
    baseline_path = directory / 'baseline_text.txt'
    put_bytes(baseline_path, ('\n\n'.join(baseline) + '\n').encode())
    packet = dict(sample_id=sid, split=case['split'], input=case['input'],
                  pdf_path=case['pdf_path'], pdf_sha256=case['pdf_sha256'],
                  physical_page_numbering='one-based', page_order='fixed MaxSim relevance order',
                  page_pool=pages, pages=page_entries, baseline_text=resources.file(baseline_path),
                  reference_pages_used=False, manual_transcription_used=False,
                  resize='RGB, preserve aspect ratio, max dimension 1024, no upsampling, Pillow LANCZOS')
    no_labels(packet)
    packet_path = directory / 'source.json'
    put_json(packet_path, packet)
    return pages, packet_path


def prepare():
    chosen, receipt = select_cases()
    put_json(ART / 'selection.json', receipt)  # Commit selection before any private join.
    retrieval = {r['sample_id']: r for r in rows(RETRIEVAL)}
    # Mechanical projection only: labels are not inspected, logged, or used by
    # selection/resources. The selected official inputs are copied at the end.
    private_source = {r['sample_id']: r for r in rows(PRIVATE_SOURCE)}
    resources = Resources()
    documents, public, private = {}, [], []
    for case in chosen:
        sid = case['sample_id']
        source = private_source[sid]
        if ({k: source['input'][k] for k in ('doc_id', 'question')} != case['input']
                or source['pdf_sha256'] != case['pdf_sha256']
                or source['split'] != case['split']):
            raise ValueError(f'Private projection identity differs: {sid}')
        document = build_document(case, {k: source[k] for k in ('summary_path', 'summary_sha256')}, resources)
        documents[case['input']['doc_id']] = document
        pages, packet_path = render_packet(case, retrieval[sid], document, resources)
        row = dict(sample_id=sid, dataset_index=source['dataset_index'], split=case['split'],
                   seed=SEED_BASE + source['dataset_index'], input=case['input'],
                   pdf_sha256=case['pdf_sha256'], pdf_path=case['pdf_path'],
                   question_sha256=digest(case['input']['question']), total_pages=document['total_pages'],
                   pages=pages, packet_path=str(packet_path), packet_sha256=sha(packet_path),
                   retrieval_record_sha256=digest(retrieval[sid]),
                   document_manifest=str(ART / 'doclens_resources.json'))
        no_labels(row)
        public.append(row)
        private.append({**row, 'input': source['input']})
    put_jsonl(ART / 'public_cases.jsonl', public)
    put_json(ART / 'doclens_resources.json', dict(
        documents=documents, purpose='Full native DocLens resource map, separate from fixed top5 arm inputs',
        contains_historical_predictions=False, contains_reference_answers=False))
    # Truth is isolated and must not enter any public resource manifest.
    put_jsonl(ART / 'private' / 'private_truth.jsonl', private)
    put_json(ART / 'private' / 'truth_receipt.json', dict(
        source=str(PRIVATE_SOURCE), source_sha256=sha(PRIVATE_SOURCE),
        truth_path=str(ART / 'private' / 'private_truth.jsonl'),
        truth_sha256=sha(ART / 'private' / 'private_truth.jsonl'),
        official_input_copied_without_format_repair=True,
        intended_reader='standing judge only after generation terminal'))
    public_files = {}
    for path in sorted((ART / 'packets').rglob('*')):
        if path.is_file():
            public_files[str(path)] = sha(path)
    for path in [ART / 'selection.json', ART / 'public_cases.jsonl', ART / 'doclens_resources.json']:
        public_files[str(path)] = sha(path)
    put_json(ART / 'manifest.json', dict(
        experiment='T057', script_path=str(Path(__file__).resolve()), script_sha256=sha(__file__),
        retrieval_path=str(RETRIEVAL), retrieval_sha256=sha(RETRIEVAL),
        public_pool_path=str(PUBLIC_POOL), public_pool_sha256=sha(PUBLIC_POOL),
        generated_public_files=public_files,
        original_resource_files={p: h for p, h in resources.hashes.items()
                                 if not Path(p).is_relative_to(ART)},
        cases=len(public), interface=N_INTERFACE, formal=N_FORMAL, top_k=TOP_K,
        documents=len(documents), source_pages=sum(d['total_pages'] for d in documents.values()),
        rendered_original_pages=sum(len(c['pages']) for c in public),
        original_dpi=150, thumbnail_max_dimension=1024,
        historical_exposure='development; not independent confirmation',
        model_calls=0, retrieval_calls=0, judge_calls=0, gpu_started=False))
    verify()


def verify():
    from PIL import Image
    manifest = json.loads((ART / 'manifest.json').read_text())
    chosen, expected_selection = select_cases()
    if json.loads((ART / 'selection.json').read_text()) != expected_selection:
        raise ValueError('Selection differs from fixed public-only rule')
    no_labels(manifest)
    resources = Resources()
    for group in ('generated_public_files', 'original_resource_files'):
        for path, expected in manifest[group].items():
            resources.file(path, expected)
            if '/private/' in path or path == str(PRIVATE_SOURCE):
                raise ValueError('Private data in public manifest')
    for path_key, hash_key in [('script_path', 'script_sha256'), ('retrieval_path', 'retrieval_sha256'),
                               ('public_pool_path', 'public_pool_sha256')]:
        resources.file(manifest[path_key], manifest[hash_key])
    cases = rows(ART / 'public_cases.jsonl')
    if [c['sample_id'] for c in cases] != [c['sample_id'] for c in chosen]:
        raise ValueError('Public case order differs')
    if len({c['pdf_sha256'] for c in cases}) != len(cases):
        raise ValueError('Duplicate physical PDF in cohort')
    retrieval = {r['sample_id']: r for r in rows(RETRIEVAL)}
    inspected = native_empty = 0
    for case, selected in zip(cases, chosen):
        no_labels(case)
        if set(case['input']) != {'doc_id', 'question'} or case['input'] != selected['input']:
            raise ValueError('Public input differs')
        resources.file(case['pdf_path'], case['pdf_sha256'])
        resources.file(case['packet_path'], case['packet_sha256'])
        rank = retrieval[case['sample_id']]
        if (digest(rank) != case['retrieval_record_sha256']
                or rank['fixed_ranked_pages'][:TOP_K] != case['pages']):
            raise ValueError('Fixed MaxSim page pool changed')
        packet = json.loads(Path(case['packet_path']).read_text())
        no_labels(packet)
        if packet['page_pool'] != case['pages'] or [p['page'] for p in packet['pages']] != case['pages']:
            raise ValueError('Packet page pool differs')
        for page in packet['pages']:
            with Image.open(page['image']) as image:
                image.load()
                if list(image.size) != page['image_size']:
                    raise ValueError('Original PNG dimensions differ')
            with Image.open(page['image_max1024']) as image:
                image.load()
                if list(image.size) != page['image_max1024_size'] or max(image.size) > 1024:
                    raise ValueError('Thumbnail dimensions differ')
            if page['native_word_count'] == 0:
                native_empty += 1
            inspected += 1
    no_labels(json.loads((ART / 'doclens_resources.json').read_text()))
    receipt = dict(status='passed', cases=len(cases), distinct_pdfs=len(cases),
                   original_and_thumbnail_pairs_checked=inspected,
                   selected_pages_with_no_native_words=native_empty,
                   fixed_maxsim_top5_verified=True, no_reference_pages_in_selection_or_packets=True,
                   private_truth_reopened=False, source_resource_hashes_checked=len(resources.hashes),
                   manifest_sha256=sha(ART / 'manifest.json'), model_calls=0, gpu_started=False)
    put_json(ART / 'cpu_check.json', receipt)
    print(json.dumps(receipt, sort_keys=True))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=['select', 'prepare', 'verify'])
    args = parser.parse_args()
    try:
        {'select': select, 'prepare': prepare, 'verify': verify}[args.command]()
    except Exception as error:
        # Preserve cohort identity and explicitly stop; no sample replacement.
        ART.mkdir(parents=True, exist_ok=True)
        issue = dict(status='technical_issue', command=args.command,
                     error_type=type(error).__name__, detail=str(error),
                     cohort_replaced=False, model_calls=0, gpu_started=False)
        path = ART / ('technical_issue_' + digest(issue)[:12] + '.json')
        put_json(path, issue)
        raise


if __name__ == '__main__':
    main()
