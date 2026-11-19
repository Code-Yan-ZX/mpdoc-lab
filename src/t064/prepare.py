"""Prepare all 1,091 public identities and every original physical PDF page.

    PYTHON -m src.t064.prepare --execute --workers 4

No score, answer or evidence annotation selects cases or pages. Immutable
per-document receipts support CPU preparation recovery. T063's 200-DPI PNGs
are reused by verified references; neither prior experiment nor dataset files
are modified. Private truth is opened only after all public preparation.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
import fcntl
import json
import multiprocessing
import os
from pathlib import Path
import time
from copy import deepcopy

from .common import ART, OUT, PLAN, digest, encoded, rows, sha

SOURCE_PUBLIC = Path('/home/yzx/doct/artifacts/T053/public_cases.jsonl')
SOURCE_TRUTH = Path('/home/yzx/doct/artifacts/T053/cases.jsonl')
REUSE_PUBLIC = Path('/home/yzx/doct/artifacts/T063/public_cases.jsonl')
SOURCE_DECISION = OUT / 'source_decision.json'
EXPECTED_QUESTIONS = 1091
DEFAULT_DPI = 200
INITIAL_RESCALE = .25
KNOWN_ALIAS_ISSUE_DOC_IDS = frozenset({'mi_phone.pdf'})


def source_decision(public_sha):
    """Only a durable root decision may change this experiment's PDF source."""
    decision = json.loads(SOURCE_DECISION.read_text())
    if (decision.get('experiment') != 'T064' or decision.get('approved') is not True
            or decision.get('source_public_sha256') != public_sha
            or not isinstance(decision.get('overrides'), dict)):
        raise ValueError('Missing/foreign/unapproved T064 source decision')
    for doc_id, override in decision['overrides'].items():
        if (not isinstance(doc_id, str) or not isinstance(override, dict)
                or not Path(override.get('pdf_path', '')).is_absolute()
                or not isinstance(override.get('pdf_sha256'), str)
                or type(override.get('n_pages')) is not int or override['n_pages'] < 1):
            raise ValueError('Invalid T064 independent source override')
        if sha(override['pdf_path']) != override['pdf_sha256']:
            raise ValueError('Corrected source bytes differ from decision')
    return decision, sha(SOURCE_DECISION)


def apply_overrides(public, decision):
    available = {c['input']['doc_id'] for c in public}
    if not set(decision['overrides']) <= available:
        raise ValueError('Source decision refers to absent document identities')
    effective = []
    for original in public:
        case = dict(original, _t064_original_public=original)
        override = decision['overrides'].get(original['input']['doc_id'])
        if override is not None:
            case.update(pdf_path=override['pdf_path'], pdf_sha256=override['pdf_sha256'],
                        total_pages=override['n_pages'], _t064_source_override=override)
        effective.append(case)
    return effective


def write_once(path, records, *, jsonl=False):
    """Atomic create or exact-byte recovery, never overwrite an existing file."""
    path = Path(path)
    data = b''.join(encoded(r) + b'\n' for r in records) if jsonl else encoded(records) + b'\n'
    if path.exists():
        if path.read_bytes() != data:
            raise ValueError('Existing preparation artifact differs: ' + str(path))
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f'.{os.getpid()}.tmp')
    try:
        with temporary.open('xb') as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        os.link(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def inventory(public):
    """Whitelist the existing complete public cohort; inspect no private label."""
    if (len(public) != EXPECTED_QUESTIONS or len({c['sample_id'] for c in public}) != EXPECTED_QUESTIONS
            or sorted(c['dataset_index'] for c in public) != list(range(EXPECTED_QUESTIONS))):
        raise ValueError('Expected all original 1091 unique identities and dataset indices')
    by_sha, doc_ids = defaultdict(list), {}
    for case in public:
        inp = case.get('input')
        if not isinstance(inp, dict) or set(inp) != {'doc_id', 'question'}:
            raise ValueError('Source public input must contain only doc_id and question')
        if case['split'] != 'formal' or type(case['total_pages']) is not int or case['total_pages'] < 1:
            raise ValueError('Unexpected source split or physical page count')
        if case['sample_id'] != f"mmlb-{case['dataset_index']:04d}":
            raise ValueError('Source dataset-index/sample-ID mapping differs')
        path = Path(case['pdf_path'])
        if not path.is_absolute():
            raise ValueError('Expected absolute original PDF path')
        doc_id = inp['doc_id']
        current = (str(path), case['pdf_sha256'], case['total_pages'])
        if doc_id in doc_ids and doc_ids[doc_id] != current:
            raise ValueError('One source document name has conflicting identity')
        doc_ids[doc_id] = current
        by_sha[case['pdf_sha256']].append(case)
    documents = []
    for pdf_sha, cases in sorted(by_sha.items()):
        if len({c['total_pages'] for c in cases}) != 1:
            raise ValueError('One physical PDF has conflicting page counts')
        paths = sorted({c['pdf_path'] for c in cases})
        aliases = sorted({c['input']['doc_id'] for c in cases})
        # Every name/path is checked, including inherited byte-identical aliases.
        for path in paths:
            if sha(path) != pdf_sha:
                raise ValueError('Original public PDF SHA changed: ' + path)
        unresolved = {c['input']['doc_id'] for c in cases if not c.get('_t064_source_override')}
        documents.append(dict(pdf_sha256=pdf_sha, canonical_pdf_path=paths[0],
            source_paths=paths, doc_ids=aliases, n_pages=cases[0]['total_pages'],
            sample_ids=sorted(c['sample_id'] for c in cases),
            source_known_alias_issue=bool(KNOWN_ALIAS_ISSUE_DOC_IDS.intersection(unresolved)),
            source_alias_issue_doc_ids=sorted(KNOWN_ALIAS_ISSUE_DOC_IDS.intersection(unresolved))))
    return documents


def reuse_inventory(records, documents, dpi):
    available = {d['pdf_sha256']: d for d in documents}
    by_sha = {}
    for case in records:
        pdf_sha = case['pdf_sha256']
        if pdf_sha not in available:
            continue
        if (case.get('source_render_dpi') != dpi or case.get('preparation_status') != 'complete'
                or case['n_pages'] != available[pdf_sha]['n_pages']
                or case['selected_pages'] != list(range(1, case['n_pages'] + 1))):
            raise ValueError('T063 reuse does not match full physical PDF and requested DPI')
        if pdf_sha in by_sha and by_sha[pdf_sha]['pages'] != case['pages']:
            raise ValueError('Conflicting prior PNG set for one physical PDF')
        by_sha[pdf_sha] = case
    return by_sha


def verify_pages(document):
    """Verify every recorded PNG, physical slot, DPI and decoded image size."""
    from PIL import Image
    pages, n = document['pages'], document['n_pages']
    if len(pages) != n or [p['page'] for p in pages] != list(range(1, n + 1)):
        raise ValueError('Page inventory drops or reorders physical slots')
    for page in pages:
        if page['render_status'] != 'complete':
            continue
        if page['dpi'] != document['source_render_dpi'] or sha(page['path']) != page['sha256']:
            raise ValueError('Prepared page bytes or DPI changed: ' + page['path'])
        with Image.open(page['path']) as image:
            if image.size != (page['width'], page['height']) or image.mode != 'RGB':
                raise ValueError('Prepared PNG size/mode differs: ' + page['path'])
        if page['pixels'] != page['width'] * page['height']:
            raise ValueError('Prepared PNG pixel count differs')


def render_document(document, *, dpi=DEFAULT_DPI, art=ART, reuse=None):
    """Render/cache one SHA once, with durable identity before any PNG write."""
    import fitz
    art = Path(art)
    receipt_path = art / 'document_receipts' / (document['pdf_sha256'] + '.json')
    identity = dict(schema=1, experiment='T064', document=document, source_render_dpi=dpi,
                    render_engine='PyMuPDF', render_engine_version=fitz.VersionBind,
                    alpha=False, colorspace='RGB', physical_page_order='1-based ascending, all pages')
    if receipt_path.exists():
        old = json.loads(receipt_path.read_text())
        if old.get('identity') != identity:
            # A corrected source can split an inherited alias group. Preserve
            # the original receipt and all PNGs; only metadata gets a new receipt.
            previous = old.get('identity', {})
            if (any(previous.get(k) != identity[k] for k in identity if k != 'document')
                    or old.get('pdf_sha256') != document['pdf_sha256'] or old.get('n_pages') != document['n_pages']):
                raise ValueError('Cached document source/render identity differs')
            verify_pages(old)
            revised = receipt_path.with_name(document['pdf_sha256'] + '.' + digest(identity)[:16] + '.json')
            if revised.exists():
                result = json.loads(revised.read_text())
                if result.get('identity') != identity:
                    raise ValueError('Revised document receipt identity differs')
                verify_pages(result)
                return result
            result = dict(old, **document)
            result.update(identity=identity, document_receipt_path=str(revised), newly_rendered_pages=0,
                recovered_page_files=0, render_seconds=0, started_unix=time.time(), finished_unix=time.time(),
                reused_from=dict(experiment='T064_pre_correction', receipt_path=str(receipt_path),
                                 receipt_sha256=sha(receipt_path), image_files_modified=False))
            write_once(revised, result)
            return result
        verify_pages(old)
        return old
    begun, started = time.monotonic(), time.time()
    n = document['n_pages']
    image_dir = art / 'images' / document['pdf_sha256']
    pages = [dict(page=i, path=str(image_dir / f'p{i:04d}.png'), sha256=None,
                  width=None, height=None, pixels=None, dpi=dpi, render_status='not_attempted')
             for i in range(1, n + 1)]
    errors, warnings = [], []
    if reuse is not None:
        result = dict(document, pages=reuse['pages'], source_render_dpi=dpi,
            preparation_status='complete', rendered_pages=n, render_errors=[],
            native_render_warnings=reuse.get('native_render_warnings', []),
            reused_from=dict(experiment='T063', public_path=str(REUSE_PUBLIC),
                             source_case_sha256=digest(reuse), image_files_modified=False),
            newly_rendered_pages=0, recovered_page_files=0)
        verify_pages(result)
    else:
        start_path = art / 'document_starts' / (document['pdf_sha256'] + '.json')
        if start_path.exists():
            old_start = json.loads(start_path.read_text())
            if old_start.get('identity') != identity:
                raise ValueError('Partial document render has different source/settings')
        else:
            if image_dir.exists() and any(image_dir.glob('p*.png')):
                raise ValueError('Unattested existing image files require inspection')
            write_once(start_path, dict(identity=identity, started_unix=started))
        recovered = 0
        fitz.TOOLS.reset_mupdf_warnings()
        fitz.TOOLS.mupdf_display_errors(False)
        fitz.TOOLS.mupdf_display_warnings(False)
        try:
            pdf_path = document['canonical_pdf_path']
            if sha(pdf_path) != document['pdf_sha256']:
                raise ValueError('Original physical PDF SHA differs')
            with fitz.open(pdf_path) as pdf:
                if len(pdf) != n:
                    raise ValueError('Original physical page count differs')
                image_dir.mkdir(parents=True, exist_ok=True)
                for index, record in enumerate(pages):
                    path = Path(record['path'])
                    temporary = path.with_name(path.name + f'.{os.getpid()}.tmp.png')
                    try:
                        pixmap = pdf[index].get_pixmap(matrix=fitz.Matrix(dpi / 72, dpi / 72),
                                                       alpha=False, colorspace=fitz.csRGB)
                        pixmap.save(temporary)
                        expected_sha = sha(temporary)
                        if path.exists():
                            # Recovery checks a freshly rendered byte-identical page;
                            # an orphan PNG is never trusted from its filename alone.
                            if sha(path) != expected_sha:
                                raise ValueError('Partial PNG differs from original re-render')
                            recovered += 1
                        else:
                            os.link(temporary, path)
                        record.update(sha256=expected_sha, width=pixmap.width, height=pixmap.height,
                                      pixels=pixmap.width * pixmap.height, render_status='complete')
                        del pixmap
                    except Exception as exc:
                        record.update(render_status='failed', error=dict(type=type(exc).__name__, message=str(exc)))
                        errors.append(dict(page=index + 1, **record['error']))
                    finally:
                        temporary.unlink(missing_ok=True)
                    native = fitz.TOOLS.mupdf_warnings(reset=True)
                    if native:
                        warnings.append(dict(page=index + 1, message=native))
        except Exception as exc:
            errors.append(dict(page=None, type=type(exc).__name__, message=str(exc)))
            for record in pages:
                if record['render_status'] == 'not_attempted':
                    record['render_status'] = 'unavailable'
        complete = sum(p['render_status'] == 'complete' for p in pages)
        result = dict(document, pages=pages, source_render_dpi=dpi,
            preparation_status='complete' if complete == n and not errors else 'failed',
            rendered_pages=complete, render_errors=errors, native_render_warnings=warnings,
            reused_from=None, newly_rendered_pages=complete - recovered, recovered_page_files=recovered)
    result.update(identity=identity, source_pdf_sha256=document['pdf_sha256'],
        started_unix=started, finished_unix=time.time(), render_seconds=time.monotonic() - begun,
        image_paths=[p['path'] for p in result['pages']], document_receipt_path=str(receipt_path),
        replacement_allowed=False)
    write_once(receipt_path, result)
    return result


def _render_job(arguments):
    document, dpi, art, reuse = arguments
    return render_document(document, dpi=dpi, art=art, reuse=reuse)


def public_case(original, document, exposure):
    """Public reader schema intentionally excludes answers, groups and evidence."""
    inp = original['input']
    previous = original.get('_t064_original_public', original)
    override = original.get('_t064_source_override')
    return dict(sample_id=original['sample_id'], dataset_index=original['dataset_index'], split='formal',
        doc_id=inp['doc_id'], question=inp['question'], pdf_sha256=original['pdf_sha256'],
        n_pages=original['total_pages'], pdf_path=original['pdf_path'],
        source_public_path=str(SOURCE_PUBLIC), source_public_case_sha256=digest(previous),
        source_original_pdf_path=previous['pdf_path'], source_original_pdf_sha256=previous['pdf_sha256'],
        source_original_n_pages=previous['total_pages'], source_correction=override,
        source_pdf_sha256=document['source_pdf_sha256'],
        selected_pages=list(range(1, original['total_pages'] + 1)),
        image_paths=document['image_paths'], pages=document['pages'], source_render_dpi=document['source_render_dpi'],
        initial_rescale=INITIAL_RESCALE, page_order='all physical PDF pages, 1-based, ascending; no truncation or subsampling',
        preparation_status=document['preparation_status'], rendered_pages=document['rendered_pages'],
        render_errors=document['render_errors'], native_render_warnings=document['native_render_warnings'],
        render_seconds=document['render_seconds'], document_receipt_path=document['document_receipt_path'],
        author_encoding_status='pending_cpu_check', replacement_allowed=False,
        t063_exposure=exposure, source_alias_group=document['doc_ids'],
        source_known_alias_issue=inp['doc_id'] in KNOWN_ALIAS_ISSUE_DOC_IDS and override is None,
        source_known_alias_issue_corrected=inp['doc_id'] in KNOWN_ALIAS_ISSUE_DOC_IDS and override is not None)


def prepare(*, dpi=DEFAULT_DPI, workers=4):
    if type(dpi) is not int or dpi != DEFAULT_DPI:
        raise ValueError('The full T064 author-source preparation uses exactly 200 DPI')
    if type(workers) is not int or not 1 <= workers <= 8:
        raise ValueError('CPU PDF workers must be between 1 and 8')
    OUT.mkdir(parents=True, exist_ok=True)
    ART.mkdir(parents=True, exist_ok=True)
    with (ART / '.prepare.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        selection_path = OUT / 'selection.json'
        if selection_path.exists():
            old = json.loads(selection_path.read_text())
            if old.get('source_render_dpi') != dpi:
                raise ValueError('Prepared DPI differs')
            for mapping in (old['public_manifest'], old['private_manifest']):
                if any(sha(name) != expected for name, expected in mapping.items()):
                    raise ValueError('Prepared T064 input changed')
            return old
        if PLAN.exists():
            raise ValueError('Frozen T064 plan forbids new preparation')
        started, begun = time.time(), time.monotonic()
        source_public_sha, reuse_public_sha = sha(SOURCE_PUBLIC), sha(REUSE_PUBLIC)
        decision, decision_sha = source_decision(source_public_sha)
        originals = apply_overrides(sorted(rows(SOURCE_PUBLIC), key=lambda c: c['dataset_index']), decision)
        documents = inventory(originals)
        reuse_records = rows(REUSE_PUBLIC)
        reusable = reuse_inventory(reuse_records, documents, dpi)
        exposures = {c['sample_id']: c['split'] for c in reuse_records}
        prepared = {}
        arguments = [(doc, dpi, str(ART), reusable.get(doc['pdf_sha256'])) for doc in documents]
        if workers == 1:
            jobs = map(_render_job, arguments)
            for document in jobs:
                prepared[document['pdf_sha256']] = document
                print(json.dumps(dict(event='document_prepared', complete_documents=len(prepared), total_documents=len(documents),
                    pdf_sha256=document['pdf_sha256'], n_pages=document['n_pages'], status=document['preparation_status'],
                    reused=document['reused_from'] is not None), ensure_ascii=False), flush=True)
        else:
            with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context('spawn')) as pool:
                futures = [pool.submit(_render_job, arg) for arg in arguments]
                for future in as_completed(futures):
                    document = future.result()
                    prepared[document['pdf_sha256']] = document
                    print(json.dumps(dict(event='document_prepared', complete_documents=len(prepared), total_documents=len(documents),
                        pdf_sha256=document['pdf_sha256'], n_pages=document['n_pages'], status=document['preparation_status'],
                        reused=document['reused_from'] is not None), ensure_ascii=False), flush=True)
        ordered = [prepared[d['pdf_sha256']] for d in documents]
        cases = [public_case(c, prepared[c['pdf_sha256']], exposures.get(c['sample_id'])) for c in originals]
        public_path, documents_path, truth_path = ART / 'public_cases.jsonl', ART / 'documents.jsonl', ART / 'private/truth.jsonl'
        if sha(SOURCE_PUBLIC) != source_public_sha or sha(REUSE_PUBLIC) != reuse_public_sha or sha(SOURCE_DECISION) != decision_sha:
            raise ValueError('Source inventory/decision changed before public publication')
        write_once(documents_path, ordered, jsonl=True)
        write_once(public_path, cases, jsonl=True)
        # The complete public cohort and all physical-page choices are durable
        # before private answer/evidence data is opened for identity matching.
        source_truth_sha = sha(SOURCE_TRUTH)
        private = rows(SOURCE_TRUTH)
        truth = {c['sample_id']: c for c in private}
        if len(private) != EXPECTED_QUESTIONS or len(truth) != EXPECTED_QUESTIONS:
            raise ValueError('Private full-cohort identity count differs')
        for case in cases:
            row = truth.get(case['sample_id'])
            if (row is None or row['dataset_index'] != case['dataset_index'] or row['split'] != 'formal'
                    or row['pdf_sha256'] != case['source_original_pdf_sha256'] or row['input']['doc_id'] != case['doc_id']
                    or row['input']['question'] != case['question']):
                raise ValueError('Prepared public/private identity differs')
        corrected_truth = []
        for case in cases:
            row = deepcopy(truth[case['sample_id']])
            if case['source_correction'] is not None:
                row.update(pdf_path=case['pdf_path'], pdf_sha256=case['pdf_sha256'], total_pages=case['n_pages'],
                    source_original_pdf_path=case['source_original_pdf_path'],
                    source_original_pdf_sha256=case['source_original_pdf_sha256'],
                    source_original_n_pages=case['source_original_n_pages'], source_correction=case['source_correction'])
            corrected_truth.append(row)
        if sha(SOURCE_TRUTH) != source_truth_sha:
            raise ValueError('Private source changed during identity matching')
        write_once(truth_path, corrected_truth, jsonl=True)
        if sha(SOURCE_PUBLIC) != source_public_sha or sha(REUSE_PUBLIC) != reuse_public_sha or sha(SOURCE_DECISION) != decision_sha:
            raise ValueError('Public source inventory changed during preparation')
        manifest = {str(SOURCE_PUBLIC): source_public_sha, str(REUSE_PUBLIC): reuse_public_sha,
                    str(SOURCE_DECISION): decision_sha,
                    str(public_path): sha(public_path), str(documents_path): sha(documents_path)}
        for case in cases:
            manifest[case['source_original_pdf_path']] = case['source_original_pdf_sha256']
        for document in ordered:
            manifest[document['document_receipt_path']] = sha(document['document_receipt_path'])
            previous_receipt = (document['reused_from'] or {}).get('receipt_path')
            if previous_receipt:
                expected = document['reused_from']['receipt_sha256']
                if sha(previous_receipt) != expected:
                    raise ValueError('Pre-correction receipt changed')
                manifest[previous_receipt] = expected
            for path in document['source_paths']:
                manifest[path] = document['pdf_sha256']
            for page in document['pages']:
                if page['render_status'] == 'complete':
                    manifest[page['path']] = page['sha256']
        alias_groups = [dict(pdf_sha256=d['pdf_sha256'], doc_ids=d['doc_ids'], source_known_alias_issue=d['source_known_alias_issue'],
                             source_alias_issue_doc_ids=d['source_alias_issue_doc_ids']) for d in ordered if len(d['doc_ids']) > 1]
        selection = dict(experiment='T064', source_public_path=str(SOURCE_PUBLIC), public_cases_path=str(public_path),
            truth_path=str(truth_path), documents_path=str(documents_path), source_render_dpi=dpi,
            initial_rescale=INITIAL_RESCALE, counts=dict(Counter(c['split'] for c in cases)), questions=len(cases),
            document_ids=len({c['doc_id'] for c in cases}), physical_pdfs=len(ordered),
            unique_physical_pages=sum(d['n_pages'] for d in ordered),
            question_page_exposures=sum(c['n_pages'] for c in cases), max_pages=max(c['n_pages'] for c in cases),
            reused_documents=sum(d['reused_from'] is not None for d in ordered),
            reused_pages=sum(d['n_pages'] for d in ordered if d['reused_from'] is not None),
            reused_t063_documents=sum((d['reused_from'] or {}).get('experiment') == 'T063' for d in ordered),
            reused_t063_pages=sum(d['n_pages'] for d in ordered if (d['reused_from'] or {}).get('experiment') == 'T063'),
            newly_rendered_pages=sum(d['newly_rendered_pages'] for d in ordered),
            t063_exposure_counts=dict(Counter(c['t063_exposure'] or 'none' for c in cases)),
            source_aliases=alias_groups, known_alias_issue_doc_ids=sorted(KNOWN_ALIAS_ISSUE_DOC_IDS),
            source_decision_path=str(SOURCE_DECISION), source_decision_sha256=decision_sha,
            source_overrides=decision['overrides'],
            corrected_source_cases=[c['sample_id'] for c in cases if c['source_correction'] is not None],
            source_policy='Preserve every original identity; apply only explicit T064 independent official-source corrections in the frozen source decision, leaving T053/T063 and dataset files unchanged.',
            selection='All 1091 original public identities in dataset-index order; every case is formal, including all T063-exposed identities. No historical scores or answer/evidence annotations select cases or pages.',
            public_manifest=manifest, private_manifest={str(SOURCE_TRUTH): source_truth_sha, str(truth_path): sha(truth_path)},
            preparation_status='complete' if all(d['preparation_status'] == 'complete' for d in ordered) else 'failed',
            rendering_exceptions=[dict(pdf_sha256=d['pdf_sha256'], errors=d['render_errors']) for d in ordered if d['render_errors']],
            native_warning_documents=sum(bool(d['native_render_warnings']) for d in ordered),
            native_warning_pages=sum(len(d['native_render_warnings']) for d in ordered),
            started_unix=started, finished_unix=time.time(), preparation_seconds=time.monotonic() - begun,
            cpu_workers=workers, gpu_or_api_calls=0, replacement_allowed=False, historical_exposure=True,
            independent_confirmation=False, no_freeze_performed=True)
        write_once(selection_path, selection)
        print(json.dumps(dict(event='preparation_complete', questions=len(cases), physical_pdfs=len(ordered),
            physical_pages=selection['unique_physical_pages'], preparation_status=selection['preparation_status'],
            selection_path=str(selection_path)), ensure_ascii=False), flush=True)
        return selection


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--execute', action='store_true')
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--dpi', type=int, default=DEFAULT_DPI)
    args = parser.parse_args()
    if not args.execute:
        raise SystemExit('CPU preparation requires --execute')
    prepare(dpi=args.dpi, workers=args.workers)


if __name__ == '__main__':
    main()
