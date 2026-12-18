"""Score-blind 2+12 cohort and complete, unscaled physical-PDF page images.

No answer, evidence-page label, or historical score participates in selection.
Rendering failures remain in the selected cohort and never authorize replacing a
PDF, dropping a page, or treating a partial image set as a valid document.
"""
from __future__ import annotations

import argparse
from collections import Counter
import json
import os
from pathlib import Path
import time

from .common import ART, OUT, PLAN, SEED, digest, encoded, rows, save, sha

SOURCE_PUBLIC = Path('/home/yzx/doct/artifacts/T060/public_cases.jsonl')
SOURCE_TRUTH = Path('/home/yzx/doct/artifacts/T060/private/truth.jsonl')
DEFAULT_DPI = 200
INITIAL_RESCALE = .25


def selected_cases(cases):
    """Freeze 12 public formal PDFs and the two original interface PDFs."""
    def order(case):
        return digest([SEED, case['pdf_sha256'], case['sample_id']])
    formal = sorted((c for c in cases if c['split'] == 'formal'), key=order)[:12]
    smoke = sorted((c for c in cases if c['split'] == 'smoke'), key=order)
    if len(formal) != 12 or len(smoke) != 2:
        raise ValueError('Expected at least 12 public formal cases and exactly 2 original smoke cases')
    selected = smoke + formal
    if len({c['sample_id'] for c in selected}) != 14 or len({c['pdf_sha256'] for c in selected}) != 14:
        raise ValueError('Expected 14 unique sample IDs and physical PDFs')
    return selected


def _write_jsonl_once(path, records):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + f'.{os.getpid()}.tmp')
    with temp.open('xb') as stream:
        for record in records:
            stream.write(encoded(record) + b'\n')
        stream.flush()
        os.fsync(stream.fileno())
    # An already existing destination is never replaced by preparation.
    try:
        os.link(temp, path)
    finally:
        temp.unlink(missing_ok=True)


def render_case(original, *, dpi, image_root):
    """Render every page at the declared DPI, retaining failed physical slots."""
    import fitz
    begun = time.monotonic()
    n_pages = original['n_pages']
    if type(n_pages) is not int or n_pages < 1:
        raise ValueError('Expected positive public physical PDF page count')
    image_dir = Path(image_root) / original['pdf_sha256']
    expected = [image_dir / f'p{p:04d}.png' for p in range(1, n_pages + 1)]
    page_records = [dict(page=p, path=str(path.resolve()), sha256=None, width=None,
                         height=None, pixels=None, dpi=dpi, render_status='not_attempted')
                    for p, path in enumerate(expected, 1)]
    errors = []
    warnings = []
    pdf_path = Path(original['pdf_path']).resolve()
    actual_pdf_sha = None
    try:
        actual_pdf_sha = sha(pdf_path)
        if actual_pdf_sha != original['pdf_sha256']:
            raise ValueError('Public PDF SHA256 differs from frozen source')
        fitz.TOOLS.reset_mupdf_warnings()
        with fitz.open(pdf_path) as document:
            if len(document) != n_pages:
                raise ValueError('Physical PDF page count differs from frozen public metadata')
            image_dir.mkdir(parents=True, exist_ok=True)
            for index, record in enumerate(page_records):
                target = expected[index]
                temp = target.with_name(target.name + f'.{os.getpid()}.tmp.png')
                try:
                    if target.exists():
                        raise FileExistsError('Existing image requires explicit inspection before a new preparation')
                    page = document[index]
                    pixmap = page.get_pixmap(matrix=fitz.Matrix(dpi / 72, dpi / 72), alpha=False)
                    pixmap.save(temp)
                    os.link(temp, target)
                    record.update(sha256=sha(target), width=pixmap.width, height=pixmap.height,
                                  pixels=pixmap.width * pixmap.height, render_status='complete')
                except Exception as exc:
                    record.update(render_status='failed', error={'type': type(exc).__name__, 'message': str(exc)})
                    errors.append(dict(page=index + 1, **record['error']))
                finally:
                    temp.unlink(missing_ok=True)
                native_warning = fitz.TOOLS.mupdf_warnings(reset=True)
                if native_warning:
                    warnings.append({'page': index + 1, 'message': native_warning})
    except Exception as exc:
        errors.append({'page': None, 'type': type(exc).__name__, 'message': str(exc)})
        for record in page_records:
            if record['render_status'] == 'not_attempted':
                record['render_status'] = 'unavailable'
    rendered = sum(p['render_status'] == 'complete' for p in page_records)
    case = {key: original[key] for key in ('sample_id', 'split', 'doc_id', 'question', 'pdf_sha256', 'n_pages')}
    case.update(pdf_path=str(pdf_path), source_public_path=str(SOURCE_PUBLIC),
                source_public_case_sha256=digest(original), source_pdf_sha256=actual_pdf_sha,
                selected_pages=list(range(1, n_pages + 1)),
                image_paths=[r['path'] for r in page_records], pages=page_records,
                source_render_dpi=dpi, initial_rescale=INITIAL_RESCALE,
                page_order='all physical PDF pages, 1-based, ascending; no truncation or subsampling',
                preparation_status='complete' if rendered == n_pages and not errors else 'failed',
                rendered_pages=rendered, render_errors=errors, native_render_warnings=warnings,
                render_seconds=time.monotonic() - begun,
                author_encoding_status='pending_cpu_check', replacement_allowed=False)
    return case


def prepare(*, dpi=DEFAULT_DPI):
    if type(dpi) is not int or dpi < 1:
        raise ValueError('Positive integer source-render DPI required')
    selection_path = OUT / 'selection.json'
    public_path, truth_path = ART / 'public_cases.jsonl', ART / 'private/truth.jsonl'
    if selection_path.exists():
        old = json.loads(selection_path.read_text())
        if old['source_render_dpi'] != dpi:
            raise ValueError('Prepared DPI differs; existing preparation is immutable')
        for mapping in (old['public_manifest'], old['private_manifest']):
            if any(sha(name) != expected for name, expected in mapping.items()):
                raise ValueError('Prepared T063 input changed')
        return old
    if PLAN.exists() or public_path.exists() or truth_path.exists():
        raise FileExistsError('Partial/frozen T063 assets exist; inspect rather than overwrite')
    started_unix, begun = time.time(), time.monotonic()
    selected = selected_cases(rows(SOURCE_PUBLIC))
    records = [render_case(case, dpi=dpi, image_root=ART / 'images') for case in selected]
    # Selection and rendering happen before any private labels are opened.
    private = {r['sample_id']: r for r in rows(SOURCE_TRUTH)}
    truths = []
    for case in records:
        truth = private[case['sample_id']]
        if (truth['pdf_sha256'] != case['pdf_sha256'] or truth['split'] != case['split']
                or truth['input']['doc_id'] != case['doc_id'] or truth['input']['question'] != case['question']):
            raise ValueError('Selected public/private case identity differs')
        truths.append(truth)
    _write_jsonl_once(public_path, records)
    _write_jsonl_once(truth_path, truths)
    manifest = {str(SOURCE_PUBLIC): sha(SOURCE_PUBLIC), str(public_path): sha(public_path)}
    for case in records:
        if case['source_pdf_sha256'] is not None:
            manifest[case['pdf_path']] = case['source_pdf_sha256']
        for page in case['pages']:
            if page['render_status'] == 'complete':
                manifest[page['path']] = page['sha256']
    receipt = dict(experiment='T063', seed=SEED, public_cases_path=str(public_path), truth_path=str(truth_path),
                   source_public_path=str(SOURCE_PUBLIC), source_render_dpi=dpi, initial_rescale=INITIAL_RESCALE,
                   counts=dict(Counter(c['split'] for c in records)),
                   selection='T060 public formal hash order by [seed, PDF SHA256, sample ID], first 12; both original smoke PDFs; no outcome filtering',
                   historical_exposure=True, public_manifest=manifest,
                   private_manifest={str(SOURCE_TRUTH): sha(SOURCE_TRUTH), str(truth_path): sha(truth_path)},
                   started_unix=started_unix, finished_unix=time.time(), preparation_seconds=time.monotonic() - begun,
                   total_selected_pages=sum(c['n_pages'] for c in records),
                   total_rendered_pages=sum(c['rendered_pages'] for c in records),
                   render_errors=[dict(sample_id=c['sample_id'], **e) for c in records for e in c['render_errors']],
                   native_render_warnings=[dict(sample_id=c['sample_id'], **w) for c in records for w in c['native_render_warnings']],
                   author_encoding_status='pending_cpu_check',
                   cases=[{k: c[k] for k in ('sample_id', 'split', 'doc_id', 'pdf_sha256', 'n_pages', 'rendered_pages', 'preparation_status')} for c in records])
    save(selection_path, receipt)
    return receipt


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('action', choices=['prepare'])
    p.add_argument('--dpi', type=int, default=DEFAULT_DPI)
    args = p.parse_args()
    result = prepare(dpi=args.dpi)
    print(json.dumps({k: result[k] for k in ('experiment', 'counts', 'source_render_dpi', 'total_selected_pages', 'total_rendered_pages', 'preparation_seconds')}, ensure_ascii=False))


if __name__ == '__main__':
    main()
