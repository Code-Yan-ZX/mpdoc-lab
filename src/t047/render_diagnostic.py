"""Reproduce the pre-freeze PDF page-order image variants without any API."""
from __future__ import annotations

import argparse
import base64
import hashlib
import io
import json
from pathlib import Path

from src.t047.common import ROOT, ART, OUT, encoded, immutable, read_wire, rows, sha


def png_stats(body):
    from PIL import Image
    with Image.open(io.BytesIO(body)) as image:
        rgb = image.convert('RGB')
        return dict(sha256=hashlib.sha256(body).hexdigest(), bytes=len(body), mode=image.mode,
            dimensions=list(image.size), rgb_pixel_sha256=hashlib.sha256(rgb.tobytes()).hexdigest(),
            metadata=image.info)


def render_sequence(pdf_path, pages):
    import fitz
    with fitz.open(pdf_path) as pdf:
        body = None
        for page in pages:
            body = pdf[page - 1].get_pixmap(dpi=150).tobytes('png')
    return body


def diagnose():
    import fitz
    import numpy as np
    from PIL import Image
    original = Path('/home/yzx/doct/artifacts/T045')
    original_out = ROOT / 'research/results/T045'
    cases = {row['sample_id']: row for row in rows(original / 'cases.jsonl')}
    source = cases['mmlb-0032']
    pdf_path = Path(source['pdf_path'])
    alias = ROOT / 'data/MMLongBench/documents' / source['input']['doc_id']
    assert sha(pdf_path) == source['pdf_sha256'] and alias.resolve(strict=True) == pdf_path
    events = rows(original_out / 'generation_requests.jsonl') + rows(ROOT / 'research/results/T046/generation_requests.jsonl')
    starts = {row['request_id']: row for row in events if row['event'] == 'start'}
    a = {row['sample_id']: row for row in rows(original_out / 'arms/A_sd/results.jsonl')}
    c2 = {row['sample_id']: row for row in rows(ROOT / 'research/results/T046/results.jsonl')}
    variants, actual_bodies = [], {}
    for sid, name, result in [('mmlb-0031', 'A_sd', a['mmlb-0031']),
                              ('mmlb-0031', 'C2_zero_bm25_fallback', c2['mmlb-0031']),
                              ('mmlb-0032', 'A_sd', a['mmlb-0032'])]:
        start = next(starts[rid] for rid in result['request_ids'] if starts[rid]['stage'] == 'qa')
        payload = read_wire(start['request'])
        images = [part for part in payload['messages'][0]['content'] if part.get('type') == 'image_url']
        body = base64.b64decode(images[result['pages_for_qa'].index(89)]['image_url']['url'].split(',', 1)[1], validate=True)
        actual_bodies[sid] = body
        variants.append(dict(sample_id=sid, reference=name, physical_page=89,
            original_qa_page_sequence=result['pages_for_qa'], actual_request=start['request'],
            actual_payload_sha256=start['payload_sha256'], png=png_stats(body)))
    single, preceded = render_sequence(pdf_path, [89]), render_sequence(pdf_path, [7, 89])
    assert single == actual_bodies['mmlb-0031'] and preceded == actual_bodies['mmlb-0032']
    left = np.asarray(Image.open(io.BytesIO(single)).convert('RGB'))
    right = np.asarray(Image.open(io.BytesIO(preceded)).convert('RGB'))
    mask = np.any(left != right, axis=2)
    ys, xs = np.where(mask)
    absolute = np.abs(left.astype(int) - right.astype(int))
    legacy = ART / 'pages' / source['pdf_sha256'] / '89.png'
    before = sha(legacy)
    assert legacy.read_bytes() == single
    with fitz.open(pdf_path) as pdf:
        shared = sorted(set(item[0] for item in pdf[6].get_images(full=True)) &
                        set(item[0] for item in pdf[88].get_images(full=True)))
        image504 = next(item for item in pdf[88].get_images(full=True) if item[0] == 504)
        geometry = dict(rotation=pdf[88].rotation, mediabox=list(pdf[88].mediabox), cropbox=list(pdf[88].cropbox))
    log = Path('/home/yzx/doct/artifacts/T047_prepare_freeze_attempt_2.log')
    return dict(experiment='T047', status='CPU_RENDER_ORDER_VARIANTS_REPRODUCED',
        model_api_calls=0, judge_api_calls=0, source_or_old_artifact_modified=False,
        diagnostic_source_path=str(Path(__file__).resolve()), diagnostic_source_sha256=sha(__file__),
        original_pdf=dict(path=str(pdf_path), sha256=sha(pdf_path), original_case_sha256=source['pdf_sha256'],
            alias_path=str(alias), alias_resolved_path=str(alias.resolve(strict=True))),
        current_diagnostic_environment=dict(pymupdf_version=fitz.VersionBind, mupdf_version=fitz.VersionFitz,
            current_environment_observation_only=True, historical_prelaunch_version_hash_claim=False),
        failed_attempt=dict(log_path=str(log), log_sha256=sha(log), error='Actual source QA PNG differs from original PDF150dpi rendering',
            completed_prepared_cases=161, failing_sample_id='mmlb-0032', failing_physical_page=89,
            plan_created=False, freeze_created=False, model_api_calls=0),
        actual_source_variants=variants,
        fresh_pdf_handle_reproduction=[dict(sequence=[89], png=png_stats(single), exact_matches_sample='mmlb-0031'),
            dict(sequence=[7, 89], png=png_stats(preceded), exact_matches_sample='mmlb-0032')],
        observed_pixel_difference=dict(pixels=int(mask.sum()), bbox_xyxy=[int(xs.min()), int(ys.min()), int(xs.max()+1), int(ys.max()+1)],
            max_channel_delta=int(absolute.max()), sum_absolute_channel_delta=int(absolute.sum()), encoding_only=False),
        current_pdf_observations=dict(**geometry, shared_image_xrefs=shared,
            shared_jpeg=dict(xref=image504[0], width=image504[2], height=image504[3], color_space=image504[5], filter=image504[8])),
        preserved_legacy_cache=dict(path=str(legacy), before_sha256=before, after_sha256=sha(legacy),
            exact_matches_sample='mmlb-0031', invalid_as_universal_pdf_page_identity=True),
        preparation_fix='Reconstruct every original QA using the frozen reader in its own page order and overview; require exact complete content/image bytes. Preserve actual wire PNG bytes in SHA-qualified variant cache. Same-case A/C2 overlap must still match exactly.',
        inference_boundary='Observed render-history dependence with a shared JPEG; no claim that PNG bytes are a function only of physical PDF/page, no historical environment hash invented, no source image replaced or comparison weakened.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    result = diagnose()
    immutable(args.output, result)
    print(json.dumps({key: result[key] for key in ('status', 'model_api_calls', 'observed_pixel_difference')}, ensure_ascii=False))


if __name__ == '__main__':
    main()
