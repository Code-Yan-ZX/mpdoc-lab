"""CPU preparation of identical source tiles under three placement policies.

Correspondence keys are reviewed diagnostic inputs, never QA text or automatic
matcher predictions. No model client, judge, or GPU is used by this module.
"""
from __future__ import annotations

import argparse
import base64
import copy
import csv
import json
import math
from pathlib import Path

import fitz
from PIL import Image, ImageDraw, ImageFont

from src.t032.runner import ROOT, digest, read_wire, rows, save, sha

OUT = ROOT / 'research/results/T033'
ART = Path('/home/yzx/doct/artifacts/T033')
SOURCE = ROOT / 'research/results/T029_r2/arms/r1/s1c0p0'
MODEL = Path('/home/yzx/doct/artifacts/models/Qwen3.5-9B')
ARMS = ['A', 'P', 'R', 'X']
TILE_SIZE = (768, 512)
HEADER = 32
FONT_PATH = '/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf'


def image_spec(path, processor, **metadata):
    with Image.open(path) as image:
        width, height = image.size
    patches = processor.get_number_of_image_patches(height, width)
    divisor = processor.merge_size ** 2
    if patches % divisor:
        raise ValueError('Noninteger merged visual token count')
    return dict(path=str(path), sha256=sha(path), width=width, height=height,
                actual_visual_tokens=patches // divisor, **metadata)


def make_tile(pdf, anchor, path):
    page = int(anchor['page'])
    box = fitz.Rect(anchor['bbox'])
    if page < 1 or page > len(pdf) or box.is_empty or not all(math.isfinite(v) for v in box):
        raise ValueError('Invalid physical page/bbox')
    source = pdf[page - 1]
    if source.rotation or (box & source.rect) != box:
        raise ValueError('Unsupported rotation or crop outside the source page')
    pix = source.get_pixmap(matrix=fitz.Matrix(150 / 72, 150 / 72), clip=box,
                            colorspace=fitz.csRGB, alpha=False)
    raw = Image.frombytes('RGB', (pix.width, pix.height), pix.samples)
    width, height = TILE_SIZE
    scale = min((width - 16) / raw.width, (height - HEADER - 16) / raw.height)
    content_size = (max(1, round(raw.width * scale)), max(1, round(raw.height * scale)))
    content = raw.resize(content_size, Image.Resampling.LANCZOS)
    tile = Image.new('RGB', TILE_SIZE, 'white')
    left = (width - content.width) // 2
    top = HEADER + (height - HEADER - content.height) // 2
    tile.paste(content, (left, top))
    draw = ImageDraw.Draw(tile)
    font = ImageFont.truetype(FONT_PATH, 20)
    label = f"{anchor['tile_id']} | physical page {page}"
    draw.text((8, 4), label, fill='black', font=font)
    path.parent.mkdir(parents=True, exist_ok=True)
    tile.save(path)
    return dict(tile_id=anchor['tile_id'], page=page, bbox=list(box),
                correspondence_key=anchor['correspondence_key'], path=str(path),
                sha256=sha(path), source_pixel_size=[raw.width, raw.height],
                content_box_pixels=[left, top, left + content.width, top + content.height],
                label=label, width=width, height=height)


def placements(tiles, sample_id, seed=20261025):
    page_order = sorted(tiles, key=lambda t: (t['page'], t['bbox'][1], t['bbox'][0], t['tile_id']))
    aligned = sorted(tiles, key=lambda t: (t['correspondence_key'], t['page'], t['tile_id']))
    # Keys must really connect different physical pages, not just label crops.
    groups = {}
    for tile in tiles:
        groups.setdefault(tile['correspondence_key'], []).append(tile['page'])
    common_pages = sorted({t['page'] for t in tiles})
    if len(groups) < 2 or len(common_pages) not in (2, 3):
        raise ValueError('Need two actual cross-page correspondences for nontrivial alignment')
    if any(sorted(pages) != common_pages for pages in groups.values()):
        raise ValueError('Each correspondence needs exactly one tile on every source page')
    random_order = sorted(tiles, key=lambda t: digest(dict(seed=seed, sample_id=sample_id, tile=t['tile_id'])))
    if [t['tile_id'] for t in aligned] == [t['tile_id'] for t in page_order]:
        raise ValueError('Alignment is identical to page order; not an intervention')
    if [t['tile_id'] for t in random_order] in ([t['tile_id'] for t in aligned], [t['tile_id'] for t in page_order]):
        # Deterministic alternative fixed before any model calls.
        random_order = list(reversed(random_order))
    if [t['tile_id'] for t in random_order] in ([t['tile_id'] for t in aligned], [t['tile_id'] for t in page_order]):
        raise ValueError('Degenerate random control')
    return dict(P=page_order, R=random_order, X=aligned)


def render_atlas(tiles, path, columns=2):
    width, height = TILE_SIZE
    if columns not in (2, 3) or len(tiles) % columns:
        raise ValueError('Atlas must contain complete rows without empty control slots')
    canvas = Image.new('RGB', (columns * width, (len(tiles) // columns) * height), 'white')
    slots = []
    for index, tile in enumerate(tiles):
        left, top = (index % columns) * width, (index // columns) * height
        with Image.open(tile['path']) as image:
            if image.mode != 'RGB' or image.size != TILE_SIZE:
                raise ValueError('Tile geometry changed')
            canvas.paste(image, (left, top))
        slots.append(dict(slot=index, tile_id=tile['tile_id'], tile_sha256=tile['sha256'],
                          box=[left, top, left + width, top + height]))
    path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(path)
    # Verify the final atlas contains each original tile byte-for-byte in pixels.
    with Image.open(path) as actual:
        for tile, slot in zip(tiles, slots):
            with Image.open(tile['path']) as expected:
                if actual.crop(slot['box']).tobytes() != expected.tobytes():
                    raise ValueError('Atlas changed tile pixels')
    return slots


def prepare(anchors_path, output=OUT):
    annotations = json.loads(Path(anchors_path).read_text())
    selected = annotations['cases']
    if not (6 <= len(selected) <= 8):
        raise ValueError('Diagnostic feasibility gate requires 6–8 verified cases')
    if sum(c.get('verified_natural_alignment_error') is True for c in selected) < 3:
        raise ValueError('Fewer than three verified natural cross-page alignment errors')
    if len({c['sample_id'] for c in selected}) != len(selected):
        raise ValueError('Duplicate development identities')
    from transformers import AutoImageProcessor
    processor = AutoImageProcessor.from_pretrained(str(MODEL), local_files_only=True)
    source_cases = {r['sample_id']: r for r in rows(SOURCE / 'results.jsonl')}
    score_path = ROOT / 'research/results/T029_r2/judging_final/per_case_contributions.csv'
    with score_path.open() as handle:
        old_scores = {r['sample_id']: int(float(r['score:s1c0p0'])) for r in csv.DictReader(handle)}
    private = {r['sample_id']: r for r in rows(ROOT / 'research/results/T029/cohort.jsonl')}
    qa = {r['sample_id']: r for r in rows(SOURCE / 'requests.jsonl')
          if r['event'] == 'end' and r['stage'] == 'qa'}
    cases, hashes = [], set()
    for annotation in selected:
        annotation = copy.deepcopy(annotation)
        sid = annotation['sample_id']
        annotation['historical_standing_score'] = old_scores[sid]
        annotation['historical_score_source'] = dict(path=str(score_path), sha256=sha(score_path),
                                                     column='score:s1c0p0', sample_id=sid)
        if annotation.get('verified_natural_alignment_error') and old_scores[sid] != 0:
            raise ValueError('Natural-error diagnostic must have a genuine historical standing zero')
        old, identity = source_cases[sid], private[sid]
        pdf_path = ROOT / 'data/MMLongBench/documents' / identity['input']['doc_id']
        pdf_sha = sha(pdf_path)
        hashes.add(pdf_sha)
        anchors = sorted(copy.deepcopy(annotation['anchors']), key=lambda a:(a['page'],a['bbox'][1],a['bbox'][0],a['bbox'][3],a['bbox'][2]))
        if not 4 <= len(anchors) <= 6 or len({(a['page'], tuple(a['bbox'])) for a in anchors}) != len(anchors):
            raise ValueError('Each case needs four to six distinct tiles')
        # Never expose a human correspondence name through a visible tile ID.
        # IDs depend only on source page/geometry, not correspondence keys.
        for index, anchor in enumerate(anchors):
            anchor['tile_id'] = f't{index:02d}'
        if any(a['page'] not in old['pages_for_qa'] for a in anchors):
            raise ValueError('Cannot add a page absent from the frozen QA input')
        original = json.loads(read_wire(qa[sid]['request_wire']))
        if digest(original) != qa[sid]['request_sha256']:
            raise ValueError('Original request SHA differs')
        template = copy.deepcopy(original)
        content = original['messages'][0]['content']
        template['messages'][0]['content'] = [p for p in content if p['type'] != 'image_url']
        original_images = [p for p in content if p['type'] == 'image_url']
        if len(original_images) != len(old['pages_for_qa']):
            raise ValueError('Original page/image correspondence differs')
        directory = ART / 'prepared' / sid
        visuals = {}
        originals = []
        for index, (page, image) in enumerate(zip(old['pages_for_qa'], original_images)):
            path = directory / 'A' / f'{index:02d}_page{page}.png'
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(base64.b64decode(image['image_url']['url'].split(';base64,', 1)[1]))
            originals.append(image_spec(path, processor, page=page, kind='original_page'))
        visuals['A'] = dict(images=originals, actual_visual_tokens=sum(x['actual_visual_tokens'] for x in originals))
        with fitz.open(pdf_path) as pdf:
            tiles = [make_tile(pdf, a, directory / 'tiles' / (a['tile_id'] + '.png')) for a in anchors]
        order = placements(tiles, sid)
        columns = len({t['page'] for t in tiles})
        for arm in ('P', 'R', 'X'):
            path = directory / arm / 'atlas.png'
            slots = render_atlas(order[arm], path, columns)
            image = image_spec(path, processor, kind='source_tile_atlas', label='Source document panels.')
            visuals[arm] = dict(images=[image], actual_visual_tokens=image['actual_visual_tokens'], slots=slots)
        if len({visuals[a]['actual_visual_tokens'] for a in ('P', 'R', 'X')}) != 1:
            raise ValueError('Placement controls have different visual cost')
        mapping = [{'tile_id': t['tile_id'], 'physical_page': t['page'], 'bbox_pdf_points': t['bbox']} for t in sorted(tiles, key=lambda t:t['tile_id'])]
        text = ('The following image contains panels copied from the retrieved source pages. '
                'Each panel has a fixed ID and its original physical page. Use the original page '
                'numbers for citations. Infer relationships from the document evidence. '
                'Source locations (PDF points, top-left origin): ' + json.dumps(mapping, sort_keys=True) + '.')
        cases.append(dict(sample_id=sid, dataset_index=old['dataset_index'], split='dev',
                          group=identity['group'], input=identity['input'], analysis_input=identity['analysis_input'],
                          seed=old['seed'], pages_for_qa=old['pages_for_qa'], pdf_path=str(pdf_path), pdf_sha256=pdf_sha,
                          qa_payload_template=template, source_request_sha256=digest(original),
                          presentation_text=text, visuals=visuals, reviewed_tiles=tiles,
                          historical_diagnostic_only=annotation))
    if len(hashes) < 4:
        raise ValueError('Fewer than four physical development PDFs')
    plan = dict(version=1, experiment='T033', phase='oracle_development', arms=ARMS,
                annotations_sha256=sha(anchors_path), cases=cases,
                config=dict(endpoint='http://127.0.0.1:8033/v1', generation_hard_cap=160,
                            judge_hard_cap=200, authorized_qa_limit=len(cases)*4,
                            authorized_judge_limit=len(cases)*4,
                            oracle_gate=dict(min_X_P_net=2, min_X_R_net=2,
                                             min_old_wrong_A_wrong_X_correct=2,
                                             max_A_correct_X_wrong=1)))
    output.mkdir(parents=True, exist_ok=True)
    if (output / 'plan.json').exists():
        raise ValueError('Refuse to overwrite an existing plan')
    save(output / 'plan.json', plan)
    return dict(cases=len(cases), physical_PDFs=len(hashes), logical_QA=len(cases)*4,
                plan_sha256=sha(output/'plan.json'), api_calls=0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--anchors', type=Path, required=True)
    parser.add_argument('--output', type=Path, default=OUT)
    args = parser.parse_args()
    print(json.dumps(prepare(args.anchors, args.output), indent=2))


if __name__ == '__main__':
    main()
