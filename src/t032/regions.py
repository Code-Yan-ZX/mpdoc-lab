"""CPU-only region extraction, budget allocation, and auditable PDF rendering.

All page identifiers are one based.  All source boxes use PDF points in the
page's displayed coordinate system.  Candidate extraction is shared by the
three allocation arms and never uses answers/evidence-page annotations.

The default readability function is an explicitly named heuristic prior.
Pass a separately calibrated logistic model (or a callable on geometry
features) to evaluate a learned readability allocator.
"""
from __future__ import annotations

import hashlib
import html
import json
import math
import re
import statistics
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import fitz
from PIL import Image

SCHEMA_VERSION = 1
PATCH_FACTOR = 32  # Qwen3.5: 16px patches, 2x2 spatial merge.
MIN_IMAGE_TOKENS = 64  # model's min_pixels=65536.
MAX_IMAGE_TOKENS = 16384
MINERU_ROOT = Path('/home/yzx/doct/artifacts/DocLens/data/MMLongBenchDoc/documents')
PARSE_ROOT = Path('/home/yzx/doct/artifacts/doclens/parse')
ROLE_BONUS = {'table_body': .65, 'table_header': .3, 'row_labels': .25,
              'figure': .6, 'caption': .35, 'unit': .4, 'title': .25, 'text': .1}
STOP_WORDS = set('the a an of to for and in on is are was were what which how '
                 'many much from by with as at this that it its be than or '
                 'document page report according between'.split())


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _canonical_sha(value: Any) -> str:
    return _sha(json.dumps(value, sort_keys=True, ensure_ascii=False,
                           separators=(',', ':')).encode())


def _box(box: Sequence[float]) -> list[float]:
    return [round(float(v), 4) for v in box]


def _area(box: Sequence[float]) -> float:
    return max(0., box[2] - box[0]) * max(0., box[3] - box[1])


def _intersection(a: Sequence[float], b: Sequence[float]) -> float:
    return _area([max(a[0], b[0]), max(a[1], b[1]),
                  min(a[2], b[2]), min(a[3], b[3])])


def _union(boxes: Sequence[Sequence[float]]) -> list[float]:
    return _box([min(b[0] for b in boxes), min(b[1] for b in boxes),
                 max(b[2] for b in boxes), max(b[3] for b in boxes)])


def _clip(box: Sequence[float], width: float, height: float,
          padding: float = 0.) -> list[float]:
    x0, y0, x1, y1 = box
    return _box([max(0., x0 - padding), max(0., y0 - padding),
                 min(width, x1 + padding), min(height, y1 + padding)])


def _tokens(text: str) -> set[str]:
    return {w for w in re.findall(r'[\w%]+', text.casefold())
            if len(w) > 1 and w not in STOP_WORDS}


def _relevance(text: str, query: str, role: str = 'text') -> float:
    q, t = _tokens(query), _tokens(text)
    matched = sum(1.4 if any(c.isdigit() for c in w) else 1. for w in q & t)
    return round(.15 + ROLE_BONUS.get(role, .1) + matched / math.sqrt(max(1, len(q))), 6)


def _text_of(block: Mapping[str, Any]) -> str:
    parts = [str(span.get('content', ''))
             for line in block.get('lines', []) for span in line.get('spans', [])]
    parts.extend(_text_of(child) for child in block.get('blocks', []))
    return html.unescape(re.sub('<[^>]+>', ' ', ' '.join(parts))).strip()


def _native_words(page: fitz.Page) -> list[dict]:
    spans = [(s['bbox'], float(s['size']))
             for b in page.get_text('dict')['blocks'] for line in b.get('lines', [])
             for s in line.get('spans', []) if s.get('text', '').strip()]
    out = []
    for w in page.get_text('words'):
        box = _box(w[:4])
        sizes = [size for span, size in spans
                 if _intersection(box, span) / max(_area(box), 1e-6) > .5]
        out.append({'text': w[4], 'bbox': box,
                    'font_pt': round(statistics.median(sizes) if sizes else
                                     max(4., (box[3] - box[1]) * .72), 3)})
    return out


def _words_in(words: Sequence[dict], box: Sequence[float]) -> list[dict]:
    return [w for w in words if _intersection(w['bbox'], box) /
            max(_area(w['bbox']), 1e-6) > .45]


def _mineru_blocks(pdf_path: str, page_id: int, width: float,
                   height: float) -> tuple[list[dict], str | None]:
    stem = Path(pdf_path).stem
    old = MINERU_ROOT / stem / f'MinerU_Page{page_id}' / f'{page_id}_middle.json'
    if old.exists():
        pg = json.loads(old.read_text())['pdf_info'][0]
        pw, ph = pg['page_size']

        def convert(b):
            return {'bbox': _box([b['bbox'][0] * width / pw,
                                  b['bbox'][1] * height / ph,
                                  b['bbox'][2] * width / pw,
                                  b['bbox'][3] * height / ph]),
                    'type': b.get('type', 'text'), 'text': _text_of(b),
                    'children': [convert(c) for c in b.get('blocks', [])]}

        return [convert(b) for b in pg.get('para_blocks', []) if b.get('bbox')], str(old)
    normalized = PARSE_ROOT / f'{stem}.json'
    if normalized.exists():
        pg = json.loads(normalized.read_text())['pages'].get(str(page_id), {})
        return [{'bbox': _box([b['bbox_norm'][0] * width,
                               b['bbox_norm'][1] * height,
                               b['bbox_norm'][2] * width,
                               b['bbox_norm'][3] * height]),
                 'type': 'image' if b['cat'] == 'figure' else b['cat'],
                 'text': '', 'children': []} for b in pg.get('blocks', [])], str(normalized)
    return [], None


def extract_regions(pdf_path: str | Path, pages: Sequence[int], query: str,
                    *, external_regions: Mapping[str, Any] | None = None,
                    max_text_regions_per_page: int = 12) -> dict:
    """Extract identical candidates for I/G/J using cached layout + native PDF.

    external_regions may contain ``regions`` and ``groups`` in this module's
    schema, e.g. from an independently run visual locator. It is merged before
    allocation; no model calls happen here. Split table boundaries are geometric
    heuristics, recorded as such, rather than claimed structure annotations.
    """
    pages = list(dict.fromkeys(int(p) for p in pages))
    if not pages:
        raise ValueError('At least one selected page is required')
    regions, groups, page_infos, sources = [], [], [], []
    with fitz.open(str(pdf_path)) as doc:
        if any(p < 1 or p > len(doc) for p in pages):
            raise ValueError(f'Invalid one-based selected pages: {pages}')
        for p in pages:
            page = doc[p - 1]
            width, height = float(page.rect.width), float(page.rect.height)
            words = _native_words(page)
            page_infos.append({'page': p, 'width': width, 'height': height,
                               'rotation': page.rotation})
            layout, layout_path = _mineru_blocks(str(pdf_path), p, width, height)
            if layout_path:
                sources.append({'page': p, 'path': layout_path,
                                'sha256': _sha(Path(layout_path).read_bytes())})
            page_regions = []

            def add(box, role, text='', source='pymupdf_native', **extra):
                bb = _clip(box, width, height, 2.)
                if _area(bb) < 12. or bb[2] <= bb[0] or bb[3] <= bb[1]:
                    return None
                for old in page_regions:
                    if old['role'] == role and _intersection(bb, old['bbox']) / max(_area(bb), _area(old['bbox'])) > .96:
                        return old
                ws = _words_in(words, bb)
                extracted = ' '.join(w['text'] for w in ws)
                text = text or extracted
                font = statistics.median([w['font_pt'] for w in ws]) if ws else max(5., min(11., (bb[3] - bb[1]) / 5.))
                r = {'id': f'p{p}_r{len(page_regions):03d}', 'page': p,
                     'bbox': bb, 'page_size': [width,height],
                     'role': role, 'text': text[:8000],
                     'font_pt': round(font, 3), 'score': _relevance(text, query, role),
                     'links': [], 'source': source, 'words': ws, **extra}
                page_regions.append(r)
                return r

            # Layout regions preserve actual figure/table bounding boxes.
            visual_boxes = []
            for block in layout:
                kind = block['type']
                if kind not in ('table', 'image', 'figure'):
                    continue
                bodies = [b for b in block.get('children', [])
                          if b['type'] in ('table_body', 'image_body')]
                body_box = _union([b['bbox'] for b in bodies]) if bodies else block['bbox']
                if _area(body_box) < width * height * .006:
                    continue
                visual_boxes.append(body_box)
                members = []
                if kind == 'table':
                    x0, y0, x1, y1 = body_box
                    # First rows and stub retain label dependencies. Boundary is
                    # snapped into gaps between native text rows where possible.
                    table_words = _words_in(words, body_box)
                    ys = sorted({round((w['bbox'][1] + w['bbox'][3]) / 2, 1)
                                 for w in table_words})
                    ycut = y0 + .22 * (y1 - y0)
                    gaps = [(a + b) / 2 for a, b in zip(ys, ys[1:])
                            if b - a > 3. and y0 + .1 * (y1-y0) < (a+b)/2 < y0 + .32*(y1-y0)]
                    if gaps:
                        ycut = min(gaps, key=lambda y: abs(y-ycut))
                    xcut = x0 + .30 * (x1 - x0)
                    body = add([xcut, ycut, x1, y1], 'table_body',
                               source='mineru_table_geometric_partition')
                    header = add([x0, y0, x1, ycut], 'table_header',
                                 source='mineru_table_geometric_partition')
                    stub = add([x0, ycut, xcut, y1], 'row_labels',
                               source='mineru_table_geometric_partition')
                    members = [r for r in (body, header, stub) if r]
                    relation = 'table_value_header_stub'
                else:
                    anchor = add(body_box, 'figure', block.get('text', ''),
                                 source='mineru_image_body')
                    members = [anchor] if anchor else []
                    relation = 'figure_caption_or_unit'
                for child in block.get('children', []):
                    if any(s in child['type'] for s in ('caption', 'footnote')):
                        r = add(child['bbox'], 'caption', child.get('text', ''),
                                source='mineru_caption')
                        if r:
                            members.append(r)
                if members:
                    group = {'id': f'p{p}_g{len(groups):03d}', 'page': p,
                             'members': list(dict.fromkeys(r['id'] for r in members)),
                             'anchor': members[0]['id'], 'relation': relation,
                             'bbox': _union([r['bbox'] for r in members]),
                             'weight': max(r['score'] for r in members),
                             'source': 'heuristic_visual_dependencies'}
                    groups.append(group)

            # Native image fallback is genuine pixel layout, independent of OCR.
            if not visual_boxes:
                for image in page.get_image_info():
                    bb = image['bbox']
                    if .01 < _area(bb)/(width*height) < .95:
                        r = add(bb, 'figure', source='pymupdf_image')
                        if r:
                            groups.append({'id': f'p{p}_g{len(groups):03d}', 'page': p,
                                           'members': [r['id']], 'anchor': r['id'],
                                           'relation': 'figure_caption_or_unit',
                                           'bbox': r['bbox'], 'weight': r['score'],
                                           'source': 'heuristic_visual_dependencies'})
                            visual_boxes.append(bb)

            texts = []
            if layout:
                for b in layout:
                    if b['type'] not in ('table', 'image', 'figure') and b.get('text', '').strip():
                        role = 'title' if 'title' in b['type'] else 'text'
                        texts.append((b['bbox'], role, b['text'], 'mineru_text'))
            else:
                for b in page.get_text('blocks'):
                    if len(b) >= 7 and b[6] == 0 and b[4].strip():
                        texts.append((b[:4], 'text', b[4].strip(), 'pymupdf_text_block'))
            texts.sort(key=lambda item: _relevance(item[2], query, item[1]), reverse=True)
            for bb, role, text, source in texts[:max_text_regions_per_page]:
                if any(_intersection(bb, vb) / max(_area(bb), 1.) > .8 for vb in visual_boxes):
                    continue
                if re.search(r'\b(in (millions|thousands|billions)|percent|units?|note:|source:)\b|[%$€£]', text, re.I) and len(text) < 300:
                    role = 'unit'
                add(bb, role, text, source)

            # Attach nearby actual title/caption/unit regions to each figure or
            # table. The thumbnail plus source boxes retains spatial alignment.
            for g in [g for g in groups if g['page'] == p]:
                bb = g['bbox']
                nearby = []
                for r in page_regions:
                    if r['id'] in g['members'] or r['role'] not in ('title', 'caption', 'unit', 'text'):
                        continue
                    rb = r['bbox']
                    overlap_x = max(0., min(bb[2], rb[2]) - max(bb[0], rb[0])) / max(1., min(bb[2]-bb[0], rb[2]-rb[0]))
                    gap = max(0., bb[1]-rb[3], rb[1]-bb[3])
                    if overlap_x > .35 and gap < height * .075 and len(r['text']) < 900:
                        nearby.append((gap - 5. * r['score'], r))
                for _, r in sorted(nearby, key=lambda item: item[0])[:2]:
                    g['members'].append(r['id'])
                g['members'] = list(dict.fromkeys(g['members']))
                members = [r for r in page_regions if r['id'] in g['members']]
                g['bbox'] = _union([r['bbox'] for r in members])
                g['weight'] = max(r['score'] for r in members)
            # Every ungrouped text remains available to all arms as a singleton.
            covered = {rid for g in groups for rid in g['members']}
            for r in page_regions:
                if r['id'] not in covered:
                    groups.append({'id': f'p{p}_g{len(groups):03d}', 'page': p,
                                   'members': [r['id']], 'anchor': r['id'],
                                   'relation': 'single_region', 'bbox': r['bbox'],
                                   'weight': r['score'], 'source': 'singleton'})
            if not page_regions:
                r = add([0, 0, width, height], 'text', source='full_page_fallback')
                groups.append({'id': f'p{p}_g{len(groups):03d}', 'page': p,
                               'members': [r['id']], 'anchor': r['id'],
                               'relation': 'single_region', 'bbox': r['bbox'],
                               'weight': r['score'], 'source': 'full_page_fallback'})
            regions.extend(page_regions)

    if external_regions:
        regions.extend(dict(r, source=r.get('source', 'external_locator'))
                       for r in external_regions.get('regions', []))
        groups.extend(external_regions.get('groups', []))

    # Optional continuation links use only selected neighbouring pages, repeated
    # table/header vocabulary, and continuation markers (no annotation access).
    by_id = {r['id']: r for r in regions}
    table_groups = [g for g in groups if g['relation'] == 'table_value_header_stub']
    for current in table_groups:
        anchor = by_id[current['anchor']]
        current_text = ' '.join(by_id[r]['text'] for r in current['members'])
        if not re.search(r'continu(?:ed|ation)|续表', current_text, re.I):
            continue
        previous = [g for g in table_groups if g['page'] == current['page'] - 1]
        if previous:
            prev = max(previous, key=lambda g: len(_tokens(current_text) &
                       _tokens(' '.join(by_id[r]['text'] for r in g['members']))))
            headers = [rid for rid in prev['members'] if by_id[rid]['role'] == 'table_header']
            if headers:
                groups.append({'id': f'cross_g{len(groups):03d}',
                               'page': current['page'], 'members': [anchor['id'], *headers],
                               'anchor': anchor['id'], 'relation': 'continuation_header',
                               'bbox': anchor['bbox'], 'weight': current['weight'],
                               'source': 'heuristic_continuation_marker'})
    for g in groups:
        if not g['members'] or any(rid not in by_id for rid in g['members']):
            raise ValueError(f'Invalid dependency group: {g}')
        for rid in g['members']:
            by_id[rid]['links'] = sorted(set(by_id[rid]['links']) |
                                        (set(g['members']) - {rid}))
    if len(by_id) != len(regions):
        raise ValueError('Region IDs must be unique')
    data = {'schema_version': SCHEMA_VERSION, 'pdf_path': str(Path(pdf_path).resolve()),
            'pdf_sha256': _sha(Path(pdf_path).read_bytes()), 'query': query,
            'pages': page_infos, 'regions': regions, 'groups': groups,
            'layout_sources': sources,
            'algorithm': 'cached_mineru_native_pdf_geometric_dependencies_v1',
            'stats': {'n_regions': len(regions), 'n_groups': len(groups),
                      'n_nontrivial_groups': sum(len(g['members']) > 1 for g in groups),
                      'n_table_groups': len(table_groups),
                      'n_figure_groups': sum(g['relation'] == 'figure_caption_or_unit' for g in groups),
                      'n_cross_page_groups': sum(g['relation'] == 'continuation_header' for g in groups)}}
    data['candidate_sha256'] = _canonical_sha(data)
    return data


def fit_size_for_tokens(width: float, height: float, max_tokens: int) -> tuple[int, int]:
    """Largest close-aspect 32px grid within a token allowance.

    The returned area already satisfies the checkpoint's min_pixels and is
    exactly a merged visual-token grid. This avoids silently spending 64+ tokens
    on a tiny image that was charged only its unprocessed pixel area.
    """
    allowance = min(MAX_IMAGE_TOKENS, int(max_tokens))
    if allowance < MIN_IMAGE_TOKENS:
        raise ValueError(f'Qwen image needs >= {MIN_IMAGE_TOKENS} merged tokens')
    aspect = max(1./199., min(199., float(width)/max(float(height), 1e-6)))
    ideal_w = math.sqrt(allowance * aspect)
    ideal_h = math.sqrt(allowance / aspect)
    best, best_key = None, None
    # Search both dimensions so very wide captions at the 64-token floor do
    # not accidentally fall back to a square. Fidelity beats spare tokens.
    widths = {1, allowance, *range(max(1,int(ideal_w)-6),
                                  min(allowance,int(ideal_w)+7)+1)}
    heights = {1, allowance, *range(max(1,int(ideal_h)-6),
                                   min(allowance,int(ideal_h)+7)+1)}
    pairs = {(w,h) for w in widths
             for h in (max(1,int(allowance/w)),max(1,round(w/aspect)),
                       max(1,math.ceil(MIN_IMAGE_TOKENS/w)))}
    pairs |= {(w,h) for h in heights
              for w in (max(1,int(allowance/h)),max(1,round(h*aspect)),
                        max(1,math.ceil(MIN_IMAGE_TOKENS/h)))}
    for w,h in pairs:
            tokens = w*h
            if MIN_IMAGE_TOKENS <= tokens <= allowance and max(w,h)/min(w,h) < 200:
                error = abs(math.log((w/h)/aspect))
                key = (error + .12*(1.-tokens/allowance), -tokens)
                if best_key is None or key < best_key:
                    best, best_key = (w*PATCH_FACTOR, h*PATCH_FACTOR), key
    if best is None:
        # Always valid for extreme aspect ratios, even at min token allowance.
        best = (8*PATCH_FACTOR, 8*PATCH_FACTOR)
    return best


def image_tokens(width: int, height: int) -> int:
    if width % PATCH_FACTOR or height % PATCH_FACTOR:
        raise ValueError('Rendered image geometry must be divisible by 32')
    cost = width*height//(PATCH_FACTOR*PATCH_FACTOR)
    if not MIN_IMAGE_TOKENS <= cost <= MAX_IMAGE_TOKENS:
        raise ValueError(f'Image violates checkpoint min/max pixels: {width}x{height}')
    return cost


def _aspect_preserving_content(source_width: float, source_height: float,
                               width: int, height: int) -> tuple[int, int, float]:
    """Fit real content inside an already charged canvas, without stretching.

    The canvas/grid and its cost stay fixed. Only whole-pixel rounding affects
    the content aspect ratio; spare canvas pixels become centered white padding.
    """
    if min(source_width,source_height,width,height)<=0:
        raise ValueError('Source and canvas dimensions must be positive')
    scale=min(width/source_width,height/source_height)
    content_width=min(width,max(1,round(source_width*scale)))
    content_height=min(height,max(1,round(source_height*scale)))
    actual_scale=min(content_width/source_width,content_height/source_height)
    return content_width,content_height,actual_scale


def _option(region: Mapping[str, Any], width: int, height: int) -> dict:
    bb = region['bbox']
    cw,ch,scale=_aspect_preserving_content(bb[2]-bb[0],bb[3]-bb[1],width,height)
    return {'region_id': region['id'], 'page': region['page'], 'bbox': bb,
            'role': region['role'], 'width': width, 'height': height,
            'content_width':cw,'content_height':ch,
            'padding':'centered_white_aspect_preserving',
            'tokens': image_tokens(width, height), 'dpi': round(scale*72, 3),
            'glyph_px': round(float(region['font_pt'])*scale, 6)}


def _padded_uniform_option(region: dict, dpi: float) -> dict | None:
    """Keep actual content at the common DPI; charge minimum-area white pad."""
    bb=region['bbox']
    cw=max(1,round((bb[2]-bb[0])*dpi/72.))
    ch=max(1,round((bb[3]-bb[1])*dpi/72.))
    min_w,min_h=math.ceil(cw/32),math.ceil(ch/32)
    if min_w*min_h>MAX_IMAGE_TOKENS:
        return None
    w,h=min_w,min_h
    if w*h<MIN_IMAGE_TOKENS:
        choices=[]
        for tw in range(min_w,max(min_w,math.ceil(MIN_IMAGE_TOKENS/min_h))+1):
            th=max(min_h,math.ceil(MIN_IMAGE_TOKENS/tw))
            choices.append((tw*th,abs(math.log((tw/th)/(cw/ch))),tw,th))
        _,_,w,h=min(choices)
    option=_option(region,w*32,h*32)
    scale=min(cw/max(bb[2]-bb[0],1e-6),ch/max(bb[3]-bb[1],1e-6))
    option.update(content_width=cw,content_height=ch,
                  dpi=round(scale*72.,3),target_dpi=dpi,
                  glyph_px=round(float(region['font_pt'])*scale,6),
                  padding='centered_white_processor_minimum')
    return option


def geometry_features(group: Mapping[str, Any], regions: Mapping[str, dict] | Sequence[dict],
                      options: Mapping[str, dict]) -> dict[str, float]:
    """Features depend on geometry and font size; never on expected text values."""
    by_id = regions if isinstance(regions, Mapping) else {r['id']: r for r in regions}
    selected = [options[rid] for rid in group['members'] if rid in options]
    glyphs = [float(o.get('glyph_px', 0.)) for o in selected]
    distances = []
    anchor = by_id[group.get('anchor', group['members'][0])]
    a = anchor['bbox']
    for rid in group['members']:
        r = by_id[rid]
        if r['page'] != anchor['page']:
            distances.append(1.)
        else:
            b = r['bbox']
            page_size = anchor.get('page_size',
                                   [max(a[2],b[2]),max(a[3],b[3])])
            denominator = max(1., math.hypot(*page_size))
            distances.append(math.hypot((a[0]+a[2]-b[0]-b[2])/2.,
                                        (a[1]+a[3]-b[1]-b[3])/2.)/denominator)
    crop_covered = sum(not o.get('is_overview',False) for o in selected)
    return {'min_glyph_px': min(glyphs) if glyphs and len(selected) == len(group['members']) else 0.,
            'mean_glyph_px': statistics.mean(glyphs) if glyphs else 0.,
            'coverage': crop_covered/max(1, len(group['members'])),
            'n_members': float(len(group['members'])),
            'mean_link_distance': statistics.mean(distances) if distances else 0.}


def _sigmoid(value: float) -> float:
    return 1./(1.+math.exp(-max(-50., min(50., value))))


def predict_readability(features: Mapping[str, float], model=None) -> float:
    """Consume a callable or JSON-serializable calibrated logistic model."""
    if model is None:
        return _sigmoid((features['min_glyph_px']-9.)/2.5) * features['coverage']
    if callable(model):
        return max(0., min(1., float(model(dict(features)))))
    if hasattr(model, 'predict'):
        return max(0., min(1., float(model.predict(dict(features)))))
    if model.get('requires_full_coverage',False) and features['coverage'] < 1.-1e-9:
        return 0.
    names = model['feature_names']
    transformed = []
    transforms = model.get('feature_transform', {})
    for name in names:
        value = float(features.get(name, 0.))
        transform = transforms.get(name) if isinstance(transforms, dict) else None
        if transform in ('log', 'log1p'):
            value = math.log1p(max(0., value))
        transformed.append(value)
    score = float(model['intercept']) + sum(float(c)*v for c,v in zip(model['coef'], transformed))
    return _sigmoid(score)


def _region_options(region: dict) -> list[dict]:
    out, seen = [], set()
    bb = region['bbox']
    for allowance in (64, 96, 144, 216, 324, 486, 729, 1024, 1536, 2048, 3072, 4096):
        w,h = fit_size_for_tokens(bb[2]-bb[0], bb[3]-bb[1], allowance)
        if (w,h) in seen:
            continue
        option = _option(region,w,h)
        # Keep the pre-repair charged-grid option set unchanged. The content's
        # actual glyph/DPI uses rounded aspect-preserving dimensions above.
        nominal_dpi=round(min(w/max(bb[2]-bb[0],1e-6),
                              h/max(bb[3]-bb[1],1e-6))*72.,3)
        if nominal_dpi > 650 and out:
            break
        seen.add((w,h)); out.append(option)
    return sorted(out, key=lambda o: o['tokens'])


def allocate_visuals(candidates: Mapping[str, Any], arm: str, budget_tokens: int,
                     *, thumbnail_tokens: int = 196, readability_model=None) -> dict:
    """Allocate the same candidates under an identical merged-token ceiling.

    I: independent relevance x single-region readability.
    G: complete dependency groups with one global resolution (DPI).
    J: group joint readability with separately chosen member resolutions.
    """
    aliases = {'I': 'independent', 'G': 'uniform', 'J': 'joint',
               'group': 'uniform', 'group_uniform': 'uniform'}
    arm = aliases.get(arm, arm)
    if arm not in ('independent','uniform','joint'):
        raise ValueError(f'Unknown allocation arm {arm}')
    budget_tokens = int(budget_tokens)
    if budget_tokens < len(candidates['pages'])*MIN_IMAGE_TOKENS + MIN_IMAGE_TOKENS:
        raise ValueError('Budget cannot accommodate all page overviews plus a real region intervention')
    thumb_allowance = min(int(thumbnail_tokens), max(MIN_IMAGE_TOKENS,
                           (budget_tokens-MIN_IMAGE_TOKENS)//len(candidates['pages'])))
    thumbnails, base_options = [], {}
    regions = {r['id']: r for r in candidates['regions']}
    groups = candidates['groups']
    for pg in candidates['pages']:
        w,h = fit_size_for_tokens(pg['width'],pg['height'],thumb_allowance)
        cw,ch,scale=_aspect_preserving_content(pg['width'],pg['height'],w,h)
        thumb = {'kind':'overview','page':pg['page'], 'bbox':[0.,0.,pg['width'],pg['height']],
                 'width':w, 'height':h, 'tokens':image_tokens(w,h),
                 'content_width':cw,'content_height':ch,
                 'padding':'centered_white_aspect_preserving'}
        thumbnails.append(thumb)
        for r in regions.values():
            if r['page'] == pg['page']:
                base_options[r['id']] = {'glyph_px':r['font_pt']*scale,
                                         'tokens':0, 'is_overview':True}
    available = budget_tokens - sum(t['tokens'] for t in thumbnails)
    option_lists = {rid:_region_options(r) for rid,r in regions.items()}
    selected: dict[str,dict] = {}

    def merged_options(changes=None):
        return {**base_options, **selected, **(changes or {})}

    def group_value(group, options):
        features = geometry_features(group,regions,options)
        if features['coverage'] < 1.-1e-9:
            return 0.
        return group['weight'] * predict_readability(features, readability_model)

    membership = {rid: [] for rid in regions}
    for gi,g in enumerate(groups):
        for rid in g['members']:
            membership[rid].append(gi)

    def delta(proposal):
        old, new = merged_options(), merged_options(proposal)
        affected = {gi for rid in proposal for gi in membership[rid]}
        return sum(group_value(groups[gi],new)-group_value(groups[gi],old) for gi in affected)

    def proposal_cost(proposal):
        return sum(o['tokens']-selected.get(rid,{}).get('tokens',0) for rid,o in proposal.items())

    if arm == 'independent':
        while True:
            best = None
            for rid, options in option_lists.items():
                old = selected.get(rid, base_options[rid])
                singleton={'members':[rid],'anchor':rid}
                old_read = (predict_readability(geometry_features(singleton,regions,{rid:old}), readability_model)
                            if not old.get('is_overview') else 0.)
                for o in options:
                    added = o['tokens']-old.get('tokens',0)
                    if added <= 0 or added > available:
                        continue
                    new_read = predict_readability(geometry_features(singleton,regions,{rid:o}),readability_model)
                    gain = regions[rid]['score'] * (new_read-old_read)
                    key = (gain/added,gain,-added,rid)
                    if gain > 1e-7 and (best is None or key > best[0]):
                        best = (key,rid,o,added)
            if best is None:
                break
            _,rid,o,cost = best; selected[rid]=o; available-=cost
    elif arm == 'uniform':
        best_selection, best_value, best_dpi = {}, -math.inf, None
        # Same DPI for every crop; group admission is indivisible.
        for dpi in (60,90,120,150,180,220,270,330,400,500,600):
            dpi_options = {}
            for rid,r in regions.items():
                option=_padded_uniform_option(r,dpi)
                if option is not None:
                    dpi_options[rid]=option
            chosen, remaining = {}, available
            # Query relevance determines group ordering, preserving the
            # dependency-complete, uniform-resolution ablation definition.
            ordered = sorted(groups,key=lambda g:(-g['weight'],g['id']))
            for g in ordered:
                if any(rid not in dpi_options for rid in g['members']):
                    continue
                bundle = {rid:dpi_options[rid] for rid in g['members'] if rid not in chosen}
                cost = sum(o['tokens'] for o in bundle.values())
                if cost <= remaining:
                    chosen.update(bundle); remaining-=cost
            value = sum(group_value(g,{**base_options,**chosen}) for g in groups)
            if chosen and value > best_value:
                best_selection,best_value,best_dpi = chosen,value,dpi
        selected=best_selection
    else:
        # Bundle additions overcome complementarity: a label alone can have
        # zero benefit while label+number jointly become readable. Individual
        # upgrades then allocate resolution to the weakest group member.
        for _ in range(max(20,len(regions)*12)):
            proposals = []
            for g in groups:
                for glyph_target in (5.,7.,9.,12.,16.,22.,30.):
                    bundle = {}
                    for rid in g['members']:
                        old = selected.get(rid)
                        options = option_lists[rid]
                        chosen = next((o for o in options if o['glyph_px']>=glyph_target),options[-1])
                        if old is None or chosen['tokens'] > old['tokens']:
                            bundle[rid]=chosen
                    if bundle:
                        proposals.append(bundle)
            for rid,options in option_lists.items():
                old_cost=selected.get(rid,{}).get('tokens',0)
                nxt=next((o for o in options if o['tokens']>old_cost),None)
                if nxt:
                    proposals.append({rid:nxt})
            best=None
            for proposal in proposals:
                cost=proposal_cost(proposal)
                if cost<=0 or cost>available:
                    continue
                gain=delta(proposal)
                key=(gain/cost,gain,-cost)
                if gain>1e-8 and (best is None or key>best[0]):
                    best=(key,proposal,cost)
            if best is None:
                break
            _,proposal,cost=best; selected.update(proposal); available-=cost

    if not selected:
        # An empty crop arm is an execution error, never silently a baseline.
        raise ValueError('Allocation produced no region crop intervention')
    final_options = merged_options()
    crops=[dict(o,kind='crop', region_score=regions[rid]['score'])
           for rid,o in sorted(selected.items(),key=lambda item:(item[1]['page'],item[0]))]
    total=sum(t['tokens'] for t in thumbnails)+sum(c['tokens'] for c in crops)
    if total>budget_tokens:
        raise AssertionError(f'Visual budget exceeded: {total}>{budget_tokens}')
    model_info = (readability_model.to_dict() if hasattr(readability_model,'to_dict') else
                  readability_model if isinstance(readability_model,dict) else
                  {'kind':'callable'} if readability_model is not None else
                  {'kind':'heuristic_sigmoid_min_glyph_prior','center':9.,'scale':2.5})
    plan={'schema_version':SCHEMA_VERSION,'arm':arm,
          'candidate_sha256':candidates['candidate_sha256'],
          'pdf_path':candidates['pdf_path'],'pdf_sha256':candidates['pdf_sha256'],
          'pages':candidates['pages'],'budget_tokens':budget_tokens,
          'thumbnail_tokens_requested':thumbnail_tokens,
          'estimated_visual_tokens':total,'unused_tokens':budget_tokens-total,
          'images':thumbnails+crops,'n_crops':len(crops),
          'readability_model':model_info,
          'group_diagnostics':[{'id':g['id'],'relation':g['relation'],
                                'members':g['members'],'weight':g['weight'],
                                'features':geometry_features(g,regions,final_options),
                                'predicted_joint_readability':predict_readability(
                                    geometry_features(g,regions,final_options),readability_model),
                                'all_members_cropped':all(rid in selected for rid in g['members'])}
                               for g in groups]}
    if arm=='uniform':
        plan['uniform_target_dpi']=best_dpi
    plan['plan_sha256']=_canonical_sha(plan)
    return plan


def render_crop(pdf_path: str | Path, page: int, bbox: Sequence[float],
                width: int, height: int, path: str | Path,
                *, source_dpi_floor: int = 150,
                content_width: int | None = None,
                content_height: int | None = None) -> dict:
    """Render original PDF clip, oversample then downsample to exact grid.

    Provenance includes the actual high-resolution source pixel hash. The crop
    is never fabricated by upscaling the low-resolution page thumbnail.
    """
    cost=image_tokens(width,height)
    with fitz.open(str(pdf_path)) as doc:
        if not 1<=int(page)<=len(doc):
            raise ValueError(f'Invalid one-based page {page}')
        pg=doc[int(page)-1]
        bb=fitz.Rect(bbox)&pg.rect
        if bb.is_empty:
            raise ValueError('Empty source crop')
        # get_pixmap uses the unrotated page when a clip is supplied; prevent
        # ambiguous provenance on rotated documents until explicitly supported.
        if pg.rotation:
            raise ValueError('Rotated PDF pages require explicit coordinate normalization')
        content_width=content_width or width
        content_height=content_height or height
        if content_width>width or content_height>height:
            raise ValueError('Content exceeds its charged image canvas')
        scale=max(source_dpi_floor/72.,content_width/bb.width,content_height/bb.height)
        pix=pg.get_pixmap(matrix=fitz.Matrix(scale,scale),clip=bb,
                         colorspace=fitz.csRGB,alpha=False)
        source_pixels=bytes(pix.samples)
        im=Image.frombytes('RGB',(pix.width,pix.height),source_pixels)
        im=im.resize((content_width,content_height),Image.Resampling.LANCZOS)
        offset=((width-content_width)//2,(height-content_height)//2)
        if im.size!=(width,height):
            canvas=Image.new('RGB',(width,height),(255,255,255))
            canvas.paste(im,offset)
            im=canvas
        path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
        im.save(path,format='PNG',optimize=False)
        return {'page':int(page),'source_bbox':_box(bb),'width':width,'height':height,
                'visual_tokens':cost,'source_render_dpi':round(scale*72.,4),
                'source_render_size':[pix.width,pix.height],
                'content_box_pixels':[offset[0],offset[1],
                                      offset[0]+content_width,offset[1]+content_height],
                'source_pixels_sha256':_sha(source_pixels),
                'pixels_sha256':_sha(im.tobytes()),
                'png_sha256':_sha(path.read_bytes()),'path':str(path.resolve())}


def render_plan(pdf_path: str | Path, plan: Mapping[str, Any],
                output_dir: str | Path) -> dict:
    """Render an allocation and reject empty/mislabelled/overspent plans."""
    if _sha(Path(pdf_path).read_bytes())!=plan['pdf_sha256']:
        raise ValueError('PDF hash differs from candidate extraction')
    output_dir=Path(output_dir);output_dir.mkdir(parents=True,exist_ok=True)
    page_ids={int(p['page']) for p in plan['pages']}
    images=[]
    for index,spec in enumerate(plan['images']):
        if int(spec['page']) not in page_ids:
            raise ValueError('Image source page not in frozen selected pages')
        name=f"{index:03d}_page{spec['page']}_{spec['kind']}"
        if spec.get('region_id'):
            name+='_'+spec['region_id']
        info=render_crop(pdf_path,spec['page'],spec['bbox'],spec['width'],spec['height'],
                         output_dir/(name+'.png'),
                         content_width=spec.get('content_width'),
                         content_height=spec.get('content_height'))
        if info['visual_tokens']!=spec['tokens']:
            raise AssertionError('Planned and rendered image token count differ')
        info.update({k:v for k,v in spec.items() if k not in ('width','height','page','bbox')})
        info['label']= (f"Page {spec['page']} overview" if spec['kind']=='overview' else
                       f"Page {spec['page']}, region {spec['region_id']} ({spec['role']}), "
                       f"original PDF box {spec['bbox']} in PDF points")
        if spec.get('padding'):
            info['label'] += (f". Content occupies pixel box {info['content_box_pixels']} "
                              f"inside the {spec['width']} by {spec['height']} image; "
                              "surrounding white margins are canvas padding")
        images.append(info)
    actual=sum(i['visual_tokens'] for i in images)
    if actual>plan['budget_tokens']:
        raise AssertionError(f'Rendered image budget exceeded {actual}>{plan["budget_tokens"]}')
    if not any(i['kind']=='crop' for i in images):
        raise ValueError('No real crop rendered')
    manifest={**dict(plan),'images':images,'image_paths':[i['path'] for i in images],
              'actual_visual_tokens':actual,'intervention_valid':True,
              'budget_check':actual<=plan['budget_tokens'],
              'coordinate_contract':'one-based PDF page; boxes in PDF points; source pixels hashed'}
    (output_dir/'manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2))
    return manifest


def build_visual_bundle(pdf_path: str | Path, pages: Sequence[int], query: str,
                        output_dir: str | Path, arm: str, budget_tokens: int,
                        *, candidates=None, thumbnail_tokens: int = 196,
                        readability_model=None) -> dict:
    if candidates is None:
        candidates=extract_regions(pdf_path,pages,query)
    if list(dict.fromkeys(map(int,pages))) != [p['page'] for p in candidates['pages']]:
        raise ValueError('Candidate selected pages do not match requested frozen pages')
    plan=allocate_visuals(candidates,arm,budget_tokens,
                          thumbnail_tokens=thumbnail_tokens,
                          readability_model=readability_model)
    return render_plan(pdf_path,plan,output_dir)
