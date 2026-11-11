"""Learned, matched-budget region selectors for T060 idea 3.

Both arms use the same candidates, features, architecture, optimizer and four
fixed-size crops. The bbox head learns ordinary region coverage; the relation
head learns intervention-defined necessity. Training is CPU-only and explicit.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

from .synth_t060 import ART, SEED, check_data, read_jsonl, sha, write_json

ARMS = ('i3_bbox', 'i3_relation')
ROLES = ('value', 'row_label', 'column_label', 'unit', 'caption', 'footnote', 'reference', 'other')
FEATURES = ('query_overlap', 'relation_score', 'distance', 'area', 'same_row',
            'same_column', 'page_offset', 'focus_overlap', *['role_' + x for x in ROLES], 'bias')
TILE = (384, 256)
NUM_CROPS = 4


def features(candidate):
    def bounded(name):
        try:
            value = float(candidate.get(name, 0.))
        except (TypeError, ValueError):
            value = 0.
        return max(0., min(1., value)) if math.isfinite(value) else 0.
    return [bounded(name) for name in FEATURES[:8]] + [float(candidate.get('role', 'other') == role)
             for role in ROLES] + [1.]


def sigmoid(value):
    import numpy as np
    return 1. / (1. + np.exp(-np.clip(value, -40, 40)))


def fit_head(rows, condition, steps=400, learning_rate=.15):
    import numpy as np
    if condition not in ('bbox', 'relation') or not rows:
        raise ValueError('Invalid head training configuration')
    if any(row['split'] != 'train' for row in rows):
        raise ValueError('Selector training may only consume the training split')
    x = np.asarray([features(row['candidate']) for row in rows], dtype=np.float64)
    y = np.asarray([row[condition + '_label'] for row in rows], dtype=np.float64)
    weights = np.zeros(x.shape[1], dtype=np.float64)
    grad0 = None
    losses = []
    for step in range(steps):
        probs = sigmoid(x @ weights)
        gradient = x.T @ (probs - y) / len(y) + .001 * weights
        if step == 0:
            grad0 = float(np.linalg.norm(gradient))
        weights -= learning_rate * gradient
        if step % 50 == 0 or step == steps - 1:
            loss = -np.mean(y * np.log(probs + 1e-12) + (1-y) * np.log(1-probs + 1e-12))
            losses.append({'step': step + 1, 'loss': float(loss)})
    delta = float(np.linalg.norm(weights))
    if not (grad0 > 0 and delta > 0 and np.isfinite(weights).all()):
        raise RuntimeError('Selector training produced no valid parameter update')
    return {'condition': condition, 'weights': weights.tolist(), 'features': list(FEATURES),
            'steps': steps, 'learning_rate': learning_rate, 'l2': .001,
            'train_rows': len(rows), 'first_gradient_norm': grad0,
            'parameter_delta_l2': delta, 'losses': losses}


def score(head, candidate):
    if head['features'] != list(FEATURES):
        raise ValueError('Selector feature version mismatch')
    return sum(w*x for w, x in zip(head['weights'], features(candidate)))


def select_candidates(candidates, head, count=NUM_CROPS):
    """Shared hard constraint retains one focal region in both conditions."""
    if not candidates:
        raise ValueError('No candidates')
    focal = max(range(len(candidates)), key=lambda i: (features(candidates[i])[7], -i))
    remaining = sorted((i for i in range(len(candidates)) if i != focal),
                       key=lambda i: (-score(head, candidates[i]), i))
    return [candidates[i] for i in [focal, *remaining[:count-1]]]


def train_selectors(root=ART, steps=400):
    root = Path(root)
    check_data(root)
    train = read_jsonl(root / 'train_selector.jsonl')
    test = read_jsonl(root / 'test_selector.jsonl')
    train_groups = {r['scene_id'] for r in train}
    if train_groups & {r['scene_id'] for r in test}:
        raise ValueError('Selector scene leakage')
    report = {'source_sha256': sha(__file__), 'train_sha256': sha(root / 'train_selector.jsonl'),
              'test_sha256': sha(root / 'test_selector.jsonl'), 'conditions': {}}
    for condition in ('bbox', 'relation'):
        head = fit_head(train, condition, steps=steps)
        correct = sum(int(score(head, r['candidate']) >= 0) == r[condition+'_label'] for r in test)
        head.update(train_sha256=report['train_sha256'], source_sha256=report['source_sha256'],
                    supervision='procedural legal-intervention necessity' if condition == 'relation' else 'ordinary bbox coverage')
        destination = root / 'selectors' / f'{condition}.json'
        if destination.exists() and json.loads(destination.read_text()) != head:
            raise FileExistsError('Refuse to overwrite a different learned head: ' + str(destination))
        write_json(destination, head)
        report['conditions'][condition] = {'path': str(destination), 'sha256': sha(destination),
                                          'test_accuracy': correct / len(test),
                                          'first_gradient_norm': head['first_gradient_norm'],
                                          'parameter_delta_l2': head['parameter_delta_l2']}
    write_json(root / 'selector_report.json', report)
    return report


def clean_candidates(payload, pages):
    raw = payload.get('candidates', []) if isinstance(payload, dict) else []
    clean = []
    for i, item in enumerate(raw[:24]):
        if not isinstance(item, dict):
            continue
        try:
            page = int(item['page'])
            box = [float(x) for x in item['bbox']]
        except (KeyError, TypeError, ValueError):
            continue
        if (page not in pages or len(box) != 4 or not all(math.isfinite(x) for x in box)
                or not (0 <= box[0] < box[2] <= 1 and 0 <= box[1] < box[3] <= 1)):
            continue
        candidate = {**item, 'id': f'c{i}', 'page': page, 'bbox': box}
        candidate['role'] = candidate.get('role') if candidate.get('role') in ROLES else 'other'
        candidate['area'] = (box[2]-box[0])*(box[3]-box[1])
        clean.append(candidate)
    return clean


def crop_board(pdf_path, candidates, output):
    """Exactly four identically sized image slots, with no answer-derived text."""
    import fitz
    from PIL import Image, ImageDraw, ImageOps
    board = Image.new('RGB', (TILE[0]*2, TILE[1]*2), 'white')
    pixel_records = []
    with fitz.open(pdf_path) as document:
        for i in range(NUM_CROPS):
            tile = Image.new('RGB', TILE, 'white')
            if i < len(candidates):
                candidate = candidates[i]
                page = document[candidate['page']-1]
                x0, y0, x1, y1 = candidate['bbox']
                rect = page.rect
                clip = fitz.Rect(rect.x0+x0*rect.width, rect.y0+y0*rect.height,
                                 rect.x0+x1*rect.width, rect.y0+y1*rect.height)
                scale = min(4., max(TILE[0]/clip.width, (TILE[1]-20)/clip.height))
                pix = page.get_pixmap(matrix=fitz.Matrix(scale, scale), clip=clip, alpha=False)
                crop = Image.frombytes('RGB', [pix.width, pix.height], pix.samples)
                crop = ImageOps.contain(crop, (TILE[0], TILE[1]-20))
                tile.paste(crop, ((TILE[0]-crop.width)//2, 20))
                ImageDraw.Draw(tile).text((6, 3), f"Source page {candidate['page']}, region {i+1}", fill='black')
                pixel_records.append({'id': candidate['id'], 'page': candidate['page'],
                                      'bbox': candidate['bbox'], 'tile_pixels': TILE[0]*TILE[1]})
            board.paste(tile, ((i%2)*TILE[0], (i//2)*TILE[1]))
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    board.save(output)
    return pixel_records


def run(case, api, arm, workdir):
    from .common import answer_result, extract_json
    if arm not in ARMS:
        raise ValueError(arm)
    if any(k in case for k in ('answer', 'reference_answer', 'gt', 'ground_truth')):
        raise ValueError('Inference cases must not contain reference labels')
    pages = case.get('candidate_pages', case.get('candidate_pages1based', []))[:5]
    if not pages:
        pages = list(range(1, min(5, int(case['n_pages'])) + 1))
    proposal_prompt = (
        'Inspect the pages to propose at most 16 small evidence regions for this question: '
        + case['question'] + '\nInclude focal content, its row/entity labels, column/period labels, '
        'units, and possible footnotes, plus plausible nearby distractor regions. Do not answer. '
        'Return JSON {"candidates":[{"page":1,"bbox":[x0,y0,x1,y1],'
        '"role":"value|row_label|column_label|unit|caption|footnote|reference|other",'
        '"query_overlap":0.0,"relation_score":0.0,"distance":0.0,"same_row":0.0,'
        '"same_column":0.0,"page_offset":0.0,"focus_overlap":0.0}]}. '
        'All coordinates are normalized 0..1. Scores are 0..1: query_overlap is lexical relevance; '
        'relation_score is whether this region structurally attaches to a focal region; distance '
        'is normalized geometric distance; focus_overlap measures direct focal value coverage. '
        'Use the supplied physical page numbers. All regions must have positive area.')
    proposal = api.ask(case, 'i3-propose', proposal_prompt, pages, max_tokens=2048, temperature=0)
    candidates = clean_candidates(extract_json(proposal), pages)
    if not candidates:
        return {'answer': '', 'valid': False, 'trace': [proposal], 'known_failure': True,
                'mechanism': {'reason': 'invalid_region_proposals', 'arm': arm}}
    root = Path(case.get('vision_artifact_root', ART))
    head_path = root / 'selectors' / ('bbox.json' if arm == 'i3_bbox' else 'relation.json')
    head = json.loads(head_path.read_text())
    selected = select_candidates(candidates, head)
    board = Path(workdir) / f"{case['sample_id']}-{arm}-crops.png"
    pixels = crop_board(case['pdf_path'], selected, board)
    response = api.ask(case, arm+'-answer',
        'Answer using these source-attributed document crops. Question: ' + case['question'] +
        '\nReturn JSON {"answer":"..."}. If evidence is insufficient, state that clearly.',
        [], images=[str(board.resolve())], max_tokens=2048, temperature=0)
    result = answer_result(response, trace=[proposal, response], mechanism={
        'head_sha256': sha(head_path), 'selector_condition': head['condition'],
        'candidate_count': len(candidates), 'selected': pixels, 'fixed_image_pixels': 768*512,
        'fixed_crop_slots': NUM_CROPS, 'selection_scores': {c['id']: score(head, c) for c in candidates},
        'training_source': 'procedural_only', 'head_delta_l2': head['parameter_delta_l2']})
    result['known_failure'] = not result['valid']
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=['train-selector', 'check'])
    parser.add_argument('--artifact-root', default=str(ART))
    parser.add_argument('--steps', type=int, default=400)
    args = parser.parse_args()
    if args.command == 'train-selector':
        result = train_selectors(args.artifact_root, args.steps)
    else:
        result = check_data(args.artifact_root)
        for condition in ('bbox', 'relation'):
            head = json.loads((Path(args.artifact_root)/'selectors'/f'{condition}.json').read_text())
            if head['parameter_delta_l2'] <= 0 or head['first_gradient_norm'] <= 0:
                raise RuntimeError('Selector is not trained')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
