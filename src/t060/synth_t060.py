"""T060 procedural supervision. No benchmark file or label is consumed.

The answer-training and equivariance-training arms use byte-identical pairs.
Only their loss differs. All transformations are executed on a symbolic source
and checked by the same independent lookup program before images are rendered.
"""
from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
import random

ART = Path('/home/yzx/doct/artifacts/T060/vision')
SEED = 2026111105
DIGITS = '123456789'
SIZE = (672, 512)
FONT = '/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf'
ENTITIES = {
    'train': ['Amber', 'Birch', 'Cedar', 'Dune', 'Elm', 'Falcon', 'Grove', 'Harbor'],
    'test': ['Iris', 'Juniper', 'Kestrel', 'Linden', 'Maple', 'Nova', 'Oak', 'Pine'],
}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')


def read_jsonl(path):
    return [json.loads(s) for s in Path(path).read_text().splitlines() if s.strip()]


def write_jsonl(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in rows))


def symbolic_answer(scene):
    """A two-hop join, independent of display order and visual coordinates."""
    code = dict(scene['directory'])[scene['entity']]
    record = next(row for row in scene['table'] if row['code'] == code)
    return record['values'][scene['period']]


def make_scene(split, index):
    rng = random.Random(SEED + (0 if split == 'train' else 10**9) + 104729 * index)
    entities = rng.sample(ENTITIES[split], 4)
    codes = rng.sample(['AX', 'BK', 'CZ', 'DW', 'EU', 'FV', 'GY', 'HZ'], 4)
    numbers = rng.sample([a + b for a in DIGITS for b in DIGITS], 12)
    directory = list(zip(entities, codes))
    table = [{'code': code, 'values': dict(zip(['Alpha', 'Beta', 'Gamma'], numbers[i*3:i*3+3]))}
             for i, code in enumerate(codes)]
    rng.shuffle(directory)
    rng.shuffle(table)
    return {'id': f'T060-{split}-{index:04d}', 'split': split,
            'seed': SEED + (0 if split == 'train' else 10**9) + 104729 * index,
            'template': (index % 2) + (0 if split == 'train' else 2),
            'directory': directory, 'table': table, 'entity': rng.choice(entities),
            'period': rng.choice(['Alpha', 'Beta', 'Gamma']), 'page_order': ['directory', 'table']}


def transform_scene(scene, kind):
    out = copy.deepcopy(scene)
    rng = random.Random(scene['seed'] + 33554467)
    mapping = {d: d for d in DIGITS}
    if kind == 'equivariance':
        # A derangement: every target digit changes, and lengths remain fixed.
        shift = rng.randrange(1, len(DIGITS))
        mapping = dict(zip(DIGITS, DIGITS[shift:] + DIGITS[:shift]))
        for row in out['table']:
            row['values'] = {period: ''.join(mapping[d] for d in value)
                             for period, value in row['values'].items()}
    elif kind != 'invariance':
        raise ValueError(kind)
    # Reordering is legal because table and directory identifiers remain bound.
    out['directory'] = list(reversed(out['directory']))
    out['table'] = out['table'][1:] + out['table'][:1]
    out['page_order'] = list(reversed(out['page_order']))
    out['id'] += '-transformed'
    expected = ''.join(mapping[d] for d in symbolic_answer(scene))
    if symbolic_answer(out) != expected:
        raise AssertionError('Illegal answer transformation')
    return out, mapping


def render(scene, page_kind):
    from PIL import Image, ImageDraw, ImageFont
    image = Image.new('RGB', SIZE, 'white')
    draw = ImageDraw.Draw(image)
    def font(size):
        return ImageFont.truetype(FONT, size)
    template = scene['template']
    left = [32, 48, 24, 56][template]
    top = [142, 160, 122, 180][template]
    row_h = [62, 57, 66, 54][template]
    color = ['#e7eef5', '#edf2e3', '#f6e6ed', '#e7f2f0'][template]
    title = 'Entity code directory' if page_kind == 'directory' else 'Recorded amounts by period'
    draw.text((left, 28), title, font=font(25), fill='#1c2c3b')
    draw.text((left, 72), 'Use the directory codes to join both pages.', font=font(17), fill='#374b5c')
    if page_kind == 'directory':
        widths = [300, 230]
        columns = ['Entity', 'Code']
        rows = [[entity, code] for entity, code in scene['directory']]
    else:
        widths = [130, 130, 130, 140]
        columns = ['Code', 'Alpha', 'Beta', 'Gamma']
        rows = [[r['code'], *[r['values'][p] for p in columns[1:]]] for r in scene['table']]
    x_positions = [left]
    for width in widths:
        x_positions.append(x_positions[-1] + width)
    for i, row in enumerate([columns, *rows]):
        y = top + i * row_h
        draw.rectangle((left, y, x_positions[-1], y + row_h), fill=color if i == 0 else 'white', outline='#93a7b4')
        for j, word in enumerate(row):
            draw.text((x_positions[j] + 12, y + 17), str(word), font=font(21), fill='#182c3a')
    draw.text((left, 470), 'Synthetic audit record. Units are counts.', font=font(15), fill='#526373')
    return image


def row_for(scene, root):
    paths = []
    for idx, kind in enumerate(scene['page_order']):
        path = Path(root) / 'images' / f"{scene['id']}-{idx}-{kind}.png"
        path.parent.mkdir(parents=True, exist_ok=True)
        render(scene, kind).save(path)
        paths.append(str(path.resolve()))
    prompt = (f"What is the recorded amount for {scene['entity']} in the {scene['period']} period? "
              'Join the entity code directory to the amounts table. Pages may be out of order. '
              'Return only JSON with one string field answer containing the two-digit amount.')
    return {'id': scene['id'], 'image_paths': paths, 'prompt': prompt,
            'answer': json.dumps({'answer': symbolic_answer(scene)}, separators=(',', ':'))}


def selector_answer(scene):
    row = scene['rows'].index(scene['query_entity'])
    col = scene['columns'].index(scene['query_period'])
    return scene['values'][row][col] * scene['scale']


def selector_intervention(scene, block_index):
    changed = copy.deepcopy(scene)
    if block_index == 0:
        changed['values'][0][0] += 100
    elif block_index == 1:
        changed['rows'][0], changed['rows'][1] = changed['rows'][1], changed['rows'][0]
    elif block_index == 2:
        changed['columns'][0], changed['columns'][1] = changed['columns'][1], changed['columns'][0]
    elif block_index == 3:
        changed['scale'] = 1000
    elif block_index == 4:
        changed['values'][2][2] += 100
    elif block_index == 5:
        changed['rows'][1], changed['rows'][2] = changed['rows'][2], changed['rows'][1]
    elif block_index == 6:
        changed['columns'][1], changed['columns'][2] = changed['columns'][2], changed['columns'][1]
    elif block_index == 7:
        changed['caption'] = 'Revised decorative caption'
    else:
        raise ValueError(block_index)
    return changed


def selector_rows(split, count=256):
    """Ground necessity in lawful interventions, rather than hand-named rewards.

    Each example has the same focal cell and five possible companion blocks.
    Swapping a target row/column label changes which number answers the query,
    while modifying a non-target label does not. Labels record that difference.
    Numeric regions are ordinary bbox-coverage positives; critical metadata is
    positive only in the relation condition. Both heads see identical features.
    """
    rng = random.Random(SEED + (0 if split == 'train' else 10**9) + 991)
    rows = []
    for idx in range(count):
        vals = rng.sample(range(11, 99), 9)
        scene = {'rows': ['Target', 'Other', 'Third'], 'columns': ['Alpha', 'Beta', 'Gamma'],
                 'values': [vals[i:i+3] for i in (0, 3, 6)], 'scale': 1,
                 'query_entity': 'Target', 'query_period': 'Alpha', 'caption': 'Illustrative record'}
        base = selector_answer(scene)
        blocks = [
            ('value', True, base, 1.0, 1.0),
            ('row_label', False, vals[3], 0.2, 1.0),
            ('column_label', False, vals[1], 0.2, 1.0),
            ('unit', False, base * 1000, 0.1, 1.0),
            ('value', True, base, 0.85, 0.0),
            ('row_label', False, base, 0.15, 0.0),
            ('column_label', False, base, 0.1, 0.0),
            ('caption', False, base, 0.1, 0.0),
        ]
        for j, (role, bbox_positive, _, overlap, linked) in enumerate(blocks):
            # Geometry varies independently; necessity follows the executable
            # intervention (row/column swap, unit rescale, or irrelevant edit).
            candidate = {'id': f'{split}-{idx}-{j}', 'role': role,
                         'query_overlap': min(1., max(0., overlap + rng.uniform(-.1, .1))),
                         'relation_score': min(1., max(0., linked + rng.uniform(-.2, .1))),
                         'distance': rng.random(), 'area': rng.uniform(.02, .2),
                         'same_row': float(role == 'row_label' and bool(linked)),
                         'same_column': float(role == 'column_label' and bool(linked)),
                         'page_offset': float(rng.randrange(2)),
                         'focus_overlap': 1. if j == 0 else (.4 if j == 4 else 0.)}
            changed_answer = selector_answer(selector_intervention(scene, j))
            necessary = changed_answer != base
            rows.append({'split': split, 'scene_id': f'selector-{split}-{idx}',
                         'candidate': candidate, 'bbox_label': int(bbox_positive),
                         'relation_label': int(necessary),
                         'witness': {'before_answer': base, 'after_answer': changed_answer,
                                     'intervention': role if necessary else 'irrelevant_edit',
                                     'changes_answer': necessary, 'block_index': j,
                                     'source': scene}})
    return rows


def prepare(root=ART, train_count=128, test_count=32):
    root = Path(root).resolve()
    manifest_path = root / 'data_manifest.json'
    if manifest_path.exists():
        old = json.loads(manifest_path.read_text())
        if old['train_count'] != train_count or old['test_count'] != test_count:
            raise ValueError('Existing data preparation has a different configuration')
        check_data(root)
        return old
    sources = []
    files = []
    for split, count in [('train', train_count), ('test', test_count)]:
        pairs = []
        for index in range(count):
            scene = make_scene(split, index)
            kind = 'invariance' if index % 2 == 0 else 'equivariance'
            transformed, mapping = transform_scene(scene, kind)
            left, right = row_for(scene, root), row_for(transformed, root)
            pairs.append({'id': scene['id'], 'split': split, 'kind': kind,
                          'mapping': mapping, 'left': left, 'right': right,
                          'template': scene['template'], 'seed': scene['seed']})
            sources.append({'left': scene, 'right': transformed, 'kind': kind, 'mapping': mapping})
            files.extend(left['image_paths'] + right['image_paths'])
        pairs_path = root / f'{split}_pairs.jsonl'
        write_jsonl(pairs_path, pairs)
        selector_path = root / f'{split}_selector.jsonl'
        write_jsonl(selector_path, selector_rows(split, 256 if split == 'train' else 64))
        files.extend([str(pairs_path), str(selector_path)])
    source_path = root / 'symbolic_sources.jsonl'
    write_jsonl(source_path, sources)
    files.append(str(source_path))
    manifest = {'version': 1, 'seed': SEED, 'train_count': train_count, 'test_count': test_count,
                'train_templates': [0, 1], 'test_templates': [2, 3],
                'supervision': 'procedural_only_no_benchmark_labels',
                'same_pair_file_for_both_training_conditions': True,
                'sources_sha256': sha(__file__),
                'files': [{'path': f, 'sha256': sha(f)} for f in files]}
    write_json(manifest_path, manifest)
    check_data(root)
    return manifest


def check_data(root=ART):
    root = Path(root)
    manifest = json.loads((root / 'data_manifest.json').read_text())
    for record in manifest['files']:
        if sha(record['path']) != record['sha256']:
            raise ValueError('Prepared data changed: ' + record['path'])
    train, test = [read_jsonl(root / f'{s}_pairs.jsonl') for s in ('train', 'test')]
    if {p['template'] for p in train} & {p['template'] for p in test}:
        raise ValueError('Template leakage')
    if {p['seed'] for p in train} & {p['seed'] for p in test}:
        raise ValueError('Seed leakage')
    sources = read_jsonl(root / 'symbolic_sources.jsonl')
    pair_by_id = {p['id']: p for p in train + test}
    for record in sources:
        left, right = record['left'], record['right']
        a, b = symbolic_answer(left), symbolic_answer(right)
        if b != ''.join(record['mapping'][d] for d in a):
            raise ValueError('Illegal transform')
        if record['kind'] == 'equivariance' and a == b:
            raise ValueError('Trivial equivariance')
        if record['kind'] == 'invariance' and a != b:
            raise ValueError('Broken invariance')
        pair = pair_by_id[left['id']]
        if any(json.loads(pair[k]['answer'])['answer'] != symbolic_answer(record[k]) for k in ('left', 'right')):
            raise ValueError('Rendered row label disagrees with source program')
        for side in ('left', 'right'):
            if len(pair[side]['image_paths']) != 2:
                raise ValueError('Two-page budget violation')
    for split in ('train', 'test'):
        for row in read_jsonl(root/f'{split}_selector.jsonl'):
            witness = row['witness']
            before = selector_answer(witness['source'])
            after = selector_answer(selector_intervention(witness['source'], witness['block_index']))
            if before != witness['before_answer'] or after != witness['after_answer']:
                raise ValueError('Invalid executable selector witness')
            if row['relation_label'] != int(before != after):
                raise ValueError('Relation label is not supported by lawful intervention')
    answers = {json.loads(p['left']['answer'])['answer'] for p in train + test}
    if len(answers) < 8:
        raise ValueError('Degenerate constant-answer data')
    return {'passed': True, 'train_pairs': len(train), 'test_pairs': len(test),
            'distinct_answers': len(answers), 'template_overlap': 0, 'seed_overlap': 0}
