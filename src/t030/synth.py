"""Pure procedural images and paired ledger-repair supervision for T030.

No benchmark document, model, API, or reference answer is read. The two training
conditions compare corruption DATA PACKAGES: their contrast does not isolate the
effect of answer-invariant corruption from other corruption-distribution changes.
"""
from __future__ import annotations

import argparse
from collections import Counter
import copy
import hashlib
import json
import math
from pathlib import Path
import random

from PIL import Image, ImageDraw, ImageFont, __version__ as PILLOW_VERSION

from .core import ART, OUT, SEED, apply_output, canonical, digest, repair_prompt, sha, target_patch

SYNTH_ART = ART / 'synthetic'
TRAIN_OUT = OUT / 'training'
FONT = Path('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf')
FONT_BOLD = Path('/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf')
SIZE = (768, 512)
CONDITIONS = ('ordinary_data', 'intervention_data')
MODES = ('patch', 'rewrite')
ENTITIES = ('Amber', 'Birch', 'Cedar', 'Delta', 'Elm', 'Falcon', 'Grove', 'Harbor',
            'Iris', 'Juniper', 'Kestrel', 'Linden', 'Maple', 'Nova', 'Oak', 'Pine',
            'Quartz', 'River', 'Spruce', 'Terra', 'Umber', 'Vale', 'Willow', 'Xenon',
            'Yarrow', 'Zenith', 'Acorn', 'Beacon', 'Cobalt', 'Dune', 'Ember', 'Flint',
            'Glacier', 'Hazel', 'Indigo', 'Jasper', 'Lagoon', 'Meadow', 'Nimbus', 'Orchid')
METRICS = (('Units sold', 'units'), ('Orders fulfilled', 'orders'),
           ('Energy produced', 'MWh'), ('Service requests', 'requests'))
COLORS = ('#2463a5', '#c67925', '#338568')


def font(size: int, bold: bool = False):
    return ImageFont.truetype(str(FONT_BOLD if bold else FONT), size)


def centered(draw, xy, text, fnt, fill='#172b3a'):
    box = draw.textbbox((0, 0), text, font=fnt)
    draw.text((xy[0] - (box[2] - box[0]) / 2, xy[1]), text, font=fnt, fill=fill)


def render_source(source: dict) -> Image.Image:
    """Exactly reconstruct an RGB source image from its source manifest row."""
    table = source['table']
    image = Image.new('RGB', SIZE, '#ffffff')
    d = ImageDraw.Draw(image)
    d.rectangle((0, 0, SIZE[0], 6), fill='#2463a5')
    d.text((34, 22), table['metric'], font=font(27, True), fill='#172b3a')
    d.text((35, 60), 'Annual results by company', font=font(17), fill='#4e6575')
    d.text((35, 86), f"Unit: {table['unit']}", font=font(16), fill='#4e6575')
    entities, years, values = table['entities'], table['years'], table['values']
    if source['render_kind'] == 'table':
        left, top, row_h = 36, 137, 58
        widths = [228, 154, 154, 154]
        xs = [left]
        for width in widths:
            xs.append(xs[-1] + width)
        d.rectangle((left, top, xs[-1], top + row_h), fill='#e4edf4')
        d.text((left + 16, top + 17), 'Company', font=font(19, True), fill='#172b3a')
        for j, year in enumerate(years):
            centered(d, ((xs[j + 1] + xs[j + 2]) / 2, top + 17), year, font(19, True))
        for i, entity in enumerate(entities):
            y = top + row_h * (i + 1)
            d.rectangle((left, y, xs[-1], y + row_h), fill='#f4f7f9' if i % 2 == 0 else '#ffffff')
            d.text((left + 16, y + 17), entity, font=font(20), fill='#172b3a')
            for j, value in enumerate(values[i]):
                centered(d, ((xs[j + 1] + xs[j + 2]) / 2, y + 16), str(value), font(21))
        for x in xs:
            d.line((x, top, x, top + row_h * 5), fill='#b2c4d1', width=1)
        for i in range(6):
            d.line((left, top + row_h * i, xs[-1], top + row_h * i), fill='#b2c4d1', width=1)
    else:
        left, right, top, bottom = 65, 730, 170, 425
        ymax = int(math.ceil(max(max(row) for row in values) / 50) * 50)
        for k in range(5):
            value = ymax * k / 4
            y = bottom - (bottom - top) * k / 4
            d.line((left, y, right, y), fill='#e2e8ed', width=1)
            label = str(int(value)) if value == int(value) else str(value)
            d.text((17, y - 7), label, font=font(13), fill='#4e6575')
        d.line((left, top, left, bottom), fill='#718593', width=2)
        d.line((left, bottom, right, bottom), fill='#718593', width=2)
        group_w = (right - left) / 4
        bar_w, gap = 30, 7
        for i, entity in enumerate(entities):
            start = left + i * group_w + (group_w - (3 * bar_w + 2 * gap)) / 2
            for j, value in enumerate(values[i]):
                x = start + j * (bar_w + gap)
                y = bottom - value / ymax * (bottom - top)
                d.rectangle((x, y, x + bar_w, bottom - 1), fill=COLORS[j])
                centered(d, (x + bar_w / 2, y - 20), str(value), font(14, True))
            centered(d, (left + (i + 0.5) * group_w, bottom + 13), entity, font(16))
        for j, year in enumerate(years):
            x = 211 + 127 * j
            d.rectangle((x, 125, x + 19, 142), fill=COLORS[j])
            d.text((x + 27, 124), year, font=font(16), fill='#172b3a')
    d.text((35, 477), 'Illustrative data; exact values are printed.', font=font(13), fill='#4e6575')
    d.text((640, 477), 'Physical page 1', font=font(12), fill='#4e6575')
    return image


def program_answer(records: list, program: dict) -> int:
    values = {r['id']: int(r['value']) for r in canonical(records)}
    args = [values[sid] for sid in program['record_ids']]
    if program['op'] == 'sum':
        return sum(args)
    if program['op'] == 'difference' and len(args) == 2:
        return args[0] - args[1]
    raise ValueError(program)


def source_record(table: dict, row: int, col: int, sid: str, kind: str) -> dict:
    return {'id': sid, 'entity': table['entities'][row], 'time': table['years'][col],
            'metric': table['metric'], 'value': str(table['values'][row][col]),
            'unit': table['unit'], 'page': 1,
            # No target numeric value is embedded in draft textual evidence.
            'evidence': f"{kind.title()}: {table['entities'][row]}, {table['years'][col]}, {table['metric']}."}


def make_source(split: str, index: int, total: int) -> dict:
    assert total % 4 == 0
    source_seed = SEED + (0 if split == 'train' else 1_000_000_007) + index * 104729
    rng = random.Random(source_seed)
    entities = rng.sample(ENTITIES, 4)
    first_year = rng.randrange(2018, 2027)
    years = [str(first_year + i) for i in range(3)]
    metric, unit = rng.choice(METRICS)
    flat = rng.sample(range(11, 180), 12)
    table = {'entities': entities, 'years': years, 'metric': metric, 'unit': unit,
             'values': [flat[i * 3:i * 3 + 3] for i in range(4)]}
    kind = 'table' if index % 2 == 0 else 'bar chart'
    source_id = f'T030-syn-{split}-{index:04d}'
    block = index // (total // 4)
    clean = block == 0
    corruption_type = ('clean', 'neighbor_entity', 'year_mismatch', 'equal_answer_swap')[block]
    op = 'sum' if block == 3 or (clean and index % 2) else 'difference'
    row0, row1 = rng.sample(range(4), 2)
    col = rng.randrange(3)
    records = canonical([source_record(table, row0, col, 'r0', kind),
                         source_record(table, row1, col, 'r1', kind)])
    if op == 'sum':
        question = (f"What is the combined {metric.lower()} for {entities[row0]} and "
                    f"{entities[row1]} in {years[col]}? Give their sum in {unit}.")
    else:
        question = (f"What is the difference in {metric.lower()} between {entities[row0]} "
                    f"and {entities[row1]} in {years[col]}? Subtract the second company's "
                    f"value from the first company's value and answer in {unit}.")
    source = {'source_id': source_id, 'split': split, 'source_seed': source_seed,
              'index': index, 'render_kind': kind, 'table': table,
              'question': question, 'pages': [1], 'correct_records': records,
              'program': {'op': op, 'record_ids': ['r0', 'r1']},
              'clean': clean, 'hard_corruption_type': corruption_type,
              'target_cells': [[row0, col], [row1, col]],
              'image_path': str(SYNTH_ART / 'images' / f'{source_id}.png')}
    return source


def corrupt(source: dict, condition: str) -> tuple[list, str, dict]:
    correct = source['correct_records']
    draft = copy.deepcopy(correct)
    if source['clean']:
        return draft, 'clean', {}
    table = source['table']
    row, col = source['target_cells'][0]
    if condition == 'ordinary_data':
        rng = random.Random(source['source_seed'] + 20_000_003)
        candidates = [(i, j) for i in range(4) for j in range(3) if (i, j) != (row, col)]
        other_row, other_col = rng.choice(candidates)
        kind = 'random_answer_changing'
        draft[0]['value'] = str(table['values'][other_row][other_col])
        origin = {'record_id': 'r0', 'value_from_cell': [other_row, other_col]}
    elif source['hard_corruption_type'] == 'neighbor_entity':
        other_row = row + 1 if row < 3 else row - 1
        draft[0]['value'] = str(table['values'][other_row][col])
        kind = 'neighbor_entity'
        origin = {'record_id': 'r0', 'value_from_cell': [other_row, col]}
    elif source['hard_corruption_type'] == 'year_mismatch':
        other_col = col + 1 if col < 2 else col - 1
        draft[0]['value'] = str(table['values'][row][other_col])
        kind = 'year_mismatch'
        origin = {'record_id': 'r0', 'value_from_cell': [row, other_col]}
    else:
        assert source['hard_corruption_type'] == 'equal_answer_swap'
        draft[0]['value'], draft[1]['value'] = draft[1]['value'], draft[0]['value']
        kind = 'equal_answer_swap'
        origin = {'swapped_record_ids': ['r0', 'r1']}
    return canonical(draft), kind, origin


def make_rows(source: dict, condition: str) -> list:
    draft, kind, origin = corrupt(source, condition)
    correct = source['correct_records']
    before = program_answer(draft, source['program'])
    after = program_answer(correct, source['program'])
    same = before == after
    assert same == (source['clean'] or kind == 'equal_answer_swap')
    assert (draft == correct) == source['clean']
    rows = []
    for mode in MODES:
        target = target_patch(draft, correct) if mode == 'patch' else {'records': correct}
        assert apply_output(draft, target, mode, source['pages']) == correct
        if source['clean']:
            assert target == ({'edits': []} if mode == 'patch' else {'records': draft})
        metadata = {
            'split': source['split'], 'output_mode': mode,
            'source_seed': source['source_seed'], 'question': source['question'],
            'pages': source['pages'], 'draft': draft, 'correct_records': correct,
            'program': source['program'], 'corruption_type': kind,
            'corruption_origin': origin, 'clean': source['clean'], 'same_answer': same,
            'draft_program_answer': before, 'correct_program_answer': after,
            'render_kind': source['render_kind'], 'table': source['table'],
            'target_cells': source['target_cells'], 'image_sha256': source['image_sha256'],
            'source_manifest_sha256': digest(source),
            'condition_interpretation': 'corruption data package; not an isolated invariance effect',
        }
        rows.append({'id': f"{source['source_id']}:{condition}:{mode}",
                     'image_path': source['image_path'],
                     'prompt': repair_prompt(source['question'], draft, mode, source['pages']),
                     'answer': json.dumps(target, ensure_ascii=False, sort_keys=True),
                     'condition': condition, 'source_id': source['source_id'], 'metadata': metadata})
    return rows


def jsonl_bytes(rows: list) -> bytes:
    return ''.join(json.dumps(r, ensure_ascii=False, sort_keys=True) + '\n' for r in rows).encode()


def verify_rows(sources: list, datasets: dict) -> dict:
    source_by_id = {s['source_id']: s for s in sources}
    assert len(source_by_id) == 152
    by_split = {split: [s for s in sources if s['split'] == split] for split in ('train', 'val')}
    assert len(by_split['train']) == 128 and len(by_split['val']) == 24
    assert not ({s['image_sha256'] for s in by_split['train']} &
                {s['image_sha256'] for s in by_split['val']})
    assert len({s['image_sha256'] for s in sources}) == 152
    for source in sources:
        assert sha(source['image_path']) == source['image_sha256']
        assert len({v for row in source['table']['values'] for v in row}) == 12
        assert canonical(source['correct_records']) == source['correct_records']
        for record in source['correct_records']:
            table = source['table']
            i, j = table['entities'].index(record['entity']), table['years'].index(record['time'])
            assert int(record['value']) == table['values'][i][j]
            assert record['metric'] == table['metric'] and record['unit'] == table['unit']
            assert record['page'] == 1
    result = {}
    for split, expected_sources in [('train', 128), ('val', 24)]:
        grouped = {}
        for condition in CONDITIONS:
            rows = datasets[(split, condition)]
            assert len(rows) == expected_sources * 2
            assert len({r['id'] for r in rows}) == len(rows)
            assert Counter(r['metadata']['output_mode'] for r in rows) == {'patch': expected_sources, 'rewrite': expected_sources}
            source_rows = [r for r in rows if r['metadata']['output_mode'] == 'patch']
            counts = Counter(r['metadata']['corruption_type'] for r in source_rows)
            expected = ({'clean': expected_sources // 4, 'random_answer_changing': expected_sources * 3 // 4}
                        if condition == 'ordinary_data' else
                        {k: expected_sources // 4 for k in ('clean', 'neighbor_entity', 'year_mismatch', 'equal_answer_swap')})
            assert counts == expected
            for row in rows:
                m = row['metadata']
                assert row['prompt'] == repair_prompt(m['question'], m['draft'], m['output_mode'], m['pages'])
                output = json.loads(row['answer'])
                assert apply_output(m['draft'], output, m['output_mode'], [1]) == canonical(m['correct_records'])
                assert m['same_answer'] == (program_answer(m['draft'], m['program']) == program_answer(m['correct_records'], m['program']))
                if m['clean']:
                    assert canonical(m['draft']) == canonical(m['correct_records'])
            grouped[condition] = {(r['source_id'], r['metadata']['output_mode']): r for r in rows}
            result[f'{split}:{condition}'] = {'rows': len(rows), 'sources': expected_sources,
                                               'source_corruption_counts': dict(counts)}
        assert grouped['ordinary_data'].keys() == grouped['intervention_data'].keys()
        for key, ordinary in grouped['ordinary_data'].items():
            hard = grouped['intervention_data'][key]
            assert ordinary['image_path'] == hard['image_path']
            for field in ('question', 'correct_records', 'program', 'clean', 'table', 'output_mode', 'image_sha256'):
                assert ordinary['metadata'][field] == hard['metadata'][field]
    return result


def dataset_path(split: str, condition: str) -> Path:
    return TRAIN_OUT / (f'{condition}.jsonl' if split == 'train' else condition.replace('_data', '_val') + '.jsonl')


def generate(check: bool = False) -> dict:
    assert SEED == 2026102403
    sources, datasets = [], {(split, cond): [] for split in ('train', 'val') for cond in CONDITIONS}
    for split, count in [('train', 128), ('val', 24)]:
        for index in range(count):
            source = make_source(split, index, count)
            path = Path(source['image_path'])
            rendered = render_source(source)
            if check:
                with Image.open(path) as existing:
                    assert existing.mode == 'RGB' and existing.size == SIZE
                    assert existing.tobytes() == rendered.tobytes(), f'Image data mismatch: {path}'
            else:
                path.parent.mkdir(parents=True, exist_ok=True)
                rendered.save(path, format='PNG', optimize=False, compress_level=6)
            source['image_sha256'] = sha(path)
            sources.append(source)
            for condition in CONDITIONS:
                datasets[(split, condition)].extend(make_rows(source, condition))
    verified = verify_rows(sources, datasets)
    manifest_path = SYNTH_ART / 'sources.jsonl'
    manifest_bytes = jsonl_bytes(sources)
    if check:
        assert manifest_path.read_bytes() == manifest_bytes
    else:
        manifest_path.write_bytes(manifest_bytes)
    output_files = []
    for (split, condition), rows in datasets.items():
        path, payload = dataset_path(split, condition), jsonl_bytes(rows)
        if check:
            assert path.read_bytes() == payload, f'Dataset differs: {path}'
        else:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(payload)
        output_files.append({'path': str(path), 'sha256': sha(path), 'bytes': len(payload),
                             'rows': len(rows), 'split': split, 'condition': condition})
    stats = {'schema_version': 'T030_synthetic_v1', 'seed': SEED,
             'generator': str(Path(__file__).resolve()), 'generator_sha256': sha(Path(__file__).resolve()),
             'source_manifest': {'path': str(manifest_path), 'sha256': sha(manifest_path), 'sources': len(sources)},
             'renderer': {'image_size': list(SIZE), 'mode': 'RGB', 'pillow_version': PILLOW_VERSION,
                          'fonts': [{'path': str(p), 'sha256': sha(p)} for p in (FONT, FONT_BOLD)]},
             'files': output_files, 'verified': verified,
             'benchmark_documents_read': 0, 'new_model_calls': 0, 'new_judge_calls': 0,
             'train_val_source_overlap': 0, 'train_val_image_overlap': 0,
             'condition_interpretation': 'Paired corruption data-package comparison. Neighbor/year corruption and equal-answer swaps change together; no isolated invariance-effect claim.'}
    stats_path = SYNTH_ART / 'trainstats.json'
    payload = (json.dumps(stats, ensure_ascii=False, sort_keys=True, indent=2) + '\n').encode()
    if check:
        assert stats_path.read_bytes() == payload
    else:
        stats_path.write_bytes(payload)
    return {**stats, 'trainstats_path': str(stats_path), 'trainstats_sha256': sha(stats_path)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check', action='store_true', help='Reconstruct and verify all images/data without changing files')
    args = parser.parse_args()
    print(json.dumps(generate(args.check), ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
