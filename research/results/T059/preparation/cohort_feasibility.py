#!/usr/bin/env python3
"""Label-blind inventory of the T057 fixed DocLens cohort and sampler wire.

No model calls, answer judging, or historical ground truth access.
"""
import collections
import gzip
import hashlib
import json
import os
import re
from pathlib import Path

ROOT = Path('/home/yzx/doct/mpdoc-lab')
ART = Path('/home/yzx/doct/artifacts/T057')
OUT = ROOT / 'research/results/T059/preparation/cohort_feasibility.json'


def jsonl(path):
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def main():
    cases = jsonl(ART / 'public_cases.jsonl')
    results = {x['sample_id']: x for x in jsonl(ROOT / 'research/results/T057/arms/L/results.jsonl')}
    journal = jsonl(ROOT / 'research/results/T057/generation_requests.jsonl')
    sampler = collections.defaultdict(list)
    for row in journal:
        if row.get('arm') == 'L' and row.get('event') == 'start' and '/AnswerSampler/' in row.get('stage', ''):
            sampler[row['sample_id']].append(row)
    records = []
    for case in cases:
        sid = case['sample_id']
        result = results[sid]
        assert result['input'] == case['input'], sid
        assert result['split'] == case['split'], sid
        calls = sampler[sid]
        assert len(calls) == 1, (sid, len(calls))
        call = calls[0]
        path = Path(call['request']['path'])
        digest = sha(path)
        assert digest == call['request']['sha256'], sid
        with gzip.open(path, 'rt') as f:
            wire = json.load(f)
        user = [m for m in wire['messages'] if m['role'] == 'user']
        assert len(user) == 1 and isinstance(user[0]['content'], list), sid
        pages = []
        unattributed_images = 0
        for item in user[0]['content']:
            if item.get('type') == 'text':
                match = re.fullmatch(r'\s*---- Screenshot of page (\d+) ----\s*', item.get('text', ''))
                if match:
                    pages.append({'page': int(match.group(1)), 'images': 0})
            elif item.get('type') == 'image_url':
                if pages:
                    pages[-1]['images'] += 1
                else:
                    unattributed_images += 1
        observed_pages = [x['page'] for x in pages]
        assert observed_pages == result['candidate_pages'], (sid, observed_pages, result['candidate_pages'])
        assert not unattributed_images and sum(p['images'] for p in pages) == len(call['images']), sid
        assert all(p['images'] >= 1 for p in pages), sid
        candidates = [result['official_result'].get(f'cand{i}_prediction') for i in range(1, 9)]
        assert all(x is not None for x in candidates), sid
        records.append({
            'sample_id': sid, 'split': case['split'], 'pdf_sha256': case['pdf_sha256'],
            'candidate_prediction_count': len(candidates),
            'exact_string_distinct_count': len({str(x).strip().lower() for x in candidates}),
            'selected_page_count': len(pages), 'wire_image_count': len(call['images']),
            'page_image_counts': pages, 'wire_path': str(path), 'wire_sha256': digest,
        })
    formal = [r for r in records if r['split'] == 'formal']
    interface = [r for r in records if r['split'] == 'interface']
    assert len(formal) == 24 and len(interface) == 2
    assert len({r['pdf_sha256'] for r in formal}) == 24
    assert len({r['pdf_sha256'] for r in interface}) == 2
    assert not ({r['pdf_sha256'] for r in formal} & {r['pdf_sha256'] for r in interface})
    summary = {
        'purpose': 'Label-blind fixed existing-cohort and actual sampler wire feasibility; no generation or grading.',
        'population': 'All T057 formal cases, no sample selection based on labels, with T057 interfaces separate.',
        'historically_exposed': True, 'independent_confirmation': False,
        'formal_cases': len(formal), 'formal_unique_pdfs': len({r['pdf_sha256'] for r in formal}),
        'interface_cases': len(interface),
        'formal_exact_string_unanimous': sum(r['exact_string_distinct_count'] == 1 for r in formal),
        'formal_exact_string_disagree': sum(r['exact_string_distinct_count'] > 1 for r in formal),
        'exact_string_caveat': 'Only lowercase/strip exact strings; disagreement need not be semantic.',
        'formal_sampler_wire_images': sum(r['wire_image_count'] for r in formal),
        'wire_scope': 'File hashes, screenshot marker ordering, image counts, and page grouping only; no individual image/PDF or bbox geometry verification.',
        'protocol_caveat': 'Formal cases are all historical L success; cannot estimate historical execution-failure repair.',
        'input_sha256': {
            str(p): sha(p) for p in [ART / 'public_cases.jsonl',
                                    ROOT / 'research/results/T057/arms/L/results.jsonl',
                                    ROOT / 'research/results/T057/generation_requests.jsonl',
                                    Path(__file__)]
        },
        'cases': records,
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + '\n')
    print(json.dumps({k: v for k, v in summary.items() if k != 'cases'}, ensure_ascii=False))


if __name__ == '__main__':
    main()
