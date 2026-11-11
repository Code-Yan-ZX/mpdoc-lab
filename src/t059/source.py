"""Load the exact historical DocLens input and bind it to its original response.

The reader deliberately never loads historical labels or references. Source wire
is treated as immutable: paths and hashes come from the existing request ledger.
"""
from __future__ import annotations

import base64
import copy
import gzip
import hashlib
import io
import json
import re
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
JOURNAL = ROOT / 'research/results/T057/generation_requests.jsonl'
RESULTS = ROOT / 'research/results/T057/arms/L/results.jsonl'
PUBLIC = Path('/home/yzx/doct/artifacts/T057/public_cases.jsonl')


def rows(path):
    with Path(path).open() as stream:
        return [json.loads(line) for line in stream if line.strip()]


def sha(data):
    return hashlib.sha256(data).hexdigest()


def read_spec(spec, compressed=False):
    raw = Path(spec['path']).read_bytes()
    if sha(raw) != spec['sha256']:
        raise ValueError('Historical wire hash mismatch: ' + spec['path'])
    return json.loads(gzip.decompress(raw) if compressed else raw)


def one(items, name):
    if len(items) != 1:
        raise ValueError(f'Expected exactly one {name}; got {len(items)}')
    return items[0]


def image_inventory(parts):
    inventory = []
    for part in parts:
        if part.get('type') != 'image_url':
            continue
        url = part['image_url']['url']
        if not url.startswith(('data:image/png;base64,', 'data:image/jpeg;base64,')):
            raise ValueError('Only embedded historical page images are accepted')
        data = base64.b64decode(url.split(',', 1)[1], validate=True)
        with Image.open(io.BytesIO(data)) as image:
            width, height = image.size
        inventory.append(dict(sha256=sha(data), bytes=len(data), width=width, height=height,
                              pixels=width * height))
    return inventory


def page_pool(parts):
    """Extract the original full-page screenshot and Markdown, excluding crops."""
    pool = []
    for i, part in enumerate(parts):
        if part.get('type') != 'text':
            continue
        match = re.fullmatch(r'---- Screenshot of page (\d+) ----\s*', part.get('text', ''))
        if not match:
            continue
        page = int(match.group(1))
        if i + 3 >= len(parts) or parts[i+1].get('type') != 'image_url':
            raise ValueError('Screenshot marker missing full-page image')
        marker, markdown = parts[i+2:i+4]
        if marker.get('type') != 'text' or not re.fullmatch(
                rf'---- Markdown of page {page} ----\s*', marker.get('text', '')):
            raise ValueError('Screenshot and OCR markers disagree')
        if markdown.get('type') != 'text':
            raise ValueError('Original OCR content is missing')
        pool.append(dict(page=page, parts=copy.deepcopy(parts[i:i+4])))
    if not pool or len({p['page'] for p in pool}) != len(pool):
        raise ValueError('Empty/duplicated physical-page source pool')
    return pool


def load_case(sample_id):
    """Load one public case plus sampler/adjudicator wire, validating identities."""
    public = one([r for r in rows(PUBLIC) if r['sample_id'] == sample_id], 'public case')
    result = one([r for r in rows(RESULTS) if r['sample_id'] == sample_id], 'L result')
    for key in ('sample_id', 'split', 'pdf_sha256', 'input', 'seed'):
        if public[key] != result[key]:
            raise ValueError('Public/result identity mismatch: ' + key)
    events = [e for e in rows(JOURNAL) if e.get('arm') == 'L' and e.get('event') == 'end'
              and e.get('sample_id') == sample_id]
    chosen = {}
    for stage in ('AnswerSampler', 'Adjudicator'):
        event = one([e for e in events if stage in e.get('stage', '')], stage)
        if event.get('status_code') != 200 or event.get('outcome') != 'received':
            raise ValueError(stage + ' did not yield a known successful HTTP response')
        chosen[stage] = (event, read_spec(event['request'], True), read_spec(event['response']))
    sampler_event, sampler_req, sampler_resp = chosen['AnswerSampler']
    adjud_event, adjud_req, adjud_resp = chosen['Adjudicator']
    official = result['official_result']
    choices = sampler_resp.get('choices', [])
    if len(choices) != 8 or any(c['message']['content'] != official[f'cand{i}_response']
                                for i, c in enumerate(choices, 1)):
        raise ValueError('Original eight sampler choices do not match case record')
    if adjud_resp['choices'][0]['message']['content'] != official['adjudicator_response']:
        raise ValueError('Original adjudicator response does not match case record')
    sampler_user = one([m for m in sampler_req['messages'] if m['role'] == 'user'], 'sampler user')
    adjud_user = one([m for m in adjud_req['messages'] if m['role'] == 'user'], 'adjudicator user')
    source = sampler_user['content']
    if not isinstance(source, list) or not isinstance(adjud_user['content'], list):
        raise ValueError('Unexpected original multimodal message structure')
    images = image_inventory(source)
    pages = page_pool(source)
    if [x['page'] for x in pages] != result['candidate_pages']:
        raise ValueError('Actual source page order disagrees with stored candidate pages')
    if not images:
        raise ValueError('No source images in historical sampler input')
    return dict(sample_id=sample_id, split=public['split'], pdf_sha256=public['pdf_sha256'],
                historical_seed=public['seed'], source_parts=copy.deepcopy(source),
                historical_adjudicator_request=adjud_req,
                historical_sampler_request=sampler_event['request'],
                historical_sampler_response=sampler_event['response'],
                historical_adjudicator_request_spec=adjud_event['request'],
                historical_adjudicator_response=adjud_event['response'],
                historical_adjudicator_text=official['adjudicator_response'],
                historical_predicted_answer=result['predicted_answer'],
                image_inventory=images, page_pool=pages)
