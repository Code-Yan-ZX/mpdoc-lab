"""Offline wire, final-extraction and physical-page audit for fresh T021 runs."""
from __future__ import annotations

import argparse
import base64
from collections import Counter
from functools import lru_cache
import gzip
import hashlib
import json
from pathlib import Path
import re
import subprocess
import time

from src.t021.prepare import OUT, ROOT, read_rows, verify_freeze
from src.t021.response import extract_final, outside_analysis

ART = Path('/home/yzx/doct/artifacts')
METHODS = ('sd', 'sdp', 'docmemo', 'doclens')


def _hash(data):
    return hashlib.sha256(data).hexdigest()


def _file_hash(path):
    return _hash(Path(path).read_bytes())


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _wire(path, expected):
    data = gzip.open(path, 'rb').read()
    _require(_hash(data) == expected, f'Wire content hash mismatch: {path}')
    return json.loads(data)


def _parts(payload):
    return [part for message in payload.get('messages', [])
            if isinstance(message.get('content'), list) for part in message['content']]


def _images(payload):
    records = []
    for part in _parts(payload):
        if part.get('type') != 'image_url':
            continue
        url = part['image_url']['url']
        _require(url.startswith('data:'), 'Unverifiable remote image in generation request')
        data = base64.b64decode(url.split(',', 1)[1], validate=True)
        records.append(dict(sha256=_hash(data), bytes=len(data)))
    return records


@lru_cache(maxsize=8192)
def _rendered(method, pdf_path, pages):
    """Reproduce original encoders in their own CPU-only package environment."""
    env = 'mpdoc' if method == 'sdp' else 'docmemo'
    code = r'''
import hashlib,io,json,sys
import fitz
from PIL import Image
method,pdf_path,pages=json.loads(sys.argv[1]);records=[]
with fitz.open(pdf_path) as pdf:
 for page in pages:
  image=pdf.load_page(page-1).get_pixmap(dpi=150)
  if method=='docmemo':
   if max(image.width,image.height)>1800:
    dpi=max(36,int(150*1800/max(image.width,image.height)))
    image=pdf.load_page(page-1).get_pixmap(dpi=dpi)
   picture=Image.open(io.BytesIO(image.tobytes('png'))).convert('RGB')
   stream=io.BytesIO();picture.save(stream,format='PNG');data=stream.getvalue()
  else:data=image.tobytes('png')
  records.append({'page':page,'sha256':hashlib.sha256(data).hexdigest(),'bytes':len(data)})
print(json.dumps(records))
'''
    result = subprocess.run([str(ART/'envs'/env/'bin/python'), '-c', code,
                             json.dumps([method, pdf_path, list(pages)])],
                            text=True, capture_output=True, check=True, timeout=180)
    return json.loads(result.stdout.strip().splitlines()[-1])


@lru_cache(maxsize=1024)
def _doclens_resources(paths):
    """Hash cached JPEG/crops and reproduce upstream's initial/retry resizes."""
    code = r'''
import hashlib,io,json,sys
from pathlib import Path
from PIL import Image
out={}
for filename in json.load(sys.stdin):
 data=Path(filename).read_bytes();levels=[hashlib.sha256(data).hexdigest()]
 for level in range(5):
  try:
   image=Image.open(io.BytesIO(data))
   image=image.resize((int(image.width*.5),int(image.height*.5)),Image.Resampling.LANCZOS)
   stream=io.BytesIO();image.save(stream,format='JPEG',quality=85,optimize=True);data=stream.getvalue()
  except Exception:pass
  levels.append(hashlib.sha256(data).hexdigest())
 out[filename]={'source_sha256':levels[0],'resize_sha256':levels[1:]}
print(json.dumps(out))
'''
    result = subprocess.run([str(ART/'envs/doclens/bin/python'), '-c', code],
                            input=json.dumps(list(paths)), capture_output=True, text=True,
                            check=True, timeout=180)
    return json.loads(result.stdout.strip().splitlines()[-1])


def _norm_content(value):
    if value is None:
        return ''
    if isinstance(value, str):
        return value
    if isinstance(value, list):
        return ''.join(part if isinstance(part, str) else str(part.get('text', part))
                       if isinstance(part, dict) else str(part) for part in value)
    return str(value)


def _doclens_final(raw):
    parsed = extract_final(raw)
    if parsed['status'] != 'success':
        clean, _ = outside_analysis(raw)
        if re.search(r'''["'](?:prediction|final_answer)["']\s*:''', clean):
            import json_repair
            repaired = json_repair.loads(clean)
            if isinstance(repaired, dict):
                for field in ('prediction', 'final_answer'):
                    value = repaired.get(field)
                    if isinstance(value, (str, int, float)) and not isinstance(value, bool) and str(value).strip():
                        return dict(answer=str(value).strip(), status='success',
                                    response_type='json_'+field,
                                    parser_path='doclens_json_repair_explicit_field')
    return parsed


def _page_labels(payload):
    texts = [part.get('text', '') for part in _parts(payload) if part.get('type') == 'text']
    first = texts[0] if texts else ''
    match = re.search(r'<retrieved_pages>(.*?)</retrieved_pages>', first, re.S)
    return [int(page) for page in re.findall(r'\d+', match.group(1))] if match else None


def _check_pdf_pages(method, row, trace, records):
    events = trace.get('trace', [])
    inputs = [event for event in events if event['event'] == 'qa_input']
    images = [event for event in events if event['event'] == 'qa_images']
    qa_records = [record for record in records if any(
        isinstance(message.get('content'), list) for message in record['payload'].get('messages', []))]
    _require(bool(inputs) and bool(qa_records), 'No observable QA input/request')
    # Explicit API retries use identical source pages. The original methods have
    # one QA cycle at max_round=3; handle repeated requests without hiding cost.
    _require(len(inputs) == 1, 'Unexpected multiple QA cycles; add explicit trace mapping')
    pages = inputs[-1]['pages_for_qa']
    _require(pages == row['pages_for_qa'] == inputs[-1]['image_physical_pages'],
             'Result/trace physical page labels differ')
    pdf = str(ROOT/'data/MMLongBench/documents'/row['input']['doc_id'])
    rendered = _rendered(method, pdf, tuple(pages))
    expected = [record['sha256'] for record in rendered]
    if method in ('sd', 'sdp'):
        _require(len(images) == 1, 'Missing unique SD/SDP physical-image trace')
        _require(images[-1]['pages_for_qa'] == images[-1]['image_physical_pages'] == pages,
                 'Rendering trace physical-page order differs')
        _require(images[-1]['image_sha256'] == expected, 'Rendering trace differs from PDF150dpi bytes')
    for record in qa_records:
        _require([image['sha256'] for image in record['images']] == expected,
                 'Wire images differ from physical PDF rendering/order')
        labels = _page_labels(record['payload'])
        _require(labels == pages, f'Wire prompt page labels differ: {labels} vs {pages}')
    raw_events = [event for event in events if event['event'] == 'qa_raw']
    raw = _norm_content(qa_records[-1]['response']['choices'][0]['message'].get('content'))
    _require(raw_events and raw_events[-1]['raw_content'] == raw, 'Trace QA raw differs from actual wire response')
    return (raw, len(rendered), sum(len(record['images']) for record in qa_records), [],
            qa_records[-1]['response']['choices'][0]['finish_reason'])


def _check_doclens(row, trace, records):
    manifest = trace['source_manifest']
    for relative, expected in manifest['source_sha256'].items():
        _require(_file_hash(Path(manifest['official_root'])/relative) == expected,
                 f'DocLens source changed: {relative}')
    resources = {int(item['page']): item for item in trace['resources']['page_resources']}
    reader_pages = set(row['pages_for_qa'])
    paths = sorted({path for page, item in resources.items()
                    for path in [item['image_path'], *(item['crop_paths'] if page in reader_pages else [])]})
    variants = _doclens_resources(tuple(paths))
    checked, source_hashes = 0, []
    for filename, value in variants.items():
        source_hashes.append(dict(path=filename, sha256=value['source_sha256']))
    markdown = {page: Path(item['markdown_path']).read_text()
                for page, item in resources.items()}
    source_hashes.extend(dict(path=resources[page]['markdown_path'],
                              sha256=_hash(text.encode())) for page, text in markdown.items())
    for record in records:
        current_page, full_page_next = None, False
        markdown_next = None
        observed_pages = []
        observed_crops = Counter()
        for part in _parts(record['payload']):
            if part.get('type') == 'text':
                if markdown_next is not None:
                    _require(part.get('text', '') == markdown[markdown_next],
                             f'DocLens wire OCR/Markdown differs from cached resource: p{markdown_next}')
                    markdown_next = None
                match = re.fullmatch(r'\s*-+ Screenshot of page\s+(\d+) -+\s*', part.get('text', ''))
                if match:
                    current_page, full_page_next = int(match.group(1)), True
                    observed_pages.append(current_page)
                text_page = re.fullmatch(r'\s*-+ (?:OCR|Markdown) of page\s+(\d+) -+\s*', part.get('text', ''))
                if text_page:
                    markdown_next = int(text_page.group(1))
                continue
            if part.get('type') != 'image_url':
                continue
            _require(current_page in resources, 'DocLens image has no physical page marker')
            resource = resources[current_page]
            raw = base64.b64decode(part['image_url']['url'].split(',', 1)[1])
            actual = _hash(raw)
            candidates = [resource['image_path']] if full_page_next else resource['crop_paths']
            matched = [path for path in candidates if actual in variants[path]['resize_sha256']]
            _require(bool(matched), f'DocLens wire image does not match cached page/crop: p{current_page}')
            if not full_page_next:
                observed_crops[current_page] += 1
            full_page_next = False
            checked += 1
        if observed_pages:
            _require(len(observed_pages) == len(set(observed_pages)), 'Duplicate DocLens page markers')
            # OCR navigation includes one full image per page; the reader also
            # includes every cached localizer crop. Identify it by its marker.
            reader = any('Zoomed-in Figures and Charts' in part.get('text', '')
                         for part in _parts(record['payload']) if part.get('type') == 'text')
            if reader:
                _require(observed_pages == row['pages_for_qa'], 'DocLens wire/source reader pages differ')
                _require(all(observed_crops[page] == len(resources[page]['crop_paths'])
                             for page in observed_pages), 'DocLens localizer crop count differs')
    raw = _norm_content(records[-1]['response']['choices'][0]['message'].get('content'))
    _require(raw == trace['official_result']['adjudicator_response'] == row['raw_final_response'],
             'DocLens final raw differs from actual adjudicator wire')
    return raw, 0, checked, source_hashes, records[-1]['response']['choices'][0]['finish_reason']


def _check_row(method, row, starts, ends):
    sid = row['sample_id']
    request_ids = row['request_ids']
    _require(len(request_ids) == len(set(request_ids)), 'Duplicate result request IDs')
    _require(set(request_ids) == {rid for rid, event in ends.items() if event['sample_id'] == sid},
             'Result request IDs omit or add physical attempts')
    records = []
    for rid in request_ids:
        _require(rid in starts and rid in ends, f'Unsettled completed sample request: {rid}')
        start, end = starts[rid], ends[rid]
        _require(start['method'] == end['method'] == method and start['sample_id'] == end['sample_id'] == sid,
                 'Physical request method/sample identity mismatch')
        payload = _wire(start['request_path'], start['request_sha256'])
        _require(payload['model'] == 'docmemo-model' and payload['max_tokens'] == 16384
                 and payload['chat_template_kwargs']['enable_thinking'] is False,
                 'Actual wire backbone/thinking/output capacity differs')
        images = _images(payload)
        _require(images == start['images'] == end['images'], 'Wire image hashes/counts differ from journal')
        _require(len(images) == start['image_count'] == end['image_count'], 'Image count mismatch')
        response = _wire(end['response_path'], end['response_sha256']) if end.get('response_path') else {}
        _require(end.get('status_code') == 200 and not end.get('error'), 'Model HTTP attempt failed')
        _require(response.get('usage') == end.get('usage'), 'Wire usage differs from journal')
        choices = [dict(index=c.get('index'), finish_reason=c.get('finish_reason'), message=c.get('message'))
                   for c in response.get('choices', [])]
        _require(choices == end['choices'], 'Wire response choices differ from journal')
        _require(end['max_tokens'] == start['max_tokens'] == 16384
                 and end['enable_thinking'] is start['enable_thinking'] is False,
                 'Journal mode metadata differs from actual wire')
        records.append(dict(payload=payload, response=response, images=images, end=end))
    _require(row['calls'] == len(records), 'Sample physical-call summary mismatch')
    for name in ('prompt_tokens', 'completion_tokens'):
        _require(row[name] == sum((record['response'].get('usage') or {}).get(name, 0)
                                 for record in records), f'{name} summary mismatch')
    exposures = sum(len(record['images'])*record['payload'].get('n', 1) for record in records)
    _require(exposures == row['image_exposures'], 'Physical image exposure summary mismatch')
    length_choices = sum(choice.get('finish_reason') == 'length' for record in records
                         for choice in record['response'].get('choices', []))
    _require(length_choices == row['length_choices'], 'Truncated-choice count summary mismatch')
    _require(row['generated_choices'] == sum(len(record['response'].get('choices', [])) for record in records),
             'Generated-choice count summary mismatch')
    trace_path = Path(row['trace_path'])
    if row.get('trace_sha256'):
        _require(_file_hash(trace_path) == row['trace_sha256'], 'Per-sample trace hash mismatch')
    trace = json.loads(gzip.open(trace_path, 'rt').read() if trace_path.suffix == '.gz' else trace_path.read_text())
    raw, pdf_pages, wire_images, source_hashes, final_reason = (
        _check_doclens(row, trace, records) if method == 'doclens'
        else _check_pdf_pages(method, row, trace, records))
    parsed = _doclens_final(raw) if method == 'doclens' else extract_final(raw)
    _require(parsed['answer'] == row['predicted_answer'], 'Stored final answer differs from actual raw final extraction')
    _require(parsed['status'] == row['final_extraction']['status'], 'Final extraction status differs')
    if 'final_finish_reason' in row:
        _require(row['final_finish_reason'] == final_reason, 'Final finish_reason summary mismatch')
    if 'final_truncated' in row:
        _require(row['final_truncated'] == (final_reason == 'length'), 'Final truncation summary mismatch')
    return dict(sample_id=sid, passed=True, physical_calls=len(records),
                pdf_pages_rerendered=pdf_pages, wire_images_source_verified=wire_images,
                length_choices=length_choices, final_finish_reason=final_reason,
                final_truncated=final_reason == 'length',
                intermediate_length_choices=length_choices-int(final_reason == 'length'),
                final_parser_path=parsed.get('parser_path', 'strict_terminal_or_structured'),
                cached_resource_hashes=source_hashes)


def audit(phase='smoke'):
    verify_freeze()
    result = dict(version='T021_wire_and_physical_pages_v1', phase=phase,
                  zero_model_calls=True, accuracy_judgments=0, methods={}, errors=[])
    for method in METHODS:
        frozen = {row['sample_id']: row for row in read_rows(OUT/(
            'smoke.jsonl' if phase == 'smoke' else 'common200.jsonl' if method == 'doclens' else 'cohort.jsonl'))}
        expected = set(frozen)
        directory = OUT/phase/method
        def current_rows(path):
            if not path.exists():
                return []
            data = path.read_bytes()
            # A running append may expose only part of its final JSON line.
            if data and not data.endswith(b'\n'):
                data = data.rsplit(b'\n', 1)[0] if b'\n' in data else b''
            return [json.loads(line) for line in data.splitlines() if line.strip()]
        rows = current_rows(directory/'results.jsonl')
        events = current_rows(directory/'requests.jsonl')
        starts, ends = {}, {}
        for event in events:
            target = starts if event['event'] == 'start' else ends
            rid = event['request_id']
            if rid in target:
                result['errors'].append(dict(method=method, request_id=rid, error='Duplicate request journal event'))
            target[rid] = event
        checks, seen = [], set()
        for row in rows:
            sid = row['sample_id']
            try:
                _require(row['method'] == method and sid in expected and sid not in seen,
                         'Duplicate or unexpected result identity')
                _require(row['input'] == frozen[sid]['input'] and row['group'] == frozen[sid]['group'],
                         'Result differs from full frozen sample identity/stratum')
                seen.add(sid)
                checks.append(_check_row(method, row, starts, ends))
            except Exception as exc:
                result['errors'].append(dict(method=method, sample_id=sid,
                                             error_type=type(exc).__name__, error=str(exc)))
        pending = sorted(starts.keys()-ends.keys())
        orphan = sorted(ends.keys()-starts.keys())
        if orphan:
            result['errors'].append(dict(method=method, error='Response without request start', request_ids=orphan))
        result['methods'][method] = dict(expected_count=len(expected), completed_count=len(rows),
                                        audited_count=len(checks), missing_ids=sorted(expected-seen),
                                        pending_request_ids=pending, physical_requests_settled=not pending,
                                        complete=seen == expected and len(rows) == len(expected) and not pending,
                                        checks=checks)
    result['complete'] = all(value['complete'] for value in result['methods'].values())
    result['completed_rows_passed'] = not result['errors']
    result['passed'] = result['complete'] and result['completed_rows_passed']
    result['notes'] = [
        'Execution/source audit only; no factual correctness or judge scores are assigned.',
        'PDF images are regenerated at the original 150 DPI, including DocMemo max-side1800 re-encoding, in the generating environment.',
        'DocLens cached JPEG/crops are matched after the official JPEG half-size/retry transforms; no DocLens PDF rerender is performed.',
        'A partial running cohort remains complete=false and passed=false; completed_rows_passed describes only finished rows.',
    ]
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--phase', choices=('smoke', 'formal'), default='smoke')
    args = parser.parse_args()
    start = time.monotonic()
    result = audit(args.phase)
    result['audit_seconds'] = time.monotonic()-start
    path = OUT/f'{args.phase}_audit.json'
    temporary = path.with_suffix('.json.tmp')
    temporary.write_text(json.dumps(result, ensure_ascii=False, indent=2)+'\n')
    temporary.replace(path)
    print(json.dumps({key: result[key] for key in ('phase', 'complete', 'completed_rows_passed', 'passed', 'errors')},
                     ensure_ascii=False), flush=True)
    raise SystemExit(0 if result['completed_rows_passed'] else 1)


if __name__ == '__main__':
    main()
