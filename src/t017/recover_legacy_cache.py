"""Read-only recovery of exact legacy QA observations from the local AG2 cache.

The cache is not a historical archive: later studies have replaced/evicted most
R2 entries. A matching question alone never authorizes reuse. Recovery requires
the original QA prompt/config, postprocessed answer, and every rendered image to
match the frozen cohort. Cache candidates failing any check are saved separately.
No API is called, and image bytes/base64 are never written to recovery outputs.
"""
from __future__ import annotations

import argparse
import base64
from collections import Counter
import hashlib
import json
from pathlib import Path
import pickle
import re
import sqlite3
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.t014.common import identity, read_rows, sha256, write_json, write_jsonl


EXPECTED_CONFIG = {
    'model': 'docmemo-model', 'max_tokens': 2048, 'temperature': 0.1,
    'top_p': 0.001, 'extra_body': {'repetition_penalty': 1.05},
}


def expected_prompt(row, template, documents):
    """Mirror the historical reader, including its unsorted text-page IDs."""
    pages = row['initial_retrieval']['relevant_pages'][:9]
    filename = str(documents/row['input']['doc_id'])
    text_file = Path(filename.replace('.pdf', '.txt').replace('/documents/', '/text_doc/'))
    try:
        data = json.loads(text_file.read_bytes())
        texts = [str(data[int(page)-1]) for page in pages]
    except Exception:
        texts = ['' for _ in pages]
    text = '\n\n'.join(f'--- Page {page} Text ---\n{value}'
                       for page, value in zip(pages, texts) if value.strip())
    return template.format(
        QUESTION=row['input']['question'],
        DOCUMENT_SUMMARY=row['initial_retrieval'].get('document_summary', '').strip(),
        RETRIEVED_PAGE_NUMBERS=', '.join(str(page) for page in pages),
        PAGE_TEXT=text,
    )


def recover(args):
    import fitz
    from modules.step03_target_page_qa import postprocess_answer

    cohort = read_rows(args.cohort)
    cache_before = args.cache.stat()
    cache_fingerprint = sha256(args.cache)
    identities = [identity(row) for row in cohort]
    if len(identities) != len(set(identities)):
        raise ValueError('Duplicate complete cohort identities')
    by_question = {}
    for row in cohort:
        by_question.setdefault(row['input']['question'], []).append(row)
    template = args.prompt.read_text()
    prompts = {row['sample_id']: expected_prompt(row, template, args.documents) for row in cohort}
    accepted = {row['sample_id']: [] for row in cohort}
    candidate_rows = {row['sample_id']: [] for row in cohort}
    mismatches = []
    image_cache = {}

    def expected_images(row):
        result = []
        for page in row['initial_pages']:
            key = (row['input']['doc_id'], page)
            if key not in image_cache:
                with fitz.open(args.documents/key[0]) as pdf:
                    data = pdf[page-1].get_pixmap(dpi=150).tobytes('png')
                image_cache[key] = hashlib.sha256(data).hexdigest()
            result.append({'page': page, 'sha256': image_cache[key]})
        return result

    # The trusted workspace cache contains pickle values from the installed SDK.
    # SQLite URI read-only mode prevents writes, eviction and access-time updates.
    connection = sqlite3.connect(args.cache.resolve().as_uri()+'?mode=ro', uri=True)
    cache_count = connection.execute('SELECT count(*) FROM Cache').fetchone()[0]
    scanned_qa = 0
    for rowid, prefix in connection.execute('SELECT rowid, substr(key,1,12000) FROM Cache'):
        match = re.search(r'<question>\n(.*?)\n</question>', bytes(prefix).decode('utf8', 'replace'), re.S)
        if not match:
            continue
        scanned_qa += 1
        if match[1] not in by_question:
            continue
        key_blob, mode, filename, value = connection.execute(
            'SELECT key, mode, filename, value FROM Cache WHERE rowid=?', (rowid,)).fetchone()
        try:
            request = pickle.loads(key_blob)
            if mode == 4 and filename is None:
                response_blob = value
                response = pickle.loads(response_blob)
            elif mode == 4 and filename is not None:
                # diskcache MODE_PICKLE may place values in separate files.
                response_blob = (args.cache.parent/filename).read_bytes()
                response = pickle.loads(response_blob)
            else:
                raise ValueError(f'Unsupported cache storage mode {mode}')
            choice = response.choices[0]
            raw = choice.message.content or ''
            answer, kind = postprocess_answer(raw)
            usage = response.usage.model_dump() if response.usage else None
            content = request['messages'][0]['content']
            request_text = content[0]['text']
            config = {key: value for key, value in request.items() if key != 'messages'}
            images = [part['image_url']['url'] for part in content if part.get('type') == 'image_url']
            actual_hashes = []
            for url in images:
                if not url.startswith('data:image/png;base64,'):
                    raise ValueError('Non-PNG or non-inline cached image')
                data = base64.b64decode(url.split(',', 1)[1], validate=True)
                actual_hashes.append(hashlib.sha256(data).hexdigest())
        except Exception as exc:
            for row in by_question[match[1]]:
                mismatch = dict(sample_id=row['sample_id'], cache_rowid=rowid,
                                rejected_reasons=[f'cache_decode_error:{type(exc).__name__}'])
                candidate_rows[row['sample_id']].append(mismatch)
                mismatches.append(mismatch)
            continue
        for row in by_question[match[1]]:
            checks = dict(
                question_exact=match[1] == row['input']['question'],
                # Historical query_update returns a tuple; the stored JSON
                # result necessarily contains the same two values as a list.
                postprocessed_answer_exact=json.loads(json.dumps(answer)) == row['baseline_answer'],
                request_text_exact=request_text == prompts[row['sample_id']],
                decoder_config_exact=config == EXPECTED_CONFIG,
                one_original_user_message=(len(request.get('messages', [])) == 1 and
                                           request['messages'][0].get('role') == 'user'),
            )
            # Document identity is established by the ordered original images,
            # even when a later cached answer/prompt fails historical matching.
            expected = expected_images(row)
            checks['image_page_mapping_exact'] = actual_hashes == [r['sha256'] for r in expected]
            rejection = [key for key, ok in checks.items() if ok is False]
            observation = dict(
                sample_id=row['sample_id'], cache_rowid=rowid, checks=checks,
                rejected_reasons=rejection, raw=raw, postprocessed_answer=answer,
                response_type=kind, usage=usage, finish_reason=choice.finish_reason,
                request_text=request_text, request_config=config,
                request_sha256=hashlib.sha256(key_blob).hexdigest(),
                response_sha256=hashlib.sha256(response_blob).hexdigest(),
                response_id=response.id, response_created=response.created,
                cached_image_sha256=actual_hashes,
                image_mapping=expected if checks['image_page_mapping_exact'] else None,
            )
            candidate_rows[row['sample_id']].append(dict(cache_rowid=rowid, checks=checks,
                                                        rejected_reasons=rejection))
            if all(ok is True for ok in checks.values()):
                accepted[row['sample_id']].append(observation)
            else:
                mismatches.append(observation)
    connection.close()
    cache_after = args.cache.stat()
    if (cache_before.st_ino, cache_before.st_size, cache_before.st_mtime_ns) != (
            cache_after.st_ino, cache_after.st_size, cache_after.st_mtime_ns):
        raise ValueError('Cache changed during recovery; rerun against a stable read-only source')
    rows = []
    for row in cohort:
        sid = row['sample_id']
        exact = accepted[sid]
        # Multiple observationally identical responses are harmless. Differing
        # raw observations cannot be assigned historical provenance arbitrarily.
        unique = {json.dumps([x['raw'], x['usage'], x['finish_reason']], sort_keys=True) for x in exact}
        recovered = exact[0] if len(unique) == 1 else None
        status = ('exact_observation_recovered' if recovered else 'ambiguous_exact_cache_candidates'
                  if exact else 'cache_candidates_do_not_match_legacy' if candidate_rows[sid] else 'not_in_current_cache')
        result = dict(sample_id=sid, input=row['input'], status=status,
            complete_identity=[row['input']['doc_id'], row['input']['question'], list(identity(row)[2])],
            expected_image_pages=row['initial_pages'], candidates=candidate_rows[sid],
            raw=None, usage=None, finish_reason=None, request_text=None, request_config=None,
            image_mapping=None,
            limitation='Cache coverage is incomplete; absent historical usage/finish_reason is unknown, never zero.')
        if recovered:
            result.update(recovered)
            result['cache_equivalent_rowids'] = [x['cache_rowid'] for x in exact]
        rows.append(result)
    args.output.mkdir(parents=True, exist_ok=True)
    write_jsonl(args.output/'legacy_cache_recovery.jsonl', rows)
    write_jsonl(args.output/'legacy_cache_mismatches.jsonl', mismatches)
    sources = [args.cohort, args.prompt, Path(__file__), ROOT/'modules/step03_target_page_qa.py']
    summary = dict(n_samples=len(rows), cache_path=str(args.cache.resolve()), cache_entries=cache_count,
        cache_sha256=cache_fingerprint, cache_unchanged_stat=True,
        scanned_qa_entries=scanned_qa, statuses=dict(Counter(row['status'] for row in rows)),
        mismatching_candidates=len(mismatches), recovered_sample_ids=[row['sample_id'] for row in rows if row['raw'] is not None],
        sqlite_mode='ro; cache never modified', source_sha256={str(p.resolve()):sha256(p) for p in sources},
        verification='Full cohort identity; exact original question/prompt/config and legacy postprocessing; original PDF 150dpi PNG SHA256 for every accepted image.',
        provenance_limit='Exact cache equivalence cannot by itself prove original request time; response_created is retained. Nonmatching and absent cache entries are not used as historical observations.',
        absent_measurements='null is unavailable historical measurement, not zero')
    write_json(args.output/'legacy_cache_recovery_summary.json', summary)
    print(json.dumps({key:summary[key] for key in ('n_samples','cache_entries','statuses','mismatching_candidates')}, ensure_ascii=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cohort', type=Path, default=ROOT/'research/results/T017/cohort.jsonl')
    parser.add_argument('--cache', type=Path, default=ROOT/'.cache/42/cache.db')
    parser.add_argument('--documents', type=Path, default=ROOT/'data/MMLongBench/documents')
    parser.add_argument('--prompt', type=Path, default=ROOT/'prompts/doc_qa_prompt.txt')
    parser.add_argument('--output', type=Path, default=ROOT/'research/results/T017')
    recover(parser.parse_args())


if __name__ == '__main__':
    main()
