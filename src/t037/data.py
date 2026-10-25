"""Score-blind, pinned LongDocURL preparation for T037.

The original dataset, PDF text and question/answer payloads stay outside git.
Selection uses official identifiers, evidence-count strata, seed and identity/
availability only. This module never imports an inference client or predictions.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import io
import json
import math
import os
from pathlib import Path
import re
import shutil
import tarfile
import tempfile
import time
import unicodedata
import urllib.error
import urllib.request


ROOT = Path(__file__).resolve().parents[2]
ART = Path('/home/yzx/doct/artifacts/T037')
OUT = ROOT / 'research/results/T037'
HF_REPO = 'dengchao/LongDocURL'
REVISION = '5c96dbe9055f0382f207228d0f84b77206b6bcb6'
GITHUB_REVISION = 'df8f044d84cb839b36e9f3f69b24d8c68a3d310e'
METADATA_FILE = 'LongDocURL_public_with_subtask_category.jsonl'
PDF_ARCHIVE_SIZE = 2628973496
PDF_ARCHIVE_SHA256 = '0cfc0984417f7a3d309c68a9afd9243768bf5767b1132860846ab4a5d940d8ab'
SEED = 3701
# The current host requires its configured proxy for HF (direct route is
# unreachable). Respect the runtime network configuration; never log credentials.
OPENER = urllib.request.build_opener()


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(4 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    data = (json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2) + '\n').encode()
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=path.name + '.', suffix='.tmp', delete=False) as stream:
        stream.write(data)
        temporary = Path(stream.name)
    temporary.replace(path)


def write_jsonl(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(''.join(json.dumps(row, sort_keys=True, ensure_ascii=False) + '\n'
                            for row in rows))


def read_jsonl(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def source_url(filename):
    return f'https://huggingface.co/datasets/{HF_REPO}/resolve/{REVISION}/{filename}'


def download_metadata():
    directory = ART / 'official'
    directory.mkdir(parents=True, exist_ok=True)
    for filename in ('README.md', METADATA_FILE):
        path = directory / filename
        if not path.exists():
            with OPENER.open(source_url(filename), timeout=120) as response:
                path.write_bytes(response.read())
    tree_url = f'https://huggingface.co/api/datasets/{HF_REPO}/tree/{REVISION}?recursive=true&expand=false'
    if not (directory / 'hf_tree.json').exists():
        with OPENER.open(tree_url, timeout=120) as response:
            write_json(directory / 'hf_tree.json', json.load(response))
    rows = read_jsonl(directory / METADATA_FILE)
    evidence_counts = Counter(len(set(row['evidence_pages'])) for row in rows)
    receipt = dict(
        dataset=HF_REPO, revision=REVISION, github_revision=GITHUB_REVISION,
        release_card_url=f'https://huggingface.co/datasets/{HF_REPO}/blob/{REVISION}/README.md',
        official_repository_url='https://github.com/dengc2023/LongDocURL',
        paper_url='https://aclanthology.org/2025.acl-long.57/',
        card_license='apache-2.0', license_scope='Official dataset-card declaration; no additional PDF rights inferred.',
        page_indexing='1-based for evidence_pages/start_end_idx; images use 0-based suffixes',
        page_indexing_source=f'https://huggingface.co/datasets/{HF_REPO}/blob/{REVISION}/README.md',
        files={filename: dict(path=str(directory / filename), sha256=sha256(directory / filename),
                              url=source_url(filename)) for filename in ('README.md', METADATA_FILE)},
        questions=len(rows), doc_ids=len({row['doc_no'] for row in rows}),
        evidence_count_histogram=dict(evidence_counts),
        task_tags=dict(Counter(row['task_tag'] for row in rows)),
        question_types=dict(Counter(row['question_type'] for row in rows)),
        natural_na='unknown; answer_format=None is not a natural-NA annotation',
        original_pdf_archive=dict(url=source_url('pdf_files.tar.gz'), bytes=PDF_ARCHIVE_SIZE,
                                  sha256=PDF_ARCHIVE_SHA256),
    )
    write_json(OUT / 'data_sources.json', receipt)
    return rows


def download_archive(workers=12, chunk_bytes=32 * 1024 * 1024):
    """Bounded resumable ranged download; verify full release SHA before use."""
    directory = ART / 'official'
    directory.mkdir(parents=True, exist_ok=True)
    destination = directory / 'pdf_files.tar.gz'
    if destination.exists() and destination.stat().st_size == PDF_ARCHIVE_SIZE:
        if sha256(destination) == PDF_ARCHIVE_SHA256:
            return destination
        raise RuntimeError('Existing archive has wrong SHA256; preserve it for inspection.')
    parts = directory / 'pdf_parts'
    parts.mkdir(exist_ok=True)
    jobs = [(i, start, min(start + chunk_bytes, PDF_ARCHIVE_SIZE))
            for i, start in enumerate(range(0, PDF_ARCHIVE_SIZE, chunk_bytes))]

    def fetch(job):
        index, start, end = job
        target = parts / f'{index:04d}.part'
        if target.exists() and target.stat().st_size == end - start:
            return dict(index=index, bytes=end-start, cached=True)
        temporary = target.with_suffix('.tmp')
        last_error = None
        for attempt in range(3):
            try:
                request = urllib.request.Request(source_url('pdf_files.tar.gz'),
                                                 headers={'Range': f'bytes={start}-{end-1}'})
                with OPENER.open(request, timeout=180) as response:
                    if response.status != 206:
                        raise RuntimeError(f'Range returned HTTP {response.status}')
                    expected_range = f'bytes {start}-{end-1}/{PDF_ARCHIVE_SIZE}'
                    if response.headers.get('Content-Range') != expected_range:
                        raise RuntimeError('Content-Range mismatch')
                    with temporary.open('wb') as stream:
                        shutil.copyfileobj(response, stream, length=1024 * 1024)
                if temporary.stat().st_size != end-start:
                    raise RuntimeError('Range length mismatch')
                temporary.replace(target)
                return dict(index=index, bytes=end-start, cached=False)
            except Exception as error:
                # Do not serialize redirect URLs/signatures or environment credentials.
                last_error = type(error).__name__
                time.sleep(min(2 ** attempt, 4))
        raise RuntimeError(f'Chunk {index} failed after 3 tries ({last_error})')

    receipts = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(fetch, job): job for job in jobs}
        for future in as_completed(futures):
            item = future.result()
            receipts.append(item)
            print(json.dumps(dict(downloaded_chunks=len(receipts), total_chunks=len(jobs), **item)), flush=True)
            write_json(ART / 'download_progress.json', dict(chunks_completed=len(receipts),
                       total_chunks=len(jobs), bytes_present=sum(p.stat().st_size for p in parts.glob('*.part'))))
    temporary = destination.with_suffix('.tmp')
    with temporary.open('wb') as stream:
        for index, _, _ in jobs:
            with (parts / f'{index:04d}.part').open('rb') as part:
                shutil.copyfileobj(part, stream)
    if sha256(temporary) != PDF_ARCHIVE_SHA256:
        raise RuntimeError('Full PDF release SHA256 mismatch')
    temporary.replace(destination)
    write_json(OUT / 'data_download.json', dict(archive=str(destination), bytes=PDF_ARCHIVE_SIZE,
               sha256=PDF_ARCHIVE_SHA256, verified=True, workers=workers, chunk_bytes=chunk_bytes,
               original_url=source_url('pdf_files.tar.gz')))
    return destination


def extract_pdfs(archive):
    destination = ART / 'documents'
    destination.mkdir(parents=True, exist_ok=True)
    records = []
    with tarfile.open(archive, 'r:gz') as package:
        for member in package:
            if not member.isfile() or not member.name.casefold().endswith('.pdf'):
                continue
            # Flatten only regular PDFs; never execute extraction paths/links.
            filename = Path(member.name).name
            target = destination / filename
            if target.exists() and target.stat().st_size != member.size:
                raise RuntimeError(f'PDF basename collision or incomplete extraction: {filename}')
            if not target.exists():
                source = package.extractfile(member)
                assert source is not None
                with source, target.open('wb') as output:
                    shutil.copyfileobj(source, output)
            records.append(dict(member=member.name, filename=filename, bytes=member.size))
    write_json(OUT / 'data_archive_members.json', records)
    return destination


def normalize(text):
    return ' '.join(re.findall(r'\w+', unicodedata.normalize('NFKC', text).casefold()))


def sketch(text, size):
    """Bottom-k 64-bit word-5-gram sketch; full hashes use normalized text too."""
    words = text.split()
    values = {int.from_bytes(hashlib.blake2b(' '.join(words[i:i+5]).encode(), digest_size=8).digest(), 'big')
              for i in range(max(0, len(words) - 4))}
    return sorted(values)[:size]


def sketch_jaccard(left, right, size):
    a, b = set(left), set(right)
    union = sorted(a | b)[:size]
    return sum(x in a and x in b for x in union) / max(1, len(union))


def visual_fingerprints(document):
    """Tiny whole-page image identity; failed rendering remains unknown."""
    from PIL import Image, ImageStat
    result = []
    for page in document:
        try:
            import pymupdf
            pixmap = page.get_pixmap(matrix=pymupdf.Matrix(.10,.10), colorspace=pymupdf.csGRAY, alpha=False)
            gray = Image.frombytes('L', (pixmap.width,pixmap.height), pixmap.samples)
            thumbnail = gray.resize((32,32), Image.Resampling.LANCZOS)
            contrast = ImageStat.Stat(thumbnail).stddev[0]
            dhash_image = gray.resize((9,8), Image.Resampling.LANCZOS)
            values = list(dhash_image.tobytes())
            dhash = sum((values[y*9+x] > values[y*9+x+1]) << (y*8+x)
                        for y in range(8) for x in range(8))
            result.append(dict(page=page.number+1, status='valid' if contrast >= 10 else 'low_contrast',
                               dhash64=dhash, gray32=thumbnail.tobytes().hex()))
        except Exception as error:
            result.append(dict(page=page.number+1, status='unknown', exception_type=type(error).__name__))
    return result


def fingerprint_pdf(path):
    import pymupdf
    path = Path(path)
    pdf_sha = sha256(path)
    cache = ART / 'fingerprints' / f'{pdf_sha}.json'
    if cache.exists():
        result = json.loads(cache.read_text())
        result['path'] = str(path)
        if 'visual_pages' not in result:
            with pymupdf.open(path) as document:
                result['visual_pages'] = visual_fingerprints(document)
            result['fingerprint_version'] = 'nfkc-casefold-word5-bottomk-visual-v2'
            write_json(cache,result)
        return result
    with pymupdf.open(path) as document:
        page_text = [normalize(page.get_text(sort=True)) for page in document]
        raw_first = document[0].get_text(sort=True) if len(document) else ''
        # Compare both PDF title metadata and the opening title-like text.
        titles = [normalize(document.metadata.get('title', '')),
                  normalize(' '.join(raw_first.splitlines()[:8]))]
        titles = sorted({x for x in titles if len(x.split()) >= 4})
        pages = [dict(page=i+1, words=len(t.split()), normalized_sha256=hashlib.sha256(t.encode()).hexdigest(),
                      sketch=sketch(t, 64)) for i, t in enumerate(page_text)]
        body = '\n'.join(page_text)
        result = dict(path=str(path), sha256=pdf_sha, pages=len(document), titles=titles,
                      normalized_body_sha256=hashlib.sha256(body.encode()).hexdigest(),
                      body_sketch=sketch(body, 512), page_fingerprints=pages,
                      extracted_words=sum(p['words'] for p in pages),
                      text_pages=sum(p['words'] >= 10 for p in pages),
                      visual_pages=visual_fingerprints(document),
                      fingerprint_version='nfkc-casefold-word5-bottomk-visual-v2')
    write_json(cache, result)
    return result


def title_similarity(left, right):
    best = 0.0
    for a in left:
        for b in right:
            sa, sb = set(a.split()), set(b.split())
            if min(len(sa), len(sb)) >= 4:
                best = max(best, len(sa & sb) / max(1, len(sa | sb)))
    return best


def duplicate_identity(candidate, reference):
    """Conservative rejection for physical, repackaged, or revised same docs."""
    if candidate['sha256'] == reference['sha256']:
        return dict(reason='sha256', body_similarity=1.0, page_matches=[])
    if candidate['normalized_body_sha256'] == reference['normalized_body_sha256'] and candidate['extracted_words'] >= 100:
        return dict(reason='normalized_body_sha256', body_similarity=1.0, page_matches=[])
    body_similarity = sketch_jaccard(candidate['body_sketch'], reference['body_sketch'], 512)
    title_score = title_similarity(candidate['titles'], reference['titles'])
    if body_similarity >= .65:
        return dict(reason='body_near_duplicate', body_similarity=body_similarity,
                    title_similarity=title_score, page_matches=[])
    if title_score >= .80 and body_similarity >= .20:
        return dict(reason='title_and_body_revision', body_similarity=body_similarity,
                    title_similarity=title_score, page_matches=[])
    # Shared title and page matches can detect rearrangement/partial republication.
    reference_index = defaultdict(set)
    for page in reference['page_fingerprints']:
        if page['words'] >= 50:
            for value in page['sketch'][:16]:
                reference_index[value].add(page['page'])
    reference_pages = {p['page']: p for p in reference['page_fingerprints']}
    matches = []
    matched_reference = set()
    for page in candidate['page_fingerprints']:
        if page['words'] < 50:
            continue
        counts = Counter(p for value in page['sketch'][:16] for p in reference_index[value])
        for target, count in counts.most_common():
            if count < 4:
                break
            if target in matched_reference:
                continue
            score = sketch_jaccard(page['sketch'], reference_pages[target]['sketch'], 64)
            if score >= .80:
                matches.append(dict(candidate_page=page['page'], reference_page=target, similarity=score))
                matched_reference.add(target)
                break
    threshold = max(2, math.ceil(.25 * min(candidate['pages'], reference['pages'])))
    if len(matches) >= threshold:
        return dict(reason='page_near_duplicate', body_similarity=body_similarity,
                    title_similarity=title_score, page_matches=matches)
    if title_score >= .80 and len(matches) >= 2:
        return dict(reason='title_and_page_revision', body_similarity=body_similarity,
                    title_similarity=title_score, page_matches=matches)
    # A scanned PDF re-encoded in a different container can have no native text.
    # Require both a very close layout hash and close grayscale pixels; skip blank
    # pages and preserve rendering failures as unknown. Matched pages are unique
    # on both sides so repeated source/template pages cannot multiply evidence.
    visual_index = defaultdict(set)
    visual_reference = {p['page']:p for p in reference.get('visual_pages',[]) if p['status']=='valid'}
    for page in visual_reference.values():
        for block in range(4):
            visual_index[(block,(page['dhash64']>>(block*16))&65535)].add(page['page'])
    visual_matches = []
    used_reference = set()
    for page in candidate.get('visual_pages',[]):
        if page['status'] != 'valid':
            continue
        targets = set()
        for block in range(4):
            targets.update(visual_index.get((block,(page['dhash64']>>(block*16))&65535),set()))
        for target in sorted(targets-used_reference):
            other = visual_reference[target]
            distance = (page['dhash64'] ^ other['dhash64']).bit_count()
            if distance > 2:
                continue
            pixels_a,pixels_b = bytes.fromhex(page['gray32']),bytes.fromhex(other['gray32'])
            mae = sum(abs(a-b) for a,b in zip(pixels_a,pixels_b))/1024
            if mae <= 8:
                visual_matches.append(dict(candidate_page=page['page'],reference_page=target,
                                           dhash_hamming=distance,gray_mae=mae))
                used_reference.add(target)
                break
    if len(visual_matches) >= max(3,threshold):
        return dict(reason='visual_page_near_duplicate',body_similarity=body_similarity,
                    title_similarity=title_score,page_matches=visual_matches)
    return None


def rank_key(identifier):
    return hashlib.sha256(f'{SEED}|{identifier}'.encode()).hexdigest()


def prepare(interface_per_stratum=1, workers=8):
    rows = download_metadata()
    pdf_root = ART / 'documents'
    if not pdf_root.exists():
        raise RuntimeError('Run fetch/extract first; PDFs not available.')
    prior_paths = sorted((ROOT / 'data/MMLongBench/documents').glob('*.pdf'))
    if not prior_paths:
        raise RuntimeError('Cannot establish disjointness: no MMLongBench PDFs.')
    print(f'Fingerprinting {len(prior_paths)} MMLongBench paths', flush=True)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        prior_all = list(pool.map(fingerprint_pdf, prior_paths))
    prior = list({item['sha256']: item for item in prior_all}.values())
    if len(prior) != 132:
        raise RuntimeError(f'Expected 132 prior physical PDFs, got {len(prior)}')
    write_json(OUT / 'data_prior_identity.json', [dict(path=x['path'], sha256=x['sha256'],
        normalized_body_sha256=x['normalized_body_sha256'], pages=x['pages'],
        fingerprint_path=str(ART/'fingerprints'/f"{x['sha256']}.json"),
        fingerprint_sha256=sha256(ART/'fingerprints'/f"{x['sha256']}.json")) for x in prior])
    # Group/rank questions on allowed metadata only. Do not inspect answer fields.
    strata = {'single': [], 'multi': []}
    for row in rows:
        count = len(set(row['evidence_pages']))
        if count:
            strata['single' if count == 1 else 'multi'].append(row)
    for group in strata.values():
        group.sort(key=lambda row: (rank_key(row['question_id']), row['question_id']))
    chosen, failures, checked, accepted = [], [], {}, []
    used_docs = set()
    # Interleave strata to avoid assigning all shared eligible docs to one stratum.
    cursors = Counter()
    counts = Counter()
    target = 24 + interface_per_stratum
    while any(counts[key] < target for key in strata):
        progressed = False
        for stratum, group in strata.items():
            if counts[stratum] >= target:
                continue
            while cursors[stratum] < len(group):
                row = group[cursors[stratum]]
                cursors[stratum] += 1
                doc_id = f"{row['doc_no']}.pdf"
                if doc_id in used_docs:
                    continue
                path = pdf_root / doc_id
                if doc_id not in checked:
                    item = None
                    problem = None
                    if not path.exists():
                        problem = dict(reason='pdf_missing')
                    else:
                        try:
                            item = fingerprint_pdf(path)
                            if item['pages'] != row['total_pages']:
                                problem = dict(reason='page_count_mismatch', actual=item['pages'], official=row['total_pages'])
                            else:
                                for reference in prior + accepted:
                                    match = duplicate_identity(item, reference)
                                    if match:
                                        problem = dict(**match, reference_sha256=reference['sha256'], reference_path=reference['path'])
                                        break
                        except Exception as error:
                            problem = dict(reason='pdf_parse_failure', exception_type=type(error).__name__)
                    checked[doc_id] = (item, problem)
                    if problem:
                        failures.append(dict(doc_id=doc_id, question_id=row['question_id'], stratum=stratum, **problem))
                item, problem = checked[doc_id]
                if problem:
                    continue
                assert item is not None
                counts[stratum] += 1
                split = 'interface' if counts[stratum] <= interface_per_stratum else 'confirm'
                record = dict(sample_id=f"longdocurl-{row['question_id']}", question_id=row['question_id'],
                              doc_id=doc_id, pdf_path=str(path), pdf_sha256=item['sha256'],
                              total_pages=item['pages'], split=split, stratum=stratum,
                              question=row['question'], question_type=row['question_type'], task_tag=row['task_tag'],
                              native_text_pages=item['text_pages'], native_text_unknown_pages=item['pages']-item['text_pages'],
                              identity_fingerprint_path=str(ART/'fingerprints'/f"{item['sha256']}.json"),
                              identity_fingerprint_sha256=sha256(ART/'fingerprints'/f"{item['sha256']}.json"),
                              source_revision=REVISION, source_metadata_sha256=sha256(ART/'official'/METADATA_FILE))
                chosen.append((record, row, item))
                used_docs.add(doc_id)
                accepted.append(item)
                progressed = True
                print(json.dumps(dict(selected=len(chosen), doc_id=doc_id, split=split, stratum=stratum)), flush=True)
                break
        if not progressed:
            break
    public_path, labels_path = ART/'data_manifest.jsonl', ART/'labels.jsonl'
    public_rows = [record for record, _, _ in chosen]
    write_jsonl(public_path, public_rows)
    write_jsonl(labels_path, [dict(sample_id=record['sample_id'], question_id=row['question_id'], answer=row['answer'],
                                  split=record['split'], pdf_sha256=record['pdf_sha256'],
                                  input=dict(doc_id=record['doc_id'], question=row['question'], answer=row['answer'],
                                             evidence_pages=sorted(set(row['evidence_pages']))),
                                  evidence_pages_1based=sorted(set(row['evidence_pages'])),
                                  answer_format=row['answer_format'], detailed_evidences=row['detailed_evidences'])
                                 for record, row, _ in chosen])
    # Committable identity receipt deliberately omits dataset question/answer text.
    identity_rows = [{key: value for key, value in record.items() if key != 'question'}
                     for record in public_rows]
    write_jsonl(OUT/'data_identity.jsonl', identity_rows)
    write_json(OUT/'data_exclusions.json', failures)
    confirm = [x for x in public_rows if x['split'] == 'confirm']
    complete = Counter(x['stratum'] for x in confirm) == Counter(single=24, multi=24)
    summary = dict(status='DATA_READY' if complete else 'STOP_INCOMPLETE_COHORT', seed=SEED,
                   selection='SHA256(str(seed) + | + official_question_id), interleaved strata; interface first',
                   strata_definition='one vs multiple distinct official evidence_pages (not official SP/MP subTask)',
                   prohibited_selection_fields=['answer', 'detailed_evidences', 'predictions', 'correctness'],
                   confirmation_questions=len(confirm), confirmation_physical_pdfs=len({x['pdf_sha256'] for x in confirm}),
                   counts={split:dict(Counter(x['stratum'] for x in public_rows if x['split']==split))
                           for split in ('interface','confirm')},
                   prior_pdf_paths=len(prior_paths), prior_physical_pdfs=len(prior),
                   checked_external_docs=len(checked), exclusions=failures,
                   page_indexing='1-based; no legacy +1 conversion',
                   dedup_rules=dict(exact_sha=True, normalized_body_sha=True, body_word5_bottom512_jaccard=.65,
                                    title_jaccard=.80, title_plus_body_jaccard=.20,
                                    page_word5_bottom64_jaccard=.80, minimum_page_words=50,
                                    page_document_match_fraction=.25, minimum_matched_pages=2,
                                    visual_dhash_max_hamming=2,visual_gray32_max_mae=8,
                                    visual_minimum_contrast=10,visual_minimum_matched_pages=3),
                   native_text=dict(total_pages=sum(item['pages'] for _,_,item in chosen),
                                    text_pages=sum(item['text_pages'] for _,_,item in chosen),
                                    unknown_pages=sum(item['pages']-item['text_pages'] for _,_,item in chosen)),
                   page_visual_identity=dict(selected=dict(Counter(p['status'] for _,_,item in chosen for p in item['visual_pages'])),
                                             prior=dict(Counter(p['status'] for item in prior for p in item['visual_pages']))),
                   manifest=dict(path=str(public_path), sha256=sha256(public_path)),
                   labels=dict(path=str(labels_path), sha256=sha256(labels_path)),
                   identity_manifest_sha256=sha256(OUT/'data_identity.jsonl'),
                   dedup_limitations='Content and page-image checks are deterministic heuristics, not proof that every possible derivative is absent.',
                   disclaimer='Fresh to project development after identity checks; not evidence of absence from foundation-model training.')
    write_json(OUT/'data_feasibility.json', summary)
    return summary


def audit():
    """Recheck frozen payload identity and all absence-of-labels contracts."""
    summary = json.loads((OUT/'data_feasibility.json').read_text())
    public = read_jsonl(summary['manifest']['path'])
    private = read_jsonl(summary['labels']['path'])
    official = {r['question_id']: r for r in read_jsonl(ART/'official'/METADATA_FILE)}
    labels = {r['sample_id']: r for r in private}
    errors = []
    if sha256(summary['manifest']['path']) != summary['manifest']['sha256']:
        errors.append('public_manifest_hash_changed')
    if sha256(summary['labels']['path']) != summary['labels']['sha256']:
        errors.append('private_labels_hash_changed')
    prohibited = {'answer','gt_answer','detailed_evidences','evidence_pages','evidence_pages_1based',
                  'evidence_sources','images','start_end_idx','correct','prediction','final_answer'}
    for record in public:
        identifier = record['sample_id']
        if prohibited & set(record):
            errors.append(f'public_label_leak:{identifier}')
        reference = official[record['question_id']]
        if record['question'] != reference['question']:
            errors.append(f'question_mismatch:{identifier}')
        if sha256(record['pdf_path']) != record['pdf_sha256']:
            errors.append(f'pdf_sha_mismatch:{identifier}')
        if sha256(record['identity_fingerprint_path']) != record['identity_fingerprint_sha256']:
            errors.append(f'identity_fingerprint_sha_mismatch:{identifier}')
        if record['total_pages'] != reference['total_pages']:
            errors.append(f'page_count_mismatch:{identifier}')
        if labels[identifier]['evidence_pages_1based'] != sorted(set(reference['evidence_pages'])):
            errors.append(f'page_index_or_label_mismatch:{identifier}')
        expected_stratum = 'single' if len(set(reference['evidence_pages'])) == 1 else 'multi'
        if record['stratum'] != expected_stratum:
            errors.append(f'stratum_mismatch:{identifier}')
    confirm = [r for r in public if r['split'] == 'confirm']
    interface = [r for r in public if r['split'] == 'interface']
    if Counter(r['stratum'] for r in confirm) != Counter(single=24,multi=24):
        errors.append('confirmation_strata_incomplete')
    if len({r['pdf_sha256'] for r in confirm}) != 48:
        errors.append('confirmation_pdfs_not_48_distinct')
    if {r['pdf_sha256'] for r in confirm} & {r['pdf_sha256'] for r in interface}:
        errors.append('interface_confirmation_overlap')
    prior = json.loads((OUT/'data_prior_identity.json').read_text())
    for record in prior:
        if sha256(record['fingerprint_path']) != record['fingerprint_sha256']:
            errors.append(f"prior_fingerprint_sha_mismatch:{record['sha256']}")
    receipt = dict(passed=not errors, errors=errors, samples=len(public), confirmation=len(confirm),
                   interface=len(interface), public_label_leak=False if not errors else 'see errors',
                   manifest_sha256=sha256(summary['manifest']['path']), labels_sha256=sha256(summary['labels']['path']),
                   source_metadata_sha256=sha256(ART/'official'/METADATA_FILE))
    write_json(OUT/'data_audit.json', receipt)
    if errors:
        raise RuntimeError(f'Data audit failed: {errors}')
    return receipt


def synthetic_checks():
    """No-label wiring checks for container/repackaged/unknown identities."""
    import pymupdf
    checks = {}
    with tempfile.TemporaryDirectory(prefix='t037-data-check-') as directory:
        path = Path(directory)
        for name, title in [('a', 'Source title'), ('b', 'Changed container metadata')]:
            document = pymupdf.open()
            for index in range(4):
                page = document.new_page()
                text = ' '.join(f'word{index}_{i}' for i in range(120))
                page.insert_textbox(pymupdf.Rect(30,30,550,750), text, fontsize=11)
            document.set_metadata({'title': title})
            document.save(path/f'{name}.pdf')
            document.close()
        a, b = [fingerprint_pdf(path/f'{name}.pdf') for name in ('a','b')]
        checks['repackaged_pdf_sha_differs'] = a['sha256'] != b['sha256']
        checks['repackaged_pdf_normalized_body_matches'] = a['normalized_body_sha256'] == b['normalized_body_sha256']
        checks['repackaged_pdf_rejected'] = duplicate_identity(a,b)['reason'] == 'normalized_body_sha256'
        checks['physical_copy_rejected'] = duplicate_identity(a,a)['reason'] == 'sha256'
        from PIL import Image
        with pymupdf.open(path/'a.pdf') as source:
            for name, image_format in [('scan_png','PNG'),('scan_jpeg','JPEG')]:
                scanned = pymupdf.open()
                for page in source:
                    pixmap = page.get_pixmap()
                    image = Image.frombytes('RGB',(pixmap.width,pixmap.height),pixmap.samples)
                    encoded = io.BytesIO()
                    image.save(encoded,format=image_format)
                    target_page = scanned.new_page(width=page.rect.width,height=page.rect.height)
                    target_page.insert_image(target_page.rect,stream=encoded.getvalue())
                scanned.save(path/f'{name}.pdf')
                scanned.close()
        scan_png,scan_jpeg = [fingerprint_pdf(path/f'{name}.pdf') for name in ('scan_png','scan_jpeg')]
        checks['reencoded_scans_have_unknown_native_text'] = scan_png['extracted_words'] == scan_jpeg['extracted_words'] == 0
        scanned_match = duplicate_identity(scan_png,scan_jpeg)
        checks['reencoded_scans_rejected_by_page_images'] = scanned_match is not None and scanned_match['reason']=='visual_page_near_duplicate'
        checks['case_unicode_normalization'] = normalize('ＴＩＴＬＥ   A B') == normalize('title a b')
        checks['empty_text_similarity_zero'] = sketch_jaccard([],[],64) == 0
        checks['unrelated_page_similarity_zero'] = sketch_jaccard(
            sketch(' '.join(f'alpha{i}' for i in range(200)),64),
            sketch(' '.join(f'beta{i}' for i in range(200)),64),64) == 0
    receipt = dict(passed=all(checks.values()), checks=checks, model_calls=0,
                   command='/home/yzx/doct/artifacts/envs/mpdoc/bin/python src/t037/data.py synthetic')
    write_json(OUT/'data_synthetic_checks.json', receipt)
    if not receipt['passed']:
        raise RuntimeError(f'Data synthetic checks failed: {checks}')
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=['metadata','fetch','extract','prepare','audit','synthetic','all'])
    parser.add_argument('--workers', type=int, default=12)
    parser.add_argument('--interface-per-stratum', type=int, default=1)
    args = parser.parse_args()
    if args.command == 'metadata':
        download_metadata()
    if args.command in ('fetch','all'):
        download_metadata()
        download_archive(workers=args.workers)
    if args.command in ('extract','all'):
        extract_pdfs(ART/'official/pdf_files.tar.gz')
    if args.command in ('prepare','all'):
        summary = prepare(interface_per_stratum=args.interface_per_stratum, workers=min(args.workers,8))
        print(json.dumps(summary, indent=2))
    if args.command == 'audit':
        print(json.dumps(audit(), indent=2))
    if args.command == 'synthetic':
        print(json.dumps(synthetic_checks(), indent=2))


if __name__ == '__main__':
    main()
