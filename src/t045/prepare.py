"""Select a deterministic, score-blind internal development cohort."""
from __future__ import annotations
from collections import Counter, defaultdict
from copy import deepcopy
import json
from pathlib import Path
from src.t045.common import ROOT, ART, OUT, append, digest, encoded, immutable, rows, save, sha

SEED = 20261028
COUNTS = {'single':70, 'multi':52, 'NA':36, 'unannotated':2}

def hashed(value):
    return digest([SEED, value])

def select(group, count, excluded):
    # Round-robin PDFs before adding a second question from one PDF. No score/answer value consulted.
    docs = defaultdict(list)
    for row in group:
        if row['sample_id'] not in excluded:
            docs[row['input']['doc_id']].append(row)
    for values in docs.values():
        values.sort(key=lambda x: hashed(x['sample_id']))
    ordered = sorted(docs, key=hashed)
    found = []
    depth = 0
    while len(found) < count:
        for doc in ordered:
            if depth < len(docs[doc]) and len(found) < count:
                found.append(docs[doc][depth])
        depth += 1
        if depth > 100:
            raise ValueError('Cannot fill cohort')
    return found

def prepare():
    source = ROOT / 'research/results/T029/cohort.jsonl'
    all_rows = rows(source)
    by_group = defaultdict(list)
    for row in all_rows:
        by_group[row['group']].append(row)
    chosen = []; excluded = set()
    for group in ('single','multi','NA'):
        items = select(by_group[group], 2, excluded)
        chosen.extend(('interface', r) for r in items)
        excluded.update(r['sample_id'] for r in items)
    for group, count in COUNTS.items():
        items = select(by_group[group], count, excluded)
        chosen.extend(('formal', r) for r in items)
        excluded.update(r['sample_id'] for r in items)
    manifest = json.loads((ROOT / 'research/results/T029/resource_manifest.json').read_text())
    cases = []
    resource_hashes = {}
    for split, original in chosen:
        public = deepcopy(original['input'])
        pdf = (ROOT / 'data/MMLongBench/documents' / public['doc_id']).resolve()
        pdf_hash = sha(pdf)
        if manifest.get(str(pdf)) != pdf_hash:
            raise ValueError(f'PDF source identity changed: {pdf}')
        summary = Path('/home/yzx/doct/artifacts/mmlb/qwen35_9b/summaries') / (public['doc_id']+'.json')
        summary_hash = sha(summary)
        if manifest.get(str(summary)) != summary_hash:
            raise ValueError(f'Summary source identity changed: {summary}')
        resource_hashes[str(pdf)] = pdf_hash
        resource_hashes[str(summary)] = summary_hash
        case = dict(sample_id=original['sample_id'], dataset_index=original['dataset_index'],
            split=split, group=original['group'], input=deepcopy(original['analysis_input']),
            pdf_path=str(pdf), pdf_sha256=pdf_hash, summary_path=str(summary), summary_sha256=summary_hash,
            candidate_pages=deepcopy(original['candidate_pages_by_level']['0']),
            question_sha256=digest(public['question']), seed=SEED+original['dataset_index'])
        cases.append(case)
    # Shuffle arms' common sample order only after fixed strata are assembled.
    cases.sort(key=lambda c: (c['split'] != 'interface', hashed(c['sample_id'])))
    ART.mkdir(parents=True, exist_ok=True); OUT.mkdir(parents=True, exist_ok=True)
    casepath = ART / 'cases.jsonl'
    body = b''.join(encoded(c)+b'\n' for c in cases)
    if casepath.exists() and casepath.read_bytes() != body:
        raise ValueError('Cohort already exists with different identities')
    casepath.write_bytes(body)
    receipt = dict(experiment='T045', seed=SEED, source_path=str(source), source_sha256=sha(source),
        counts_by_split_group=dict(Counter(c['split']+':'+c['group'] for c in cases)),
        samples=len(cases), physical_pdfs=len({c['pdf_sha256'] for c in cases}),
        cases_path=str(casepath), cases_sha256=sha(casepath),
        ids=[dict(sample_id=c['sample_id'],split=c['split'],group=c['group'],
                  dataset_index=c['dataset_index'],pdf_sha256=c['pdf_sha256']) for c in cases],
        selection_uses_predictions_or_scores=False, historical_exposure='all1091 are development data',
        resources=resource_hashes)
    immutable(OUT / 'selection.json', receipt)
    print(json.dumps({k:v for k,v in receipt.items() if k not in ('ids','resources')},ensure_ascii=False))

if __name__ == '__main__':
    prepare()
