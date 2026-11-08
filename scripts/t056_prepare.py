"""CPU-only source packets for the T056 relation-information pilot."""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import re
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
ART = Path('/home/yzx/doct/artifacts/T056')
OUT = ROOT / 'research/results/T056'

def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''): h.update(b)
    return h.hexdigest()

def digest(x):
    return hashlib.sha256(json.dumps(x, ensure_ascii=False, sort_keys=True).encode()).hexdigest()

def rows(p):
    return [json.loads(s) for s in Path(p).read_text().splitlines() if s.strip()]

def save_new(p, x):
    p = Path(p); p.parent.mkdir(parents=True, exist_ok=True)
    data = (json.dumps(x, ensure_ascii=False, sort_keys=True, indent=2)+'\n').encode()
    if p.exists() and p.read_bytes() != data: raise RuntimeError('Refusing overwrite: '+str(p))
    if not p.exists(): p.write_bytes(data)

def prepare():
    from src.t034.data import METRIC_RE, CONDITION_RE
    import fitz
    if (OUT/'selection.json').exists(): raise RuntimeError('Selection exists')
    population = Path('/home/yzx/doct/artifacts/T040/question_population.jsonl')
    public = rows(population)
    by_id = {c['sample_id']: c for c in public}
    smoke_ids = ['mmlb-0351', 'mmlb-0547']
    excluded_pdfs = {by_id[s]['pdf_sha256'] for s in smoke_ids}
    eligible = [c for c in public if not c['known_pdf_identity_anomaly']
                and not c['known_anomaly_pdf_sha'] and c['pdf_sha256'] not in excluded_pdfs
                and METRIC_RE.search(c['input']['question'])
                and len(CONDITION_RE.findall(c['input']['question'])) >= 2]
    eligible.sort(key=lambda c: digest(['T056-20261108-v1', c['sample_id']]))
    chosen = [dict(by_id[s], split='smoke') for s in smoke_ids]
    seen = set(excluded_pdfs)
    for c in eligible:
        if c['pdf_sha256'] in seen: continue
        seen.add(c['pdf_sha256']); chosen.append(dict(c, split='formal'))
        if len(chosen) == 26: break
    if len(chosen) != 26: raise RuntimeError('Need 24 distinct formal PDFs')
    # Identity/eligibility are fixed before this private join. No answer is
    # exposed to packet reviewers or to the selection algorithm.
    truth = {c['sample_id']: c for c in rows('/home/yzx/doct/artifacts/T053/cases.jsonl')}
    ranking = {c['sample_id']: c for c in rows(ROOT/'research/results/T053/retrieval.jsonl')}
    index = []; private = []; public_cases = []
    for c in chosen:
        t = truth[c['sample_id']]
        if c['input'] != {k:t['input'][k] for k in ('doc_id','question')}: raise RuntimeError('Identity')
        gold = sorted(set(t['input'].get('evidence_pages', [])))
        # All arms share privileged reference pages plus the same top-ranked
        # distractor, bounded at eight pages; no old model prediction is read.
        if len(gold) > 7: raise RuntimeError('Reference evidence exceeds page cap; no replacement')
        pages = list(gold)
        for p in ranking[c['sample_id']]['fixed_ranked_pages']:
            if p not in pages: pages.append(p)
            if len(pages) >= max(3, len(gold)+1): break
        pages = sorted(pages)
        packet = ART/'packets'/c['sample_id']; packet.mkdir(parents=True, exist_ok=True)
        doc = fitz.open(c['pdf_path']); native = []
        for p in pages:
            page = doc[p-1]
            path = packet/f'p{p}.png'
            page.get_pixmap(dpi=150, alpha=False).save(path)
            words = [dict(id=f'p{p}w{i}', text=w[4], bbox=[round(v,3) for v in w[:4]])
                     for i,w in enumerate(page.get_text('words'))]
            native.append(dict(page=p,width=page.rect.width,height=page.rect.height,
                               image=str(path), image_sha256=sha(path), words=words))
        doc.close()
        packet_value = dict(sample_id=c['sample_id'], question=c['input']['question'],
                            split=c['split'], pdf_path=c['pdf_path'], pdf_sha256=c['pdf_sha256'],
                            pages=native)
        save_new(packet/'source.json',packet_value)
        lines = []
        for pg in native:
            lines.append(f"PHYSICAL PAGE {pg['page']} {pg['width']}x{pg['height']}")
            lines.extend(f"{w['id']} {w['bbox']} {w['text']}" for w in pg['words'])
        (packet/'words.txt').write_text('\n'.join(lines)+'\n')
        safe = dict(c, pages=pages, seed=20261108+c['dataset_index'], packet=str(packet/'source.json'))
        public_cases.append(safe)
        private.append(dict(t, split=c['split'], seed=safe['seed']))
        index.append(dict(sample_id=c['sample_id'],split=c['split'],pdf_sha256=c['pdf_sha256'],
                          pages=pages, packet=str(packet/'source.json'), packet_sha256=sha(packet/'source.json')))
    ART.mkdir(parents=True,exist_ok=True)
    for name,data in [('public_cases.jsonl',public_cases),('cases.jsonl',private)]:
        p=ART/name
        if p.exists(): raise RuntimeError('Output already exists')
        p.write_text(''.join(json.dumps(c,ensure_ascii=False,sort_keys=True)+'\n' for c in data))
    save_new(OUT/'selection.json',dict(experiment='T056',unix=time.time(),seed=20261108,
        rule='T034 public metric regex and >=2 condition words; T056-v1 SHA order; one per PDF',
        public_population=str(population),public_population_sha256=sha(population),
        excluded_smoke_pdfs=sorted(excluded_pdfs),eligible_questions=len(eligible),
        eligible_pdfs=len({c['pdf_sha256'] for c in eligible}),cases=index,
        historically_exposed_benchmark=True,selection_used_answers_or_old_scores=False,
        reference_pages_used_only_after_selection=True,
        source_sha256={str(Path(__file__)):sha(__file__)}))
    print(json.dumps(dict(prepared=len(chosen),formal=24,smoke=2)))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['prepare']);a=p.parse_args()
    prepare()
