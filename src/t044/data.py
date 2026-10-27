"""CPU-only T044 eligibility, native source indexing and frozen pilot data.

Run after reviewing the question-only rule. No model, judge or GPU imports.
Original answers/evidence labels are joined only after durable ID selection.
"""
from __future__ import annotations

import argparse
import base64
from collections import Counter, defaultdict
import gzip
import hashlib
import json
from pathlib import Path
import re
import statistics
import time

from .method import VERSION, canonical, full_native_map_text, select_pages

ROOT = Path(__file__).resolve().parents[2]
ART = Path('/home/yzx/doct/artifacts/T044')
COHORT = ROOT / 'research/results/T029/cohort.jsonl'
BASE = ROOT / 'research/results/T029_r2/arms/r1/s1c0p0'
PDF_AUDIT = ROOT / 'research/results/T022/provenance/pdf_resource_audit.json'
NATIVE = Path('/home/yzx/doct/artifacts/data/MMLongBench/samples.json')
TOKENIZER = Path('/home/yzx/doct/artifacts/models/Qwen3.5-9B/tokenizer.json')
NATIVE_MAP_MAX_INPUT_TOKENS = 49152
RULE = 'T044-question-only-v1'
PATTERNS = dict(
    enumeration=r'\b(?:list\s+(?:all|every)|enumerate|identify\s+all|name\s+all|what\s+are\s+all)\b',
    count_global=r'\bhow\s+many\b(?!\s+(?:more|fewer|less))',
    aggregate=r'\b(?:sum\s+of|combined\s+(?:total|number|amount)|total\s+(?:number|amount|sum)|altogether|aggregate)\b')
GLOBAL = r'\b(?:document|report|paper|article|slides|guidebook|ppt|handbook|in total|all|entire|across|throughout)\b'
LOCAL = r'\b(?:page|slide|figure|table)\s*(?:no\.?\s*)?\d+\b'
CAPTION = re.compile(r'^\s*(table|figure|fig\.)\s*(\d+(?:[.-]\d+)*)\b', re.I)
NUMBERED = re.compile(r'^\s*(\d{1,3})[.)]\s+\S')
CONTINUED = re.compile(r'\b(?:continued|cont[’\x27]?d|carried\s+forward|brought\s+forward)\b', re.I)


def rows(path):
    with Path(path).open() as stream:
        for line in stream:
            if line.strip():
                yield json.loads(line)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def save(path, value, *, raw=False):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    content = value if raw else canonical(value) + b'\n'
    if path.exists():
        if path.read_bytes() != content:
            raise ValueError(f'Frozen artifact changed: {path}')
    else:
        with path.open('xb') as stream:
            stream.write(content)


def save_rows(path, values):
    save(path, b''.join(canonical(value) + b'\n' for value in values), raw=True)


def eligibility(question):
    hits = [name for name, pattern in PATTERNS.items()
            if re.search(pattern, question, re.I) and
            (name != 'count_global' or re.search(GLOBAL, question, re.I))]
    return [] if re.search(LOCAL, question, re.I) else hits


def select(artifact=ART, formal=24):
    artifact = Path(artifact)
    if formal != -1 and formal < 1:
        raise ValueError('formal must be positive, or -1 for all remaining unique PDFs')
    audit = json.loads(PDF_AUDIT.read_bytes())
    physical = {r['file']: r for r in audit['files']}
    excluded = set(audit['hash_mismatch_files']) | set(audit['size_mismatch_files'])
    public = []
    # Only this explicit projection is allowed to enter eligibility or ranking.
    for r in rows(COHORT):
        q = dict(sample_id=r['sample_id'], dataset_index=r['dataset_index'],
                 input={k: r['input'][k] for k in ('doc_id', 'question')})
        f = physical[q['input']['doc_id']]
        q.update(pdf_path=f['real_path'], pdf_sha256=f['sha256'], total_pages=f['pages'])
        public.append(q)
    if len(public) != 1091 or len({r['sample_id'] for r in public}) != 1091:
        raise ValueError('Expected all 1091 public identities')
    eligible, decisions = [], []
    for q in public:
        hits = eligibility(q['input']['question'])
        decision = 'ineligible_question_rule' if not hits else ('known_pdf_identity_anomaly' if q['input']['doc_id'] in excluded else 'eligible')
        decisions.append(dict(sample_id=q['sample_id'], rule_hits=hits, decision=decision))
        if decision == 'eligible':
            q.update(rule_hits=hits, selection_hash=hashlib.sha256((RULE + ':' + q['sample_id']).encode()).hexdigest())
            eligible.append(q)
    eligible.sort(key=lambda q: (q['selection_hash'], q['sample_id']))
    unique, seen = [], set()
    for q in eligible:
        if q['pdf_sha256'] not in seen:
            unique.append(dict(q)); seen.add(q['pdf_sha256'])
    selected = unique if formal == -1 else unique[:formal + 2]
    if formal != -1 and len(selected) != formal + 2:
        raise ValueError('Insufficient different physical PDFs; never replace by correctness')
    for i, q in enumerate(selected):
        q.update(split='interface' if i < 2 else 'formal', selection_position_1based=i + 1)
        if sha(q['pdf_path']) != q['pdf_sha256']:
            raise ValueError('Physical source differs from integrity audit')
    freeze = dict(experiment='T044', rule=RULE, patterns=PATTERNS, global_count_cue=GLOBAL,
                  local_question_exclusion=LOCAL, population=len(public), eligible_questions=len(eligible),
                  eligible_unique_pdfs=len(unique), selected_questions=len(selected),
                  selected_ids=[q['sample_id'] for q in selected], formal_requested=formal,
                  split_counts=dict(Counter(q['split'] for q in selected)),
                  ordering='ascending sha256(T044-question-only-v1 + colon + sample_id), first question per physical PDF',
                  selection_uses_labels=False, selection_uses_old_scores=False,
                  selection_uses_old_predictions=False, selection_uses_source_triggers=False,
                  excluded_pdf_ids=sorted(excluded),
                  prior_exposure='Public MMLongBench questions used in prior work here; development pilot, not independent confirmation',
                  limitations='Lexical eligibility deliberately retains single-location lookups and visual counting; no post-selection semantic replacement',
                  source_sha256={str(p):sha(p) for p in (COHORT, PDF_AUDIT)})
    # Freeze the chosen IDs before any source-content or reference-label access.
    save(artifact / 'selection_freeze.json', freeze)
    save_rows(artifact / 'selection_candidates.jsonl', decisions)
    save_rows(artifact / 'eligible_questions.jsonl', eligible)
    save_rows(artifact / 'selected_questions.jsonl', selected)
    return selected, freeze


def _signature(text):
    words = re.findall(r'[a-z]{3,}', text.casefold())
    return ' '.join(words) if len(words) >= 3 else ''


def source_index(pdf, pdf_sha256):
    """Native text and geometry only; identical whole-document data for B/C."""
    pages = []; toc = pdf.get_toc(); source_section = None
    toc_at = defaultdict(list)
    for level, title, page in toc:
        if 1 <= page <= len(pdf):
            toc_at[page].append(dict(level=level, text=title, source='pdf_outline', page=page))
    for i, page in enumerate(pdf, 1):
        raw = page.get_text('dict'); lines = []
        for bi, block in enumerate(raw.get('blocks', [])):
            if block.get('type') != 0:
                continue
            for li, line in enumerate(block.get('lines', [])):
                spans = line.get('spans', []); text = ''.join(s.get('text', '') for s in spans).strip()
                if text:
                    lines.append(dict(id=f'p{i}:b{bi}:l{li}', text=text, bbox=list(line['bbox']),
                                      size=max((s.get('size', 0.) for s in spans), default=0.)))
        sizes = [line['size'] for line in lines]; middle = statistics.median(sizes) if sizes else 0.
        headings = [line for line in lines[:18] if len(line['text']) <= 140 and
                    re.match(r'^\d+(?:\.\d+)*\s+[A-Z]', line['text']) and line['size'] >= middle]
        if toc_at[i]:
            source_section = dict(toc_at[i][-1], key='outline:' + str(i) + ':' + toc_at[i][-1]['text'])
        elif headings:
            line = headings[0]
            source_section = dict(key=line['id'], text=line['text'], page=i, source='numbered_native_heading', line_id=line['id'])
        captions = [dict(id=line['id'], text=line['text'], key=m.group(1).lower().replace('fig.', 'figure') + ':' + m.group(2))
                    for line in lines if (m := CAPTION.match(line['text']))]
        numbered = [dict(id=line['id'], number=int(m.group(1)), text=line['text'])
                    for line in lines if (m := NUMBERED.match(line['text']))]
        continued = [dict(id=line['id'], text=line['text']) for line in lines
                     if len(line['text']) <= 80 and CONTINUED.search(line['text'])]
        header = [dict(id=line['id'], signature=_signature(line['text']), text=line['text']) for line in lines
                  if line['bbox'][1] < page.rect.height * .40 and _signature(line['text'])]
        words = page.get_text('words')
        numeric_words = [w for w in words if re.fullmatch(r'\(?[-−+]?[$£€]?\d[\d,.%)]*', w[4])]
        columns = {round(w[0] / 24) for w in numeric_words}
        tablelike = len(numeric_words) >= 8 and len(columns) >= 3
        pages.append(dict(page=i, width=page.rect.width, height=page.rect.height,
                          text=page.get_text(), lines=lines, captions=captions,
                          numbered_records=numbered, continuation_markers=continued,
                          header_signatures=header, tablelike=tablelike,
                          numeric_word_count=len(numeric_words), section=source_section))
    signature_df = Counter(s['signature'] for p in pages for s in {h['signature']:h for h in p['header_signatures']}.values())
    edges = []
    def edge(a, b, kind, strength, support):
        for left, right in ((a, b), (b, a)):
            edges.append(dict(from_page=left, to_page=right, kind=kind, strength=strength, support=support))
    for previous, current in zip(pages, pages[1:]):
        a, b = previous['page'], current['page']
        pc = {c['key']:c for c in previous['captions']}; cc = {c['key']:c for c in current['captions']}
        shared_captions = sorted(set(pc) & set(cc))
        if shared_captions:
            edge(a, b, 'repeated_adjacent_caption_id', 2.8,
                 [item for key in shared_captions for item in (pc[key],cc[key])])
        if (previous['tablelike'] or current['tablelike']) and current['continuation_markers']:
            edge(a, b, 'explicit_continuation_marker', 3., current['continuation_markers'])
        ph = {h['signature']:h for h in previous['header_signatures']}; ch = {h['signature']:h for h in current['header_signatures']}
        shared = [s for s in sorted(set(ph) & set(ch)) if signature_df[s] <= max(2, len(pages) // 5)]
        if previous['tablelike'] and current['tablelike'] and shared:
            edge(a, b, 'repeated_adjacent_native_header', 2.5,
                 [item for sig in shared for item in (ph[sig],ch[sig])])
        pr, cr = previous['numbered_records'], current['numbered_records']
        if len(pr) >= 2 and len(cr) >= 2 and pr[-1]['number'] + 1 == cr[0]['number']:
            edge(a, b, 'consecutive_numbered_records', 2., [pr[-1],cr[0]])
    # A source-defined section is a weaker closure signal; no document-wide
    # fallback section is invented when outline/numbered headings are absent.
    sections = defaultdict(list)
    for page in pages:
        if page['section']:
            sections[page['section']['key']].append(page)
    for group in sections.values():
        for left in group:
            for right in group:
                if left['page'] != right['page']:
                    edges.append(dict(from_page=left['page'], to_page=right['page'],
                                      kind='shared_source_section', strength=1., support=[left['section']]))
    return dict(schema='T044_native_source_v1', pdf_sha256=pdf_sha256, pages=pages,
                page_count=len(pages), structure_edges=edges,
                structure_rules=VERSION, parser='PyMuPDF native text/dict/words and PDF outline; no OCR or model',
                synthetic_metadata=False)


def _tag(prompt, name):
    values = re.findall(r'<' + name + r'>(.*?)</' + name + '>', prompt, re.S)
    if len(values) != 1:
        raise ValueError('Expected one source prompt tag: ' + name)
    return values[0].strip()


def prepare(artifact=ART, formal=24):
    import pymupdf
    from PIL import Image
    from io import BytesIO
    from tokenizers import Tokenizer
    began = time.time(); artifact = Path(artifact).resolve()
    selected, freeze = select(artifact, formal)
    tokenizer = Tokenizer.from_file(str(TOKENIZER))
    ids = {r['sample_id'] for r in selected}
    histories = {}
    for r in rows(BASE / 'results.jsonl'):
        if r['sample_id'] in ids:
            histories[r['sample_id']] = {k:r[k] for k in ('sample_id','input','pages_for_qa','trace_path','trace_sha256','seed')}
    requests = {}
    for r in rows(BASE / 'requests.jsonl'):
        if r.get('sample_id') in ids and r.get('stage') == 'qa' and r.get('event') == 'end':
            if r['sample_id'] in requests:
                raise ValueError('Multiple historical QA requests')
            requests[r['sample_id']] = r
    if set(histories) != ids or set(requests) != ids:
        raise ValueError('Missing selected original baseline input; never replace sample')
    cases = []; diagnostics = []; indexes = {}
    for selected_row in selected:
        sid = selected_row['sample_id']; old = histories[sid]; request = requests[sid]
        if old['input'] != selected_row['input'] or sha(old['trace_path']) != old['trace_sha256']:
            raise ValueError('Historical question/trace identity changed')
        wire = request['request_wire']
        if sha(wire['path']) != wire['stored_sha256']:
            raise ValueError('Stored source wire changed')
        body = gzip.decompress(Path(wire['path']).read_bytes())
        if hashlib.sha256(body).hexdigest() != wire['sha256'] or wire['sha256'] != request['request_sha256']:
            raise ValueError('Decoded source wire changed')
        payload = json.loads(body); original = list(old['pages_for_qa'])
        if (payload['max_tokens'] != 16384 or payload['temperature'] != .1 or
                payload['top_p'] != .001 or payload['seed'] != old['seed'] or
                payload['chat_template_kwargs'] != {'enable_thinking':False}):
            raise ValueError('Frozen source decoding configuration differs')
        parts = payload['messages'][0]['content']
        if _tag(parts[0]['text'], 'question') != selected_row['input']['question'].strip():
            raise ValueError('Source payload question differs')
        if [int(x.strip()) for x in _tag(parts[0]['text'], 'retrieved_pages').split(',')] != original:
            raise ValueError('Original page declaration differs')
        originals = [p for p in parts if p['type'] == 'image_url']
        if len(original) != len(set(original)) or len(originals) != len(original):
            raise ValueError('Original page/image mismatch')
        payload_path = artifact / 'source_qa_payloads' / f'{sid}.json'; save(payload_path, body, raw=True)
        with pymupdf.open(selected_row['pdf_path']) as pdf:
            if len(pdf) != selected_row['total_pages'] or any(type(p) is not int or not 1 <= p <= len(pdf) for p in original):
                raise ValueError('Physical PDF pages changed')
            pdfhash = selected_row['pdf_sha256']
            index_path = artifact / 'native' / pdfhash / 'source_index.json'
            if pdfhash not in indexes:
                indexes[pdfhash] = source_index(pdf, pdfhash); save(index_path, indexes[pdfhash])
            index = indexes[pdfhash]
            selector = select_pages(selected_row['input']['question'], original, index)
            union = list(original)
            for p in selector['B'] + selector['C']:
                if p not in union:
                    union.append(p)
            original_png = {p:base64.b64decode(part['image_url']['url'].split(',',1)[1],validate=True) for p,part in zip(original,originals)}
            images = []
            for p in union:
                pix = pdf[p-1].get_pixmap(dpi=150, colorspace=pymupdf.csRGB, alpha=False)
                png = original_png[p] if p in original_png else pix.tobytes('png')
                with Image.open(BytesIO(png)) as im:
                    rgb = im.convert('RGB')
                    if rgb.size != (pix.width,pix.height) or rgb.tobytes() != pix.samples:
                        raise ValueError(f'Original physical PDF image differs: {sid} page {p}')
                pnghash = hashlib.sha256(png).hexdigest()
                image_path = artifact / 'images' / pdfhash / f'p{p}-{pnghash}.png'; save(image_path,png,raw=True)
                images.append(dict(page=p,path=str(image_path),sha256=pnghash,width=pix.width,height=pix.height,
                                   dpi=150,pdf_sha256=pdfhash,decoded_rgb_sha256=hashlib.sha256(pix.samples).hexdigest(),
                                   original_wire_image=p in original_png))
        selector_path = artifact / 'selectors' / f'{sid}.json'; save(selector_path,selector)
        method_context = dict(version=VERSION, original_pages=original,
                              selected_pages={a:selector[a] for a in ('B','C')}, extra_page_budget=4,
                              source_index_path=str(index_path),source_index_sha256=sha(index_path),
                              selector_path=str(selector_path),selector_sha256=sha(selector_path),
                              source_structure_available=selector['source_structure_available'],
                              selections_differ=selector['selections_differ'],
                              source_access_B_C_equal=True, source_index_scope='entire original physical PDF',
                              selector_cost='CPU-only BM25, native structure graph; no additional model calls')
        map_tokens = len(tokenizer.encode(full_native_map_text(selected_row,index)).ids)
        # Allow 512 tokens for fixed chat-template framing. No truncation and no
        # runtime outcome is used to choose this neutral reference fallback.
        d_fallback = map_tokens + 512 > NATIVE_MAP_MAX_INPUT_TOKENS
        method_context.update(full_native_map_text_tokens=map_tokens,
                              full_native_map_reserved_framing_tokens=512,
                              full_native_map_input_token_cap=NATIVE_MAP_MAX_INPUT_TOKENS,
                              tokenizer_path=str(TOKENIZER), tokenizer_sha256=sha(TOKENIZER),
                              D_execution_arm='B' if d_fallback else 'D',
                              D_fallback_reason='full_native_text_over_fixed_token_cap' if d_fallback else None)
        case=dict(selected_row, images=images, pages_for_qa=original, seed=old['seed'], method_context=method_context,
                  source_qa_payload_path=str(payload_path),source_qa_payload_sha256=sha(payload_path),
                  source_trace_path=old['trace_path'],source_trace_sha256=old['trace_sha256'],
                  source_wire_path=wire['path'],source_wire_stored_sha256=wire['stored_sha256'])
        cases.append(case)
        diagnostics.append(dict(sample_id=sid,split=case['split'],pdf_sha256=case['pdf_sha256'],
                                total_pages=case['total_pages'],original_pages=original,B=selector['B'],C=selector['C'],
                                source_structure_available=selector['source_structure_available'],
                                selections_differ=selector['selections_differ'],
                                D_execution_arm=method_context['D_execution_arm'],
                                full_native_map_text_tokens=map_tokens,
                                trigger_types=dict(Counter(e['kind']for e in selector['triggered_edges'])),
                                selected_trigger_types=dict(Counter(e['kind']for e in selector['selected_edges'])),
                                native_characters=sum(len(p['text']) for p in index['pages']),
                                native_text_pages=sum(bool(p['text'].strip()) for p in index['pages'])))
    # Selection receipt is already durable; labels are solely for the grader.
    native=json.loads(NATIVE.read_bytes()); labels=[]
    for case in cases:
        label=native[case['dataset_index']]
        if any(label[k] != case['input'][k] for k in ('doc_id','question')):
            raise ValueError('Native label identity differs from original question')
        analysis={k:label[k] for k in ('doc_id','question','answer','evidence_pages','answer_format','doc_type')}
        labels.append(dict(sample_id=case['sample_id'],split=case['split'],input=analysis))
        # Keep the on-disk generation cases label-free. The shared runner can
        # join labels only in its separate grader boundary.
    save_rows(artifact/'cases.jsonl',cases);save_rows(artifact/'labels.jsonl',labels)
    save_rows(artifact/'selector_diagnostics.jsonl',diagnostics)
    receipt=dict(experiment='T044',status='CPU_PREPARED_NO_GENERATION',method_version=VERSION,
                 cases=len(cases),splits=dict(Counter(c['split']for c in cases)),
                 physical_pdfs=len({c['pdf_sha256']for c in cases}),eligible_questions=freeze['eligible_questions'],
                 eligible_unique_pdfs=freeze['eligible_unique_pdfs'],
                 source_trigger_cases=sum(d['source_structure_available']for d in diagnostics),
                 changed_selection_cases=sum(d['selections_differ']for d in diagnostics),
                 no_trigger_preserved_in_denominator=True, shared_full_source_B_C=True,
                 maximum_added_pages=4, question_only_rule=RULE, generation_calls=0,judge_calls=0,
                 native_label_file_only= str(artifact/'labels.jsonl'),
                 elapsed_seconds=round(time.time()-began,3),
                 D_neutral_B_fallback_ids=[d['sample_id']for d in diagnostics if d['D_execution_arm']=='B'],
                 sources={str(p):sha(p) for p in (COHORT,PDF_AUDIT,BASE/'results.jsonl',BASE/'requests.jsonl',NATIVE,TOKENIZER,Path(__file__),Path(__file__).with_name('method.py'))},
                 artifacts={str(artifact/name):sha(artifact/name)for name in ('selection_freeze.json','cases.jsonl','labels.jsonl','selector_diagnostics.jsonl')})
    # Elapsed wall-clock belongs to a nonfrozen execution log; omit it from the
    # immutable reproducibility receipt so byte-identical local replay succeeds.
    elapsed=receipt.pop('elapsed_seconds');save(artifact/'data_receipt.json',receipt)
    return dict(receipt,preparation_elapsed_seconds=elapsed)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command',choices=('select','prepare'),nargs='?',default='prepare')
    parser.add_argument('--artifact',type=Path,default=ART)
    parser.add_argument('--formal',type=int,default=24)
    args=parser.parse_args()
    if args.command=='select': _,result=select(args.artifact,args.formal)
    else: result=prepare(args.artifact,args.formal)
    print(json.dumps(result,ensure_ascii=False,sort_keys=True))


if __name__=='__main__':main()
