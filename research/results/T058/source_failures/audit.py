"""CPU-only trace/source receipts for all six T057 DocLens standing failures.

No model calls, no scoring, no changes to frozen results. Source PDF hashes below
are inherited from the T057 frozen public manifest; this focused audit reads the
PDF text and checks the actual compressed wire and author image transformation.
Run: /home/yzx/doct/artifacts/T057/venv/bin/python research/results/T058/source_failures/audit.py
"""
import base64
import gzip
import hashlib
import io
import json
import re
from pathlib import Path

import pymupdf
from PIL import Image

ROOT = Path(__file__).resolve().parents[4]
ART = Path('/home/yzx/doct/artifacts/T057')
OUT = Path(__file__).resolve().parent


def readl(path):
    return [json.loads(s) for s in Path(path).read_text().splitlines() if s]


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def resized_sha(path):
    # Exact public DocLens utils/generation_utils.py::_resize_image_sync recipe.
    raw = Path(path).read_bytes()
    img = Image.open(io.BytesIO(raw))
    buf = io.BytesIO()
    img.resize((int(img.width * .5), int(img.height * .5)),
               Image.Resampling.LANCZOS).save(buf, format='JPEG', quality=85, optimize=True)
    return hashlib.sha256(buf.getvalue()).hexdigest()


paired = json.loads((ROOT / 'research/results/T057/paired.json').read_text())['cases']
selected = sorted(r['sample_id'] for r in paired
                  if r['split'] == 'formal' and r['scores']['L'] == 0)
assert selected == ['mmlb-0381', 'mmlb-0495', 'mmlb-0548', 'mmlb-0898', 'mmlb-0940', 'mmlb-0994']
public = {r['sample_id']: r for r in readl(ART / 'public_cases.jsonl')}
results = {r['sample_id']: r for r in readl(ROOT / 'research/results/T057/arms/L/results.jsonl')}
journal = readl(ROOT / 'research/results/T057/generation_requests.jsonl')
sources = json.loads((ART / 'doclens_resources.json').read_text())['documents']
labels = {r['sample_id']: r for r in readl(ROOT / 'research/results/T057/judgments.jsonl')
          if r['arm'] == 'L'}
source_pages = {
    'mmlb-0381': [3, 4, 6, 7, 8, 9, 10, 15, 16],
    'mmlb-0495': [16, 18], 'mmlb-0548': [13],
    'mmlb-0898': [1, 29, 30], 'mmlb-0940': [13],
    'mmlb-0994': [3, 62, 63, 64, 65, 66, 67, 68],
}
cases = []
for sid in selected:
    result = results[sid]
    o = result['official_result']
    case = public[sid]
    doc = sources[case['input']['doc_id']]
    rawpdf = pymupdf.open(case['pdf_path'])
    native = {str(p): rawpdf[p-1].get_text() for p in source_pages[sid]}
    receipts = []
    for event in journal:
        if not (event.get('event') == 'end' and event.get('sample_id') == sid
                and event.get('arm') == 'L'):
            continue
        assert event['status_code'] == 200 and event['outcome'] == 'received'
        reqspec, resspec = event['request'], event['response']
        assert sha(reqspec['path']) == reqspec['sha256']
        assert sha(resspec['path']) == resspec['sha256']
        req = json.load(gzip.open(reqspec['path'], 'rt'))
        response = json.loads(Path(resspec['path']).read_text())
        partlist = [p for m in req['messages'] if isinstance(m['content'], list)
                    for p in m['content']]
        images = [p for p in partlist if p['type'] == 'image_url']
        receipt = dict(stage=event['stage'], request=reqspec, response=resspec,
                       image_count=len(images), candidate_count=len(response['choices']),
                       finish_reasons=[c['finish_reason'] for c in response['choices']])
        if 'AnswerSampler' in event['stage']:
            for i, choice in enumerate(response['choices'], 1):
                assert choice['message']['content'] == o[f'cand{i}_response']
            image_receipts = []
            current_page = None
            screenshot_next = False
            for index, part in enumerate(partlist):
                if part['type'] == 'text':
                    m = re.match(r'---- Screenshot of page (\d+) ----', part['text'])
                    if m:
                        current_page, screenshot_next = int(m[1]), True
                    continue
                actual = base64.b64decode(part['image_url']['url'].split(',', 1)[1])
                actual_sha = hashlib.sha256(actual).hexdigest()
                page = next(p for p in doc['mineru_pages'] if p['page'] == current_page)
                if screenshot_next:
                    choices = [Path(page['markdown']['path']).parent.parent / f'{current_page}.jpeg']
                else:
                    choices = [Path(s['path']) for s in page['figures']]
                matched = [str(p) for p in choices if resized_sha(p) == actual_sha]
                assert len(matched) == 1, (sid, index, current_page, matched)
                image_receipts.append(dict(content_index=index, page=current_page,
                                           kind='screenshot' if screenshot_next else 'element_crop',
                                           wire_sha256=actual_sha, source_path=matched[0],
                                           source_sha256=sha(matched[0]),
                                           exact_author_resize_match=True))
                screenshot_next = False
            receipt['images'] = image_receipts
            receipt['candidate_raw_responses_match_result_record'] = True
        elif 'Adjudicator' in event['stage']:
            assert len(images) == 0
            assert response['choices'][0]['message']['content'] == o['adjudicator_response']
            receipt['raw_response_matches_result_record'] = True
        receipts.append(receipt)
    cases.append(dict(sample_id=sid, question=case['input']['question'],
                      doc_id=case['input']['doc_id'], source_pdf_path=case['pdf_path'],
                      source_pdf_sha256_from_frozen_manifest=case['pdf_sha256'],
                      source_pdf_hash_recomputed_this_focused_audit=False,
                      source_native_text=native, navigation_union=result['candidate_pages'],
                      navigator_candidates=[dict(candidate=i, pages=o[f'pgnav_cand{i}_located_pages'],
                                                 prediction=o[f'pgnav_cand{i}_prediction'][:1000],
                                                 prediction_was_truncated_in_this_audit=len(o[f'pgnav_cand{i}_prediction'])>1000)
                                            for i in range(1,9)],
                      answer_candidates=[dict(candidate=i, prediction=o[f'cand{i}_prediction'],
                                              analysis=o[f'cand{i}_analysis']) for i in range(1,9)],
                      adjudicator_analysis=o['adjudicator_analysis'],
                      final_prediction=result['final_answer'], execution_status=result['execution_status'],
                      standing_label=labels[sid]['score'],
                      standing_reference_for_diagnosis_only=labels[sid]['raw_judgment']['ground_truth'],
                      wire_receipts=receipts))
receipt = dict(status='PASS', task='T058 posthoc source and trace analysis',
               selection='All six formal T057 L standing failures; no handpicked exclusion',
               generation_calls=0, judge_calls=0, standing_scores_changed=False,
               candidate_correctness_regraded=False,
               answer_sampler_images_exactly_matched=sum(len(s.get('images', [])) for c in cases for s in c['wire_receipts']),
               all_six_adjudicators_have_zero_images=True,
               limitations=['Source observations are single-reviewer diagnostic facts, not new accuracy grades.',
                            'Observed candidate loss does not establish the benefit of a source-aware intervention.',
                            'PDF hashes are inherited from prior complete T057 audit; no redundant full audit performed.',
                            'A matching crop wire proves what pixels were supplied, not that the model used them.',
                            'This exposed development cohort is not a new held-out evaluation.'],
               inputs={str(p.relative_to(ROOT)):sha(p) for p in [ROOT/'research/results/T057/paired.json',
                     ROOT/'research/results/T057/arms/L/results.jsonl',
                     ROOT/'research/results/T057/generation_requests.jsonl',
                     ROOT/'research/results/T057/judgments.jsonl']}, cases=cases)
(OUT/'trace_source_audit.json').write_text(json.dumps(receipt, ensure_ascii=False, indent=2)+'\n')
print(json.dumps({k:v for k,v in receipt.items() if k not in ['cases','inputs']},ensure_ascii=False))

# The 160-row historical cohort: preserve all standing labels and identify only
# the opportunities where A or C2 already had a positive standing label and L did not.
label_paths = dict(A=ROOT/'research/results/T045/judgments.jsonl',
                   C2=ROOT/'research/results/T046/judgments.jsonl',
                   L=ROOT/'research/results/T049/judgments.jsonl')
arm_names = dict(A='A_sd', C2='C2_zero_bm25_fallback', L='B_doclens')
maps = {k:{r['sample_id']:r for r in readl(p)
           if r['split']=='formal' and r['arm']==arm_names[k]} for k,p in label_paths.items()}
assert all(len(v)==160 for v in maps.values())
opportunities = sorted(sid for sid in maps['L'] if maps['L'][sid]['score']==0
                       and (maps['A'][sid]['score']==1 or maps['C2'][sid]['score']==1))
assert opportunities == ['mmlb-0091','mmlb-0121','mmlb-0197','mmlb-0267','mmlb-0270',
                         'mmlb-0381','mmlb-0548','mmlb-0561','mmlb-0568','mmlb-0623',
                         'mmlb-0780','mmlb-0879','mmlb-0940']
legacy_results = {r['sample_id']:r for r in readl(ROOT/'research/results/T048/arms/B_doclens/results.jsonl')}
legacy_cases = []
for sid in opportunities:
    l = legacy_results[sid]
    row = dict(sample_id=sid, standing_scores={k:v[sid]['score'] for k,v in maps.items()},
               L_execution_status=l['execution_status'], L_prediction=l.get('predicted_answer',''),
               L_error_type=l.get('error_type'), L_error=l.get('error'),
               L_pages_for_qa=l.get('pages_for_qa',[]))
    if sid in ['mmlb-0267','mmlb-0270','mmlb-0623']:
        tp = Path(f'/home/yzx/doct/artifacts/T045/traces/B_doclens/{sid}.json')
        tr = json.loads(tp.read_text()); o=tr['official_result']
        row['additional_L_trace_read'] = dict(path=str(tp),sha256=sha(tp),
            provenance='Existing audited T045 trace reused in T048; no new full wire/image replay here',
            answer_candidates=[dict(candidate=i,prediction=o[f'cand{i}_prediction'],
                                    analysis=o[f'cand{i}_analysis']) for i in range(1,9)],
            adjudicator_analysis=o['adjudicator_analysis'],
            final_answer=tr['final_answer'])
    legacy_cases.append(row)
legacy = dict(status='PASS', selected_count=len(legacy_cases), generation_calls=0, judge_calls=0,
              standing_scores_changed=False, selection='L score 0 and (A score 1 or C2 score 1), matched historical 160 rows',
              reference_sources={str(p.relative_to(ROOT)):sha(p) for p in label_paths.values()},
              note='Opportunity count is an oracle description, not achieved router accuracy or causal repair estimate.',
              cases=legacy_cases)
(OUT/'historical_13_opportunities.json').write_text(json.dumps(legacy,ensure_ascii=False,indent=2)+'\n')
print('Historical opportunities:',len(legacy_cases))
