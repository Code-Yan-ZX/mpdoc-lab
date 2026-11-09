"""Mechanical checks for T057's post-hoc source observations; no model or judge calls."""
import base64
import gzip
import hashlib
import json
import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'research/results/T057'
ART = Path('/home/yzx/doct/artifacts/T057')
read = lambda p: json.loads(Path(p).read_text())
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
rows = lambda p: [json.loads(x) for x in Path(p).read_text().splitlines() if x]
pairs = {x['sample_id']: x for x in read(OUT / 'paired.json')['cases']}
losses = sorted(x['sample_id'] for x in pairs.values() if x['split'] == 'formal' and x['scores']['B'] < x['scores']['A'])
assert losses == sorted(['mmlb-0381', 'mmlb-0751', 'mmlb-0785', 'mmlb-0135'])
cases = {x['sample_id']: x for x in rows(ART / 'public_cases.jsonl')}
starts = [x for x in rows(OUT / 'generation_requests.jsonl') if x['event'] == 'start']
results = {a: {x['sample_id']: x for x in rows(OUT / 'arms' / a / 'results.jsonl')} for a in ('A', 'B', 'L')}
reviewed_images = {'mmlb-0381': [3, 11, 24], 'mmlb-0751': [3, 6], 'mmlb-0135': [11, 19, 22, 32, 35]}
proof = {}
for sid in losses:
    packet = read(cases[sid]['packet_path'])
    context_path = ART / 'extracted' / sid / 'context/result.json'
    context = read(context_path)
    start = next(x for x in starts if x['sample_id'] == sid and x['arm'] == 'B' and x['stage'] == 'qa/attempt1')
    request = json.loads(gzip.decompress(Path(start['request']['path']).read_bytes()))
    assert request['messages'][0]['content'][:-1] == context['content']
    proof[sid] = dict(copied_standing_scores=pairs[sid]['scores'], pdf_sha256=cases[sid]['pdf_sha256'],
                      packet_path=cases[sid]['packet_path'], packet_sha256=sha(cases[sid]['packet_path']),
                      fixed_pages=cases[sid]['pages'], B_evidence_pages=context['evidence_pages'],
                      B_context_path=str(context_path), B_context_sha256=sha(context_path),
                      B_wire_request_path=start['request']['path'], B_wire_request_sha256=sha(start['request']['path']),
                      B_wire_context_exact=True, referenced_page_images=[], reviewed_actual_images=[])
    for index in reviewed_images.get(sid, []):
        url = context['content'][index]['image_url']['url']
        mime, encoded = url.split(',', 1)
        assert mime in ('data:image/png;base64', 'data:image/jpeg;base64')
        image_bytes = base64.b64decode(encoded, validate=True)
        image_path = ART / 'source_review_T057' / f'{sid}-context-{index}{".png" if "png" in mime else ".jpg"}'
        image_path.parent.mkdir(exist_ok=True)
        if not image_path.exists(): image_path.write_bytes(image_bytes)
        assert image_path.read_bytes() == image_bytes
        proof[sid]['reviewed_actual_images'].append(dict(content_index=index, path=str(image_path), sha256=sha(image_path)))
    for pg in packet['pages']:
        if (sid, pg['page']) in {('mmlb-0381', 15), ('mmlb-0751', 15), ('mmlb-0135', 2), ('mmlb-0135', 13)}:
            assert sha(pg['image']) == pg['image_sha256']
            proof[sid]['referenced_page_images'].append(dict(page=pg['page'], path=pg['image'], sha256=pg['image_sha256']))

sid = 'mmlb-0381'
packet = read(cases[sid]['packet_path']); p15 = next(x for x in packet['pages'] if x['page'] == 15)
t15 = Path(p15['native_text']['path']).read_text()
assert re.search(r'Quiz\s*#2', t15) and re.search(r'Quiz\s*#4', t15)
ctx = read(proof[sid]['B_context_path']); txt = '\n'.join(x['text'] for x in ctx['content'] if x['type'] == 'text')
nums = sorted({int(x) for x in re.findall(r'(?i)quiz\s*#\s*(\d+)', txt)})
assert nums == [1, 3, 5, 6] and 15 not in ctx['evidence_pages'] and 10 not in cases[sid]['pages']
page10 = subprocess.run(['pdftotext', '-f', '10', '-l', '10', '-layout', cases[sid]['pdf_path'], '-'], check=True, capture_output=True, text=True).stdout
assert re.search(r'Quiz\s*#7', page10)
label = next(x for x in rows(OUT/'judgments.jsonl') if x['sample_id'] == sid and x['arm'] == 'L')
assert label['score'] == 0 and label['raw_judgment']['ground_truth'] == '6' and label['predicted_answer'] == '7'
nav = next(x for x in starts if x['sample_id'] == sid and x['arm'] == 'L' and x['stage'].endswith('AnswerSampler/attempt1'))
request = json.loads(gzip.decompress(Path(nav['request']['path']).read_bytes()))
parts = next(m['content'] for m in request['messages'] if isinstance(m.get('content'), list))
pos = next(i for i, x in enumerate(parts) if x.get('type') == 'text' and '---- Screenshot of page 10 ----' in x.get('text', ''))
assert parts[pos+1]['type'] == 'image_url'
p10 = Path('/home/yzx/doct/artifacts/DocLens/data/MMLongBenchDoc/documents/f8d3a162ab9507e021d83dd109118b60/10.jpeg')
assert read(OUT/'plan.json')['manifest'][str(p10)] == sha(p10)
proof[sid]['document_scope_conflict'] = dict(p15_native_sha256=sha(p15['native_text']['path']),
    B_text_quiz_identifiers=nums, original_pdf_page_10_contains='Quiz #7', original_pdf_page_10_text_sha256=hashlib.sha256(page10.encode()).hexdigest(),
    original_pdf_page_10_image_path=str(p10), original_pdf_page_10_image_sha256=sha(p10),
    L_answer_sampler_request_path=nav['request']['path'], L_answer_sampler_request_sha256=sha(nav['request']['path']),
    L_answer_sampler_page_10_image_present=True, standing_reference='6', L_prediction='7', standing_L_score=0,
    manual_regrading=False)

sid = 'mmlb-0751';c=read(proof[sid]['B_context_path'])['content']
assert c[3]['type'] == 'image_url' and c[6]['type'] == 'image_url'
assert c[7]['text'].startswith('**Model Comments**: Image of a Fuel System Block Diagram')
assert results['A'][sid]['predicted_answer'] == '7' and results['B'][sid]['predicted_answer'] == '8'
proof[sid]['diagram_observation'] = dict(B_full_page_and_crop_present=True, B_text_is_generic_diagram_description=True,
                                          B_answer_shows_counting_steps=False, causal_claim=False)

sid = 'mmlb-0135';c=read(proof[sid]['B_context_path'])['content']
assert c[22]['type'] == 'image_url' and 'Requires improvement' in c[23]['text'] and 'CQC Logo' in c[24]['text']
assert c[32]['type'] == 'image_url' and c[35]['type'] == 'image_url' and 'Summary of findings' in results['B'][sid]['raw_final_response']
proof[sid]['source_comment_conflict'] = dict(page=13, bbox=[638,38,946,72], raw_ocr='Requires improvement', model_comment='CQC Logo',
    B_output_claims_logo_on_page=2, incorrect_page_13_comment_proved_cause=False)

sid = 'mmlb-0785';b=results['B'][sid]
assert b['execution_status'] == 'failed' and b['final_extraction']['status'] == 'missing_terminal' and b['predicted_answer'] == ''
assert all(x in b['raw_final_response'] for x in ('Chen Mapo Doufu','Yu Zhi Lan','Wenshu Monastery Teahouse'))
proof[sid]['format_observation'] = dict(finish_reason=b['final_finish_reason'], terminal_parser='missing_terminal',
    raw_text_mentions_same_three_names_as_A=True, manual_regrading=False)

result = dict(status='PASS_MECHANICAL_PROVENANCE', scope='All 4 formal B-A losses; no accuracy regrading',
              analysis_script_sha256=sha(__file__), completed_cpu_audit_sha256=sha(OUT/'completed_cpu_audit.json'),
              paired_sha256=sha(OUT/'paired.json'), cases=proof)
(OUT/'source_review_provenance.json').write_text(json.dumps(result, ensure_ascii=False, indent=2)+'\n')
print(json.dumps(dict(status=result['status'], reviewed=len(proof), source_label_conflicts=1,
                      B_wire_context_exact=len(proof), scoring_changed=False)))
