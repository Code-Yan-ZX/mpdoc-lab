"""Independent CPU preflight: immutable pixels, ceilings and private-data canaries.
Never reads generation outputs, judge scores, secrets, APIs or GPU state.
"""
from __future__ import annotations
import argparse
import base64
import copy
import gzip
import hashlib
import inspect
import json
import math
from pathlib import Path
import time

from PIL import Image
import fitz
import numpy as np
from transformers import AutoImageProcessor, AutoTokenizer

from src.t035 import prepare, runner
from src.t035.runner import ARMS, ROOT, digest, encoded, sha, validate_case

BASE = ROOT / 'research/results/T035'
SENTINEL = 'T035_PRIVATE_CANARY_98dcec6a'


def wire_json(spec):
    path = Path(spec['path'])
    assert sha(path) == spec['stored_sha256'], 'source wire stored hash'
    body = gzip.decompress(path.read_bytes())
    assert hashlib.sha256(body).hexdigest() == spec['sha256'], 'source wire raw hash'
    return json.loads(body)


def same_pixels(one, two):
    return one.size == two.size and one.mode == two.mode and one.tobytes() == two.tobytes()


def uniform_floor_resize(source_size, target_size):
    sw, sh = source_size
    tw, th = target_size
    if source_size == target_size:
        return True
    if tw > sw or th > sh:
        return False
    lower = max(tw / sw, th / sh)
    upper = min((tw + 1) / sw, (th + 1) / sh)
    return lower < upper + 1e-12


def actual_visual_tokens(processor, image):
    batch = processor(images=image, return_tensors='np')
    grid = np.asarray(batch['image_grid_thw'])
    assert grid.shape == (1, 3), 'single-image actual processor grid'
    return int(grid.prod()) // int(processor.merge_size) ** 2


def without_timing(selection):
    value = copy.deepcopy(selection)
    value.pop('preprocessing_seconds', None)
    return value


def annotation_reviews(plan):
    reviews = {}
    resource_hashes = {}
    for path in sorted((BASE / 'oracle_reviews').glob('*.json')):
        document = json.loads(path.read_text())
        resource_hashes[str(path)] = sha(path)
        for entry in document['reviews']:
            sid = entry['sample_id']
            assert sid not in reviews, f'duplicate cross review {sid}'
            assert str(entry.get('status', '')).lower().startswith('pass'), f'blocked source review {sid}'
            assert entry.get('block', False) is False, f'source review block {sid}'
            reviewer = entry.get('reviewer', document.get('reviewer'))
            annotation_path = BASE / 'oracle_annotations' / (sid + '.json')
            annotation = json.loads(annotation_path.read_text())
            assert reviewer and reviewer != annotation['reviewer'], f'annotation self-review {sid}'
            assert entry['annotation_sha256'] == sha(annotation_path), f'cross-review stale annotation {sid}'
            reviews[sid] = dict(reviewer=reviewer, path=str(path), status=entry['status'],
                                annotation_sha256=entry['annotation_sha256'])
    assert set(reviews) == {case['sample_id'] for case in plan['cases']}, 'cross-review coverage must be all 32'
    return reviews, resource_hashes


def frozen_coverage(plan, require_freeze):
    path = BASE / 'freeze.json'
    if not path.exists():
        assert not require_freeze, 'freeze required'
        return dict(status='pending_final_freeze', source_files=0, resource_files=0)
    frozen = json.loads(path.read_text())
    assert frozen['plan_sha256'] == sha(BASE / 'plan.json'), 'frozen plan identity'
    def normalized(bindings):
        return {str((Path(name) if Path(name).is_absolute() else ROOT / name).resolve()): expected
                for name, expected in bindings.items()}
    sources, resources = normalized(frozen['sources']), normalized(frozen['resources'])
    must_sources = set(map(str, (ROOT / 'src/t035').glob('*.py')))
    must_sources |= {str(ROOT / name) for name in ('src/t032/runner.py', 'src/t021_revision/response.py')}
    assert must_sources <= sources.keys(), 'scientific source freeze coverage'
    must_resources = {str(BASE / name) for name in ('selection.json', 'prepared.json', 'input_fairness.json')}
    must_resources |= set(map(str, (BASE / 'oracle_annotations').glob('*.json')))
    must_resources |= set(map(str, (BASE / 'oracle_reviews').glob('*.json')))
    must_resources |= {str(ROOT / 'research/protocols/T035_reading_upper_bound.md')}
    assert must_resources <= resources.keys(), 'reviewed resource freeze coverage'
    for category in ('sources', 'resources'):
        for name, expected in frozen[category].items():
            path = Path(name)
            if not path.is_absolute():
                path = ROOT / path
            assert sha(path) == (expected['sha256'] if isinstance(expected, dict) else expected), f'frozen hash changed {path}'
    runner.load_plan(BASE / 'plan.json')
    grading_path = BASE / 'grading_freeze.json'
    assert grading_path.exists(), 'separate grading freeze missing'
    grading = json.loads(grading_path.read_text())
    assert grading['plan_sha256'] == frozen['plan_sha256'], 'grading plan identity'
    dependencies = ('src/t035/grade.py', 'src/t024/grade.py', 'src/t021/judge.py', 'evaluation/evaluate_responses.py')
    assert {str(ROOT / name) for name in dependencies} <= normalized(grading['sources']).keys(), 'grading shared dependency freeze coverage'
    for name, expected in grading['sources'].items():
        p = Path(name)
        p = p if p.is_absolute() else ROOT / p
        assert sha(p) == (expected['sha256'] if isinstance(expected, dict) else expected), f'grading hash changed {p}'
    return dict(status='pass', source_files=len(sources), resource_files=len(resources),
                freeze_sha256=sha(BASE / 'freeze.json'), grading_freeze_sha256=sha(grading_path))


def audit(require_freeze=False):
    began = time.monotonic()
    plan_path = BASE / 'plan.json'
    plan_hash = sha(plan_path)
    plan = json.loads(plan_path.read_text())
    assert plan['experiment'] == 'T035' and plan['arms'] == list(ARMS)
    assert len(plan['cases']) == len({c['sample_id'] for c in plan['cases']}) == 32
    assert len({c['pdf_sha256'] for c in plan['cases']}) == 32
    assert not (BASE / 'requests.jsonl').exists(), 'preflight must precede physical generation'
    assert not (BASE / 'judge_requests.jsonl').exists(), 'preflight must precede judging'
    config = plan['config']
    assert config['deadline_unix'] == 1793009549.0, 'fixed absolute one-day deadline'
    assert config['final_max_tokens'] == 8192 and config['generation_hard_cap'] == 128
    assert config['study_generation_hard_cap'] == 144 and config['judge_hard_cap'] == 160
    assert config['max_aux_text_chars'] == 24000 and config['gpu_limit_seconds'] == 14400
    assert config['native_thinking'] is False and config['temperature'] == .1 and config['top_p'] == .001
    assert str(inspect.signature(prepare.automatic_regions)) == '(question, pages, pdf_path, cache)'
    prepared = json.loads((BASE / 'prepared.json').read_text())
    by_id = {item['sample_id']: item['model_input'] for item in prepared['cases']}
    reviews, review_hashes = annotation_reviews(plan)
    processor = AutoImageProcessor.from_pretrained(str(prepare.MODEL), local_files_only=True)
    tokenizer = AutoTokenizer.from_pretrained(str(prepare.MODEL), local_files_only=True)
    original_count = 0
    unique_images = {}
    detail_count = 0
    canary_count = 0
    summaries = []
    for case in plan['cases']:
        sid = case['sample_id']
        public = by_id[sid]
        validate_case(case, config, verify_images=True)
        assert sha(case['pdf_path']) == case['pdf_sha256'], f'PDF identity {sid}'
        assert sha(case['region_cache_path']) == case['region_cache_sha256'], f'cache identity {sid}'
        original_specs = case['arm_inputs']['A']['images']
        assert [(s['page'], s['sha256']) for s in original_specs] == [(s['page'], s['sha256']) for s in public['images']], f'original order/bytes {sid}'
        original_payload = wire_json(public['source_request_wire'])
        source_pngs = []
        for message in original_payload['messages']:
            if isinstance(message.get('content'), list):
                for block in message['content']:
                    if block.get('type') == 'image_url':
                        url = block['image_url']['url']
                        assert url.startswith('data:image/'), 'original source image must be embedded'
                        source_pngs.append(base64.b64decode(url.split(',', 1)[1]))
        assert len(source_pngs) == len(original_specs), f'all historical QA images {sid}'
        assert [hashlib.sha256(data).hexdigest() for data in source_pngs] == [im['sha256'] for im in original_specs], f'actual historical QA bytes {sid}'
        original_count += len(original_specs)
        a, c = case['arm_inputs']['A']['images'], case['arm_inputs']['C']['images']
        assert [Path(im['path']).read_bytes() for im in a] == [Path(im['path']).read_bytes() for im in c], f'A/C exact PNGs {sid}'
        assert case['arm_inputs']['A']['text'] == case['arm_inputs']['B']['text'] == ''
        count = len(case['pages_for_qa'])
        b_over, d_over = [case['arm_inputs'][arm]['images'][:count] for arm in ('B', 'D')]
        assert [Path(im['path']).read_bytes() for im in b_over] == [Path(im['path']).read_bytes() for im in d_over], f'B/D exact overviews {sid}'
        for source, overview in zip(original_specs, b_over):
            with Image.open(source['path']) as opened:
                expected = opened.convert('RGB').resize((overview['width'], overview['height']), Image.Resampling.LANCZOS)
                assert uniform_floor_resize(opened.size, expected.size), f'overview no stretching {sid}'
            with Image.open(overview['path']) as actual:
                assert same_pixels(expected, actual.convert('RGB')), f'overview pixels {sid}'
        annotation_path = Path(case['oracle_annotation_path'])
        annotation = json.loads(annotation_path.read_text())
        assert sha(annotation_path) == case['oracle_annotation_sha256'] == reviews[sid]['annotation_sha256'], f'approved oracle binding {sid}'
        assert annotation['source_images_reviewed'] is True and annotation['no_answer_derivation'] is True
        assert 1 <= len(annotation['regions']) <= 4
        assert [im['bbox_normalized'] for im in case['arm_inputs']['B']['images'][count:]] == [r['bbox_normalized'] for r in annotation['regions']]
        for r in annotation['regions']:
            source = next(im for im in original_specs if im['page'] == r['page'])
            assert source['sha256'] == r['source_image_sha256'] == sha(r['source_image_path']), f'oracle original source {sid}'
        assert case['arm_inputs']['C']['text'] == prepare.local_text(annotation['regions'], 'transcription')
        cache = json.loads(Path(case['region_cache_path']).read_text())
        recomputed = prepare.automatic_regions(public['input']['question'], public['pages_for_qa'], public['pdf_path'], cache)
        assert without_timing(recomputed) == without_timing(case['automatic_selection']), f'fixed automatic source selector {sid}'
        mutated_public = copy.deepcopy(public)
        mutated_public.update(analysis_input={'answer': SENTINEL, 'evidence_pages': [98765]}, historical_score=SENTINEL,
                              evaluation_only={'answer': SENTINEL}, oracle_annotations=[{'transcription': SENTINEL}])
        mutated_cache = copy.deepcopy(cache)
        mutated_cache.update(answer=SENTINEL, historical_score=SENTINEL, oracle_annotations=SENTINEL, analysis_input=SENTINEL)
        canary_selection = prepare.automatic_regions(mutated_public['input']['question'], mutated_public['pages_for_qa'],
                                                      mutated_public['pdf_path'], mutated_cache)
        assert without_timing(recomputed) == without_timing(canary_selection), f'D private-canary selector invariance {sid}'
        assert case['arm_inputs']['D']['text'] == prepare.local_text(recomputed['regions'], 'native_text')
        assert [im['bbox_normalized'] for im in case['arm_inputs']['D']['images'][count:]] == [r['bbox_normalized'] for r in recomputed['regions']]
        private_mutation = copy.deepcopy(case)
        private_mutation.update(analysis_input={'answer': SENTINEL, 'question': SENTINEL, 'evidence_pages': [98765]},
                                historical_score=SENTINEL, evaluation_only={'answer': SENTINEL},
                                oracle_annotation_path=SENTINEL, oracle_annotation_sha256=SENTINEL,
                                automatic_selection={'regions': SENTINEL}, diagnostic_scope=SENTINEL, representation=SENTINEL)
        for arm in ARMS:
            original = encoded(runner.build_request(case, arm, config))
            assert original == encoded(runner.build_request(private_mutation, arm, config)), f'private request canary {sid}/{arm}'
            assert SENTINEL.encode() not in original
            request = runner.build_request(case, arm, config)
            assert request['max_tokens'] == 8192 and request['temperature'] == .1 and request['top_p'] == .001
            assert request['seed'] == case['seed'] and request['chat_template_kwargs'] == {'enable_thinking': False}
            canary_count += 1
        with fitz.open(case['pdf_path']) as pdf:
            for arm in ('B', 'D'):
                for spec in case['arm_inputs'][arm]['images'][count:]:
                    page = pdf[spec['page'] - 1]
                    assert page.rotation == 0
                    box = spec['bbox_normalized']
                    assert len(box) == 4 and all(0 <= v <= 1 for v in box) and box[0] < box[2] and box[1] < box[3]
                    clip = fitz.Rect(box[0] * page.rect.width, box[1] * page.rect.height,
                                     box[2] * page.rect.width, box[3] * page.rect.height)
                    assert list(clip) == spec['source_bbox_points'] and spec['rendered_dpi'] == 300
                    pix = page.get_pixmap(matrix=fitz.Matrix(300/72, 300/72), clip=clip,
                                         colorspace=fitz.csRGB, alpha=False)
                    assert [pix.width, pix.height] == spec['source_render_size'], f'detail render size {sid}/{arm}'
                    raw = Image.frombytes('RGB', (pix.width, pix.height), pix.samples)
                    assert uniform_floor_resize(raw.size, (spec['width'], spec['height'])), f'detail no stretching {sid}/{arm}'
                    expected = raw.resize((spec['width'], spec['height']), Image.Resampling.LANCZOS)
                    with Image.open(spec['path']) as actual:
                        assert same_pixels(expected, actual.convert('RGB')), f'actual source crop pixels {sid}/{arm}'
                    detail_count += 1
        arm_summaries = {}
        for arm in ARMS:
            spec = case['arm_inputs'][arm]
            total = 0
            for im in spec['images']:
                if im['sha256'] not in unique_images:
                    with Image.open(im['path']) as opened:
                        measured = actual_visual_tokens(processor, opened.convert('RGB'))
                    unique_images[im['sha256']] = measured
                assert unique_images[im['sha256']] == im['visual_tokens'], f'actual processor visual tokens {sid}/{arm}'
                total += unique_images[im['sha256']]
            assert total == spec['visual_tokens'] <= case['budget_tokens']
            assert len(spec['text']) <= 24000
            arm_summaries[arm] = dict(visual_tokens=total, aux_text_chars=len(spec['text']),
                                      aux_text_tokenizer_tokens=len(tokenizer.encode(spec['text'], add_special_tokens=False)),
                                      image_count=len(spec['images']))
        assert arm_summaries['A']['visual_tokens'] == case['budget_tokens']
        summaries.append(dict(sample_id=sid, common_visual_token_ceiling=case['budget_tokens'], arms=arm_summaries,
                              automatic_regions=len(recomputed['regions']), oracle_regions=len(annotation['regions'])))
    freeze = frozen_coverage(plan, require_freeze)
    assert sha(plan_path) == plan_hash, 'plan changed during CPU preflight; re-audit the final frozen plan'
    return dict(experiment='T035', status='PASS' if freeze['status'] == 'pass' else 'PRELIMINARY_PASS_FREEZE_PENDING',
                plan_sha256=plan_hash, reviewer='/root/t035_grade_analysis', audit_script_sha256=sha(Path(__file__)),
                audited_unix=time.time(), audit_seconds=time.monotonic()-began,
                counts=dict(cases=32, physical_pdfs=32, approved_cross_reviews=len(reviews),
                            original_QA_images_exact_historical_bytes=original_count,
                            detail_images_independently_rerendered=detail_count,
                            unique_images_actual_processor_checked=len(unique_images), private_payload_canaries=canary_count,
                            D_source_selector_canaries=32),
                checks=dict(source_review_32_pass=True, original_QA_bytes_and_page_order=True, AC_exact_bytes=True,
                            BD_overview_exact_bytes=True, no_stretch_source_rerender_exact_pixels=True,
                            actual_processor_visual_budget=True, common_aux_text_character_ceiling=True,
                            fixed_same_model_generation_budget=True, D_private_data_canary_invariant=True,
                            all_arm_private_request_canary_invariant=True, no_model_or_GPU_calls=True,
                            no_generation_or_score_results_read=True),
                freeze=freeze, source_review_files=review_hashes, cases=summaries,
                runtime_review=dict(single_attempt_unknown_stop=True, durable_exact_payload_replay=True,
                                    GPU_session_identity_and_cumulative_limit=True,
                                    service_absolute_deadline_stop=True, generation_dispatch_deadline_stop=True,
                                    judge_dispatch_deadline_and_bounded_timeout=True,
                                    SDK_retries=0, runtime_gpu_seconds_limit=14400),
                limitations=['Oracle evidence is privileged and agent-reviewed; all source and scope limitations remain in annotations.',
                             'Shared ceilings are enforced, while actual visual/text tokens vary and are reported separately.'])


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--require-freeze',action='store_true')
    args=p.parse_args()
    result=audit(args.require_freeze)
    target=BASE/'preflight_review.json'
    target.write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps({key:result[key] for key in ('status','plan_sha256','counts','audit_seconds','freeze')},indent=2))

if __name__=='__main__':
    main()
