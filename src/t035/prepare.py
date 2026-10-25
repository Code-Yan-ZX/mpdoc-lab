"""CPU-only fixed rendering and zero-model automatic evidence selection.

``prepare`` constructs reviewable inputs without freezing or generating model
answers. ``freeze`` pins the reviewed plan, scientific sources and resources.
"""
from __future__ import annotations

import argparse
from collections import Counter
import copy
import datetime as dt
import json
import math
from pathlib import Path
import re
import time

from .runner import ARMS, ART, OUT, ROOT, digest, encoded, save, sha, validate_case

MODEL = Path('/home/yzx/doct/artifacts/models/Qwen3.5-9B')
DEADLINE_UNIX = dt.datetime(2026, 10, 26, 10, 12, 29, tzinfo=dt.timezone.utc).timestamp()
STOPWORDS = frozenset('a an the of in on at to for from by with and or is are was were be been '
                     'what which who whom whose how many much does do did has have had there '
                     'this that these those it its they their as according based give me return '
                     'answer write format formatted list alphabetical order integer directly '
                     'following shown show figure table slide page document paper report'.split())


def query_terms(text):
    return [word.lower() for word in re.findall(r"[A-Za-z][A-Za-z0-9'_-]*|[0-9]+", text)
            if word.lower() not in STOPWORDS]


def box_iou(one, two):
    width = max(0., min(one[2], two[2]) - max(one[0], two[0]))
    height = max(0., min(one[3], two[3]) - max(one[1], two[1]))
    intersection = width * height
    union = ((one[2] - one[0]) * (one[3] - one[1]) +
             (two[2] - two[0]) * (two[3] - two[1]) - intersection)
    return intersection / union if union else 0.


def clipped_native_text(page, bbox):
    """Text comes from the source PDF, without OCR or a model-generated readout."""
    import fitz
    r = page.rect
    clip = fitz.Rect(bbox[0] * r.width, bbox[1] * r.height,
                     bbox[2] * r.width, bbox[3] * r.height)
    words = page.get_text('words', clip=clip, sort=True)
    lines, previous = [], None
    for word in words:
        identity = (word[5], word[6])
        if identity != previous:
            lines.append([])
        lines[-1].append(word[4])
        previous = identity
    return '\n'.join(' '.join(line) for line in lines)


def automatic_regions(question, pages, pdf_path, cache):
    """Pure source/query selector: no oracle region or evaluation argument exists.

    Candidate boxes are cache group/member unions with 2% page margins. Score is
    IDF-weighted query coverage + .25 TF-IDF cosine + a fixed visual-group prior.
    Same-page IoU above .85 is suppressed, with stable identities breaking ties.
    """
    import fitz
    began = time.monotonic()
    candidates = []
    members = {r['id']: r for r in cache.get('regions', [])}
    with fitz.open(pdf_path) as pdf:
        for group in cache.get('groups', []):
            pno = group.get('page')
            if pno not in pages:
                continue
            page = pdf[pno - 1]
            if page.rotation:
                raise ValueError('Rotated PDF page is outside the frozen rendering contract')
            boxes = [group['bbox']] if group.get('bbox') else []
            related = [members[rid] for rid in group.get('members', []) if rid in members]
            boxes += [r['bbox'] for r in related if r.get('page') == pno and r.get('bbox')]
            if not boxes:
                continue
            width, height = page.rect.width, page.rect.height
            bbox = [max(0., min(b[0] for b in boxes) / width - .02),
                    max(0., min(b[1] for b in boxes) / height - .02),
                    min(1., max(b[2] for b in boxes) / width + .02),
                    min(1., max(b[3] for b in boxes) / height + .02)]
            if bbox[0] >= bbox[2] or bbox[1] >= bbox[3]:
                continue
            native = clipped_native_text(page, bbox)
            # Cache text is used only for ranking, never as D transcription.
            ranking_text = native + '\n' + '\n'.join(str(r.get('text', '')) for r in related)
            visual = ('table' in group.get('relation', '') or 'figure' in group.get('relation', '') or
                      any(r.get('role') in ('table', 'figure') for r in related))
            candidates.append(dict(id=str(group['id']), page=pno, bbox_normalized=bbox,
                                   kind='automatic_group_union', native_text=native,
                                   tokens=query_terms(ranking_text), visual_group=visual,
                                   member_ids=group.get('members', [])))
    if not candidates:
        # This source-only fallback is fixed before seeing any model result.
        with fitz.open(pdf_path) as pdf:
            for pno in pages:
                bbox = [0., 0., 1., 1.]
                text = clipped_native_text(pdf[pno - 1], bbox)
                candidates.append(dict(id=f'page_{pno}_fallback', page=pno, bbox_normalized=bbox,
                                       kind='automatic_full_page_fallback', native_text=text,
                                       tokens=query_terms(text), visual_group=False, member_ids=[]))
    n = len(candidates)
    df = Counter(token for c in candidates for token in set(c['tokens']))
    idf = lambda token: math.log((n + 1) / (df[token] + 1)) + 1.
    qt = Counter(query_terms(question))
    qnorm = math.sqrt(sum((count * idf(token)) ** 2 for token, count in qt.items()))
    qweight = sum(idf(token) for token in qt)
    for candidate in candidates:
        terms = Counter(candidate.pop('tokens'))
        norm = math.sqrt(sum((count * idf(token)) ** 2 for token, count in terms.items()))
        dot = sum(qt[token] * terms[token] * idf(token) ** 2 for token in qt)
        cosine = dot / (qnorm * norm) if qnorm and norm else 0.
        coverage = sum(idf(token) for token in qt if token in terms) / qweight if qweight else 0.
        prior = .10 if candidate['visual_group'] else .0
        candidate.update(score=coverage + .25 * cosine + prior,
                         score_components=dict(idf_query_coverage=coverage, tfidf_cosine=cosine,
                                               fixed_visual_group_prior=prior))
    selected = []
    for candidate in sorted(candidates, key=lambda c: (-c['score'], c['page'], c['id'])):
        if any(c['page'] == candidate['page'] and
               box_iou(c['bbox_normalized'], candidate['bbox_normalized']) > .85 for c in selected):
            continue
        selected.append(candidate)
        if len(selected) == 4:
            break
    return dict(regions=selected, candidate_count=n, preprocessing_seconds=time.monotonic() - began,
                automatic_model_calls=0, algorithm='fixed_group_union_margin02_tfidf_coverage_cosine025_visualprior010_top4_iou085',
                algorithm_inputs=['question', 'original_qa_page_ids', 'source_pdf', 'source_layout_cache'])


def processor_tokens(processor, width, height):
    patches = int(processor.get_number_of_image_patches(height, width))
    merged = int(processor.merge_size) ** 2
    if patches % merged:
        raise ValueError('Fractional visual tokens')
    return patches // merged


def fit_to_budget(image, budget, processor):
    """Largest uniform downsample under measured processor cost; no stretching."""
    from PIL import Image
    if type(budget) is not int or budget < 64:
        raise ValueError('A source view requires at least the processor minimum 64 tokens')
    width, height = image.size
    if processor_tokens(processor, width, height) <= budget:
        return image.copy()
    low, high, best = 0., 1., None
    for _ in range(48):
        scale = (low + high) / 2
        size = max(1, int(width * scale)), max(1, int(height * scale))
        cost = processor_tokens(processor, *size)
        if cost <= budget:
            low, best = scale, size
        else:
            high = scale
    if best is None:
        raise ValueError('No aspect-preserving view fits its visual budget')
    return image.resize(best, Image.Resampling.LANCZOS)


def equal_crop_budgets(pool, count):
    if not 1 <= count <= 4 or pool < count * 64:
        raise ValueError('Insufficient remaining visual budget for the fixed detail views')
    return [pool // count + (i < pool % count) for i in range(count)]


def save_view(image, path, page, processor, **metadata):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    image.save(path, format='PNG')
    width, height = image.size
    return dict(path=str(path), sha256=sha(path), page=page, width=width, height=height,
                visual_tokens=processor_tokens(processor, width, height), **metadata)


def render_details(pdf_path, regions, budgets, directory, processor):
    from PIL import Image
    import fitz
    output = []
    with fitz.open(pdf_path) as pdf:
        for index, (region, budget) in enumerate(zip(regions, budgets)):
            page, bbox = pdf[region['page'] - 1], region['bbox_normalized']
            r = page.rect
            clip = fitz.Rect(bbox[0] * r.width, bbox[1] * r.height,
                             bbox[2] * r.width, bbox[3] * r.height)
            pix = page.get_pixmap(matrix=fitz.Matrix(300 / 72, 300 / 72), clip=clip,
                                  colorspace=fitz.csRGB, alpha=False)
            original = Image.frombytes('RGB', [pix.width, pix.height], pix.samples)
            resized = fit_to_budget(original, budget, processor)
            output.append(save_view(resized, Path(directory) / f'{index:02d}_page{region["page"]}.png',
                                    region['page'], processor, kind='detail', bbox_normalized=bbox,
                                    source_bbox_points=list(clip), rendered_dpi=300,
                                    source_render_size=[pix.width, pix.height], allocated_tokens=budget,
                                    source_region_id=region.get('id', str(index))))
    return output


def local_text(regions, field):
    chunks = []
    for region in regions:
        bbox = ', '.join(f'{x:.6f}' for x in region['bbox_normalized'])
        chunks.append(f'Physical PDF page {region["page"]}; rectangular page view ({bbox}).\n' + region[field])
    text = '\n\n'.join(chunks)
    if len(text) > 24000:
        raise ValueError(f'Local source text exceeds 24000 characters ({len(text)}); no silent truncation')
    return text


def default_config():
    return dict(endpoint='http://127.0.0.1:8035/v1', model='docmemo-model', model_path=str(MODEL),
                gpu_id=0, gpu_memory_utilization=.55, max_num_seqs=2, gpu_reserve_mib=4096,
                gpu_limit_seconds=14400, deadline_unix=DEADLINE_UNIX,
                final_max_tokens=8192, generation_hard_cap=128, study_generation_hard_cap=144,
                max_visual_tokens=65536, max_aux_text_chars=24000, max_images=128,
                authorized_judge_limit=128, judge_hard_cap=160,
                native_thinking=False, temperature=.1, top_p=.001, output_parser='t021_terminal_v2',
                judge=dict(model='gpt-6-luna', max_tokens=512, temperature=0, add_notanswerable=True),
                overview_original_token_fraction=.35, crop_dpi=300,
                token_estimator='AutoImageProcessor.get_number_of_image_patches/merge_size**2',
                image_processor_patch_size=16, image_processor_merge_size=2,
                image_processor_shortest_edge=65536)


def prepare(output=OUT, art=ART):
    from PIL import Image
    from transformers import AutoImageProcessor
    from .labels import case_labels
    output, art = Path(output).resolve(), Path(art).resolve()
    if (output / 'freeze.json').exists() or (output / 'requests.jsonl').exists():
        raise RuntimeError('Cannot reprepare frozen or generated inputs')
    processor = AutoImageProcessor.from_pretrained(str(MODEL), local_files_only=True)
    if (processor.patch_size != 16 or processor.merge_size != 2 or
            processor.size['shortest_edge'] != 65536):
        raise ValueError('Unexpected frozen model image processor')
    prepared_path = output / 'prepared.json'
    source = json.loads(prepared_path.read_text())
    if len(source['cases']) != 32:
        raise ValueError('T035 preparation requires the fixed 32 cases')
    config, cases, audit = default_config(), [], []
    for item in source['cases']:
        began = time.monotonic()
        public = item['model_input']
        sid = item['sample_id']
        if sha(public['pdf_path']) != public['pdf_sha256'] or sha(public['region_cache_path']) != public['region_cache_sha256']:
            raise ValueError('Frozen source PDF/cache changed')
        # Build D solely from the whitelisted public inputs before reading this
        # case's oracle annotation or copying any evaluation-only annotation.
        cache = json.loads(Path(public['region_cache_path']).read_text())
        auto = automatic_regions(public['input']['question'], public['pages_for_qa'], public['pdf_path'], cache)
        originals, overviews = [], []
        for index, original in enumerate(public['images']):
            if sha(original['path']) != original['sha256']:
                raise ValueError('Original QA pixels changed')
            with Image.open(original['path']) as im:
                rgb = im.convert('RGB')
                width, height = rgb.size
                tokens = processor_tokens(processor, width, height)
                originals.append(dict(original, visual_tokens=tokens, kind='original_page'))
                target = max(64, int(tokens * .35))
                overview = fit_to_budget(rgb, target, processor)
                overviews.append(save_view(overview, art / 'inputs' / sid / 'overview' / f'{index:02d}_page{original["page"]}.png',
                                           original['page'], processor, kind='overview',
                                           source_original_sha256=original['sha256'], allocated_tokens=target))
        budget = sum(im['visual_tokens'] for im in originals)
        overview_cost = sum(im['visual_tokens'] for im in overviews)
        pool = budget - overview_cost
        detail_d = render_details(public['pdf_path'], auto['regions'], equal_crop_budgets(pool, len(auto['regions'])),
                                  art / 'inputs' / sid / 'D', processor)
        text_d = local_text(auto['regions'], 'native_text')
        annotation_path = output / 'oracle_annotations' / (sid + '.json')
        annotation = json.loads(annotation_path.read_text())
        oracle = annotation['regions']
        if (annotation['sample_id'] != sid or annotation.get('source_images_reviewed') is not True or
                annotation.get('no_answer_derivation') is not True or not 1 <= len(oracle) <= 4):
            raise ValueError('Incomplete/foreign oracle annotation')
        by_page = {im['page']: im for im in originals}
        for region in oracle:
            original = by_page.get(region['page'])
            if original is None or original['sha256'] != region['source_image_sha256']:
                raise ValueError('Oracle source pixels differ from original QA input')
        detail_b = render_details(public['pdf_path'], oracle, equal_crop_budgets(pool, len(oracle)),
                                  art / 'inputs' / sid / 'B', processor)
        text_c = local_text(oracle, 'transcription')
        material = dict(A=dict(images=originals, text=''),
                        B=dict(images=overviews + detail_b, text=''),
                        C=dict(images=copy.deepcopy(originals), text=text_c),
                        D=dict(images=copy.deepcopy(overviews) + detail_d, text=text_d))
        for spec in material.values():
            spec['visual_tokens'] = sum(im['visual_tokens'] for im in spec['images'])
            spec['budget_residual'] = budget - spec['visual_tokens']
        # Private values are copied opaquely into evaluation-only plan fields;
        # neither selector nor request builder accepts these values as input.
        case = {k: copy.deepcopy(public[k]) for k in
                ('sample_id', 'dataset_index', 'input', 'pdf_path', 'pdf_sha256', 'pages_for_qa',
                 'document_summary', 'seed', 'group', 'region_cache_path', 'region_cache_sha256')}
        case.update(split='confirm', budget_tokens=budget, arm_inputs=material,
                    evaluation_only=copy.deepcopy(item['evaluation_only']),
                    analysis_input=copy.deepcopy(item['evaluation_only']['analysis_input']),
                    oracle_annotation_path=str(annotation_path), oracle_annotation_sha256=sha(annotation_path),
                    automatic_selection=auto)
        case.update(case_labels(sid, public['input']['question'], public['pages_for_qa']))
        validate_case(case, config)
        cases.append(case)
        case_audit = dict(sample_id=sid, source_pdf_sha256=public['pdf_sha256'], budget_tokens=budget,
                          overview_tokens=overview_cost, detail_pool_tokens=pool,
                          per_arm={arm: dict(actual_visual_tokens=spec['visual_tokens'],
                                              budget_residual=spec['budget_residual'],
                                              auxiliary_text_chars=len(spec['text']), images=spec['images'])
                                   for arm, spec in material.items()},
                          automatic_selection=auto, oracle_annotation_sha256=sha(annotation_path),
                          preprocessing_seconds=time.monotonic() - began, preprocessing_model_calls=0)
        audit.append(case_audit)
        save(art / 'inputs' / sid / 'manifest.json', case_audit)
        print(json.dumps(dict(sample_id=sid, visual_cap=budget,
                              tokens={a: material[a]['visual_tokens'] for a in ARMS}), ensure_ascii=False), flush=True)
    plan = dict(experiment='T035', version=1, arms=list(ARMS), config=config, cases=cases,
                prepared_sha256=sha(prepared_path), selection_sha256=source['selection_sha256'],
                registered_gates=dict(n=32, historical_wrong_n=16, historical_correct_n=16,
                                      min_intervention_rescues=4, min_rescue_pdf_clusters=3,
                                      max_historical_correct_losses=1, max_paired_control_losses=1,
                                      min_paired_net_exclusive=0),
                primary_contrast='B-A', secondary_contrasts=['C-A', 'D-A'],
                scope='Internal source-reading upper-bound study; fixed 16 historical errors and 16 historical correct cases; no training.')
    save(output / 'plan.json', plan)
    save(output / 'input_fairness.json', dict(experiment='T035', plan_sha256=sha(output / 'plan.json'),
                                            prepared_sha256=sha(prepared_path), cases=audit,
                                            same_per_case_visual_ceiling=True, same_actual_tokens_claimed=False,
                                            same_model_output_ceiling=8192, final_calls_per_arm=1,
                                            automatic_preprocessing_model_calls=0,
                                            processor_config_sha256=sha(MODEL / 'preprocessor_config.json')))
    return dict(prepared=32, plan_sha256=sha(output / 'plan.json'), automatic_freeze=False)


def freeze(output=OUT, protocol=None):
    from .runner import load_plan
    output = Path(output).resolve()
    if (output / 'freeze.json').exists() or (output / 'requests.jsonl').exists():
        raise RuntimeError('Refusing to replace a frozen/generated T035 plan')
    plan = json.loads((output / 'plan.json').read_text())
    ph = sha(output / 'plan.json')
    if json.loads((output / 'input_fairness.json').read_text())['plan_sha256'] != ph:
        raise ValueError('Input fairness report is bound to another plan')
    for case in plan['cases']:
        if sha(case['oracle_annotation_path']) != case['oracle_annotation_sha256']:
            raise ValueError('Oracle annotation changed after the B/C inputs were prepared')
    grading_sources = [ROOT / name for name in ('src/t035/grade.py', 'src/t024/grade.py',
                                               'src/t021/judge.py', 'src/t029/grade.py',
                                               'evaluation/evaluate_responses.py')]
    sources = list((ROOT / 'src/t035').glob('*.py')) + [ROOT / 'src/t032/runner.py', ROOT / 'src/t021_revision/response.py'] + grading_sources
    resources = [output / name for name in ('selection.json', 'prepared.json', 'input_fairness.json')]
    resources += list((output / 'oracle_annotations').glob('*.json'))
    resources += list((output / 'oracle_reviews').glob('*.json'))
    resources += list((output / 'render_reviews').glob('*.json'))
    resources += [path for path in (output / 'input_checks.json',) if path.exists()]
    resources += [path for path in (output / 'protected_scientific_assets.json', output / 'driver.json') if path.exists()]
    resources += list(output.glob('data_*interface_fix*'))
    driver_manifest = output / 'driver.json'
    if driver_manifest.exists():
        driver = json.loads(driver_manifest.read_text())
        for field in ('path', 'driver_path', 'script_path'):
            if isinstance(driver.get(field), str) and Path(driver[field]).is_file():
                resources.append(Path(driver[field]))
    resources += [MODEL / 'preprocessor_config.json', ROOT / 'research/baselines/sd_docmemo_summary_v1.json']
    if protocol:
        resources.append(Path(protocol))
    for case in plan['cases']:
        resources.extend([Path(case['pdf_path']), Path(case['region_cache_path'])])
    grading_freeze_path = output / 'grading_freeze.json'
    if grading_freeze_path.exists():
        raise RuntimeError('Refusing to replace a preexisting grading freeze')
    save(grading_freeze_path, dict(experiment='T035', plan_sha256=ph,
                                   sources={str(path): sha(path) for path in grading_sources}))
    resources.append(grading_freeze_path)
    spec = dict(experiment='T035', plan_sha256=ph, frozen_unix=time.time(),
                sources={str(path): sha(path) for path in sorted(set(sources))},
                resources={str(path): sha(path) for path in sorted(set(resources))})
    save(output / 'freeze.json', spec)
    try:
        load_plan(output / 'plan.json')
    except BaseException:
        (output / 'freeze.json').unlink()
        grading_freeze_path.unlink()
        raise
    return dict(frozen=True, plan_sha256=spec['plan_sha256'], source_files=len(spec['sources']),
                resource_files=len(spec['resources']))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('prepare', 'freeze'))
    parser.add_argument('--output', type=Path, default=OUT)
    parser.add_argument('--art', type=Path, default=ART)
    parser.add_argument('--protocol', type=Path)
    args = parser.parse_args()
    result = prepare(args.output, args.art) if args.action == 'prepare' else freeze(args.output, args.protocol)
    print(json.dumps(result, ensure_ascii=False))


if __name__ == '__main__':
    main()
