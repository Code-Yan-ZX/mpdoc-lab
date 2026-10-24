"""Recompute T032 CPU budget probes and frozen-input intervention summaries.

This helper reads only the plan, candidates, model calibration parameters and
input images. It never reads QA results or judgments and never calls an API.
No file is written unless --output names a new, nonexistent path.
"""
from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path

from .runner import OUT, ARMS, build_request, digest, load_plan, sha


GROUP_DEFINITION = (
    'All dependency members are explicitly supplied as high-resolution region '
    'crops; overviews are excluded. A uses original full pages, so '
    'crop-completeness is not applicable, rather than zero evidence coverage.'
)
G_DPI_DEFINITION = (
    'One shared target content DPI per case; each content dimension rounds to '
    'the nearest whole pixel, then centered white padding satisfies the '
    '32-pixel grid and 64-token minimum. Actual content DPI and rounding '
    'deviation are reported.'
)


def budget_probe(plan, plan_path, caps=(8192, 4096, 2048), min_different=4):
    """Allocate I/J on the fixed eight development cases; no image rendering."""
    from transformers import AutoImageProcessor
    from .prepare import MODEL, image_cost
    from .readability import get_readability_model
    from .regions import allocate_visuals

    model_path = Path(plan['config']['readability_model_path'])
    model = get_readability_model(model_path)
    processor = AutoImageProcessor.from_pretrained(str(MODEL), local_files_only=True)
    dev = [c for c in plan['cases'] if c['split'] == 'dev']
    if len(dev) != 8:
        raise ValueError('The registered technical probe requires the fixed eight dev cases')
    dev_cohort = plan_path.parent / 'dev_cohort.jsonl'
    report = dict(
        selection_rule=(
            f'highest cap among {",".join(map(str, caps))} with >={min_different}/8 '
            'fixed dev I/J physically different plans, all nonempty and within '
            'budget; no QA scores inspected'),
        model_path=str(model_path), model_sha256=sha(model_path),
        dev_cohort_sha256=sha(dev_cohort), arms=['I', 'J'], caps=[])
    candidates = {c['sample_id']: json.loads(Path(c['candidate_path']).read_text())
                  for c in dev}
    original_costs = {}
    for case in dev:
        images = case['visuals']['A']['images']
        if len(images) != len(case['pages_for_qa']):
            raise ValueError('Original image/page count differs')
        cost = sum(image_cost(processor, image['path'])['actual_visual_tokens']
                   for image in images)
        if cost != case['visuals']['A']['actual_visual_tokens']:
            raise ValueError('Recomputed A visual cost differs from frozen plan')
        original_costs[case['sample_id']] = cost
    for cap in caps:
        items = []
        for case in dev:
            sid = case['sample_id']
            original = original_costs[sid]
            budget = min(cap, original)
            plans = {arm: allocate_visuals(
                candidates[sid], arm, budget, thumbnail_tokens=196,
                readability_model=model) for arm in ('I', 'J')}
            signatures = {arm: digest([
                (i['kind'], i['page'], i.get('region_id'), i['bbox'],
                 i['width'], i['height'], i.get('content_width'),
                 i.get('content_height')) for i in allocation['images']])
                for arm, allocation in plans.items()}
            if not all(p['n_crops'] > 0 and p['estimated_visual_tokens'] <= budget
                       for p in plans.values()):
                raise ValueError('Probe produced an empty or overspent allocation')
            completed = {arm: sorted(
                g['id'] for g in allocation['group_diagnostics']
                if len(g['members']) > 1 and g['all_members_cropped'])
                for arm, allocation in plans.items()}
            items.append(dict(
                sample_id=sid, A_original_visual_tokens=original, budget=budget,
                different_plans=signatures['I'] != signatures['J'],
                signatures=signatures,
                tokens={a: p['estimated_visual_tokens'] for a, p in plans.items()},
                n_crops={a: p['n_crops'] for a, p in plans.items()},
                complete_nontrivial_groups={a: len(v) for a, v in completed.items()},
                nontrivial_group_completion_differs=completed['I'] != completed['J'],
                all_nonempty_in_budget=True))
        report['caps'].append(dict(
            cap=cap, different_cases=sum(i['different_plans'] for i in items),
            n=len(items), mean_budget=float(statistics.mean(i['budget'] for i in items)),
            nontrivial_group_completion_changed_cases=sum(
                i['nontrivial_group_completion_differs'] for i in items),
            mean_actual_tokens={a: float(statistics.mean(i['tokens'][a] for i in items))
                                for a in ('I', 'J')}, cases=items))
    eligible = [r['cap'] for r in report['caps']
                if r['different_cases'] >= min_different]
    report['selected_cap'] = max(eligible) if eligible else None
    return report


def _case_summary(case, config):
    visuals = case['visuals']
    selected = case['pages_for_qa']
    payload_hashes = {a: digest(build_request(case, a, config)) for a in ARMS}
    candidates = json.loads(Path(case['candidate_path']).read_text())
    regions = {r['id']: r for r in candidates['regions']}
    cross_ids = {g['id'] for g in candidates['groups']
                 if len({regions[r]['page'] for r in g['members']}) > 1}
    nontrivial_ids = {g['id'] for g in candidates['groups'] if len(g['members']) > 1}
    arms = {}
    for arm in ARMS:
        visual = visuals[arm]
        images = visual['images']
        crops = [i for i in images if i.get('kind') == 'crop']
        overviews = [i['page'] for i in images if i.get('kind') in
                     ('overview', 'thumbnail', 'original_page')]
        complete = {g['id'] for g in visual.get('group_diagnostics', [])
                    if g['all_members_cropped']}
        tokens = sum(i['actual_visual_tokens'] for i in images)
        source_ok = all(i['page'] in selected for i in images) and overviews == selected
        budget_ok = arm == 'A' or tokens <= case['budget_tokens']
        if tokens != visual['actual_visual_tokens'] or not source_ok or not budget_ok:
            raise ValueError(f'Input page/cost contract differs: {case["sample_id"]}/{arm}')
        arms[arm] = dict(
            actual_visual_tokens=tokens, images=len(images), crops=len(crops),
            source_pages_consistent=source_ok, budget_violation=not budget_ok,
            complete_nontrivial_groups=len(complete & nontrivial_ids) if arm != 'A' else None,
            complete_cross_page_groups=len(complete & cross_ids) if arm != 'A' else None,
            complete_nontrivial_ids=sorted(complete & nontrivial_ids) if arm != 'A' else None,
            complete_cross_page_ids=sorted(complete & cross_ids) if arm != 'A' else None,
            unused_budget_tokens=case['budget_tokens'] - tokens if arm != 'A' else None)
        if arm == 'G':
            max_dpi_error = 0.
            max_formula_error = 0.
            padded = 0
            for image in crops:
                bb = image['source_bbox']
                width, height = image['content_width'], image['content_height']
                expected = min(width/(bb[2]-bb[0]), height/(bb[3]-bb[1]))*72
                formula_error = abs(expected-image['dpi'])
                max_formula_error = max(max_formula_error, formula_error)
                max_dpi_error = max(max_dpi_error, abs(image['dpi']-image['target_dpi']))
                box = image['content_box_pixels']
                centered = (box[0] == (image['width']-width)//2
                            and box[1] == (image['height']-height)//2
                            and box[2]-box[0] == width and box[3]-box[1] == height)
                if (image['target_dpi'] != visual['uniform_target_dpi']
                    or image['padding'] != 'centered_white_processor_minimum'
                    or not centered or formula_error > .00051):
                    raise ValueError('Uniform-DPI content/padding contract differs')
                padded += int(width < image['width'] or height < image['height'])
            arms[arm].update(
                uniform_target_dpi=visual['uniform_target_dpi'],
                uniform_content_dpi_verified=True, padded_crops=padded,
                max_content_dpi_rounding_error=max_dpi_error,
                max_content_dpi_formula_error=max_formula_error)
    models = {digest(visuals[a]['readability_model']) for a in ('I', 'G', 'J')}
    if len(models) != 1:
        raise ValueError('I/G/J do not share the same readability model')
    return dict(
        sample_id=case['sample_id'], split=case['split'], selected_pages=selected,
        budget_tokens=case['budget_tokens'], payload_sha256=payload_hashes,
        I_J_payload_identical=payload_hashes['I'] == payload_hashes['J'],
        G_J_payload_identical=payload_hashes['G'] == payload_hashes['J'],
        same_readability_model=True,
        readability_model_kind=visuals['J']['readability_model']['kind'],
        available_nontrivial_groups=len(nontrivial_ids),
        available_cross_page_groups=len(cross_ids),
        I_J_nontrivial_completion_differs=arms['I']['complete_nontrivial_ids'] != arms['J']['complete_nontrivial_ids'],
        G_J_nontrivial_completion_differs=arms['G']['complete_nontrivial_ids'] != arms['J']['complete_nontrivial_ids'],
        arms=arms)


def input_summary(plan, plan_path, plan_hash):
    cases = [_case_summary(c, plan['config']) for c in plan['cases']]
    summary = dict(
        experiment='T032', plan_path=str(plan_path.resolve()), plan_sha256=plan_hash,
        budget_cap=plan['config']['image_token_budget'],
        scope=('Read-only input and intervention exposure summary; no QA '
               'predictions, response files or judge scores read; not used for parameter selection'),
        same_model_all_cases=True, all_source_pages_consistent=True,
        allocation_budget_violations=0, cases=cases, splits={},
        group_completeness_definition=GROUP_DEFINITION,
        budget_scope='The per-case visual cap applies to I/G/J; A is the original full-page reference.',
        G_dpi_definition=G_DPI_DEFINITION)
    for split in ('dev', 'confirm'):
        rows = [r for r in cases if r['split'] == split]
        if not rows:
            continue
        stats = dict(
            n=len(rows), I_J_identical_payloads=sum(r['I_J_payload_identical'] for r in rows),
            I_J_different_payloads=sum(not r['I_J_payload_identical'] for r in rows),
            G_J_identical_payloads=sum(r['G_J_payload_identical'] for r in rows),
            G_J_different_payloads=sum(not r['G_J_payload_identical'] for r in rows),
            I_J_nontrivial_completion_changed_cases=sum(r['I_J_nontrivial_completion_differs'] for r in rows),
            G_J_nontrivial_completion_changed_cases=sum(r['G_J_nontrivial_completion_differs'] for r in rows),
            available_nontrivial_groups=sum(r['available_nontrivial_groups'] for r in rows),
            available_cross_page_groups=sum(r['available_cross_page_groups'] for r in rows),
            mean_budget_tokens=statistics.mean(r['budget_tokens'] for r in rows), arms={})
        for arm in ARMS:
            arms = [r['arms'][arm] for r in rows]
            arm_stats = {}
            for key in ('actual_visual_tokens', 'images', 'crops',
                        'complete_nontrivial_groups', 'complete_cross_page_groups'):
                values = [r[key] for r in arms]
                applicable = all(v is not None for v in values)
                arm_stats['sum_'+key] = sum(values) if applicable else None
                arm_stats['mean_'+key] = statistics.mean(values) if applicable else None
            arm_stats['cases_with_complete_nontrivial_group'] = (
                sum(r['complete_nontrivial_groups'] > 0 for r in arms) if arm != 'A' else None)
            arm_stats['budget_violations'] = sum(r['budget_violation'] for r in arms)
            stats['arms'][arm] = arm_stats
        stats.update(
            G_uniform_content_dpi_verified_all=all(r['arms']['G']['uniform_content_dpi_verified'] for r in rows),
            G_max_content_dpi_rounding_error=max(r['arms']['G']['max_content_dpi_rounding_error'] for r in rows),
            mean_J_minus_I_visual_tokens=statistics.mean(
                r['arms']['J']['actual_visual_tokens']-r['arms']['I']['actual_visual_tokens'] for r in rows),
            mean_J_minus_G_visual_tokens=statistics.mean(
                r['arms']['J']['actual_visual_tokens']-r['arms']['G']['actual_visual_tokens'] for r in rows))
        summary['splits'][split] = stats
    return summary


def compare_reference(mode, result, reference):
    if mode == 'budget-probe':
        keys = ('model_sha256', 'dev_cohort_sha256', 'arms', 'selected_cap', 'caps')
        left, right = ({k: source[k] for k in keys} for source in (result, reference))
    else:
        keys = ('plan_sha256', 'budget_cap', 'same_model_all_cases',
                'all_source_pages_consistent', 'allocation_budget_violations',
                'cases', 'splits')
        left, right = ({k: source[k] for k in keys} for source in (result, reference))
    if digest(left) != digest(right):
        raise ValueError('Recomputed key fields differ from the reference artifact')
    return dict(key_fields_match=True, recomputed_key_fields_sha256=digest(left))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('budget-probe', 'summary'))
    parser.add_argument('--plan', type=Path, default=OUT/'plan.json')
    parser.add_argument('--output', type=Path, help='Optional new output path; existing paths are never overwritten')
    parser.add_argument('--compare-reference', type=Path,
                        help='Require all numeric/case/signature key fields to equal this existing artifact')
    args = parser.parse_args()
    if args.output and args.output.exists():
        parser.error('--output must be a new path; this helper never overwrites an existing file')
    plan, plan_hash = load_plan(args.plan, verify_images=False)
    result = (budget_probe(plan, args.plan) if args.mode == 'budget-probe'
              else input_summary(plan, args.plan, plan_hash))
    if sha(args.plan) != plan_hash:
        raise ValueError('Frozen plan changed during inspection')
    if args.compare_reference:
        reference = json.loads(args.compare_reference.read_text())
        result['reference_check'] = dict(
            path=str(args.compare_reference.resolve()), sha256=sha(args.compare_reference),
            **compare_reference(args.mode, result, reference))
    rendered = json.dumps(result, ensure_ascii=False, indent=2)+'\n'
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        # Exclusive creation protects frozen plans, historical outputs and
        # concurrent writers even if the path appears after the early check.
        with args.output.open('x', encoding='utf8') as handle:
            handle.write(rendered)
        print(json.dumps(dict(output=str(args.output.resolve()), sha256=sha(args.output),
                              reference_check=result.get('reference_check')), indent=2))
    else:
        print(rendered, end='')


if __name__ == '__main__':
    main()
