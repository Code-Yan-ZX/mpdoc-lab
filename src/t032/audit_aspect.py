"""Read-only content aspect-ratio audit of frozen confirm region images.

Uses source PDF boxes and actual content boxes, excluding G's white canvas
padding. No QA predictions, scores, image generation or API are used.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import statistics

from .runner import OUT, digest, load_plan, sha


def summarize(rows):
    n = len(rows)
    above10 = [r for r in rows if r['abs_log_aspect_ratio'] > math.log(1.1)]
    above25 = [r for r in rows if r['abs_log_aspect_ratio'] > math.log(1.25)]
    return dict(
        n_crops=n,
        above_10_percent_count=len(above10),
        above_10_percent_fraction=len(above10)/n if n else None,
        above_25_percent_count=len(above25),
        above_25_percent_fraction=len(above25)/n if n else None,
        cases_above_10_percent=len({r['sample_id'] for r in above10}),
        cases_above_25_percent=len({r['sample_id'] for r in above25}),
        median_symmetric_distortion_factor=statistics.median(
            r['symmetric_distortion_factor'] for r in rows) if rows else None,
        max_symmetric_distortion_factor=max(
            r['symmetric_distortion_factor'] for r in rows) if rows else None)


def audit(plan, plan_path, plan_hash):
    cases = [case for case in plan['cases'] if case['split'] == 'confirm']
    report = dict(
        experiment='T032', plan_path=str(plan_path.resolve()), plan_sha256=plan_hash,
        confirm_cases=len(cases),
        scope=('Frozen confirm input geometry only; no QA predictions, '
               'responses or judge scores read; no parameters changed.'),
        definition={
            'ratio': '(content_width/content_height)/(source_bbox_width/source_bbox_height)',
            'symmetric_distortion_factor': 'max(ratio, 1/ratio)',
            'above_10_percent': 'abs(log(ratio)) > log(1.1)',
            'above_25_percent': 'abs(log(ratio)) > log(1.25)',
            'content_size': 'content_box_pixels dimensions; excludes white canvas padding',
            'source_size': 'source_bbox dimensions in original PDF points',
            'crop_denominator': 'All kind=crop images; page overviews and original-page A are excluded.'},
        arms={},
        attribution_limits=([
            'I/G/J fit content proportionally within charged canvases; remaining aspect error is from whole-pixel rounding.',
            'G/J still use different allocation and search strategies; this geometry check does not isolate those effects.',
            'Version 3 repairs the version 2 rendering defect before correctness grading, retaining prior requests and costs separately.',
            'This audit measures input geometry, not QA correctness or readability calibration.'
        ] if plan.get('version', 1) >= 3 else [
            'G preserves content aspect ratio apart from integer-pixel rounding; I/J directly resize source crops into quantized image grids.',
            'G-J therefore changes both allocation and aspect preservation; its performance difference cannot isolate joint-readability optimization.',
            'I/J share the direct-resize implementation, but their choices can yield different amounts of geometric distortion.',
            'This descriptive audit does not establish that distortion caused any particular QA success or failure and was not used for tuning or rerunning.'
        ]))
    for arm in ('I', 'G', 'J'):
        rows = []
        for case in cases:
            for image in case['visuals'][arm]['images']:
                if image.get('kind') != 'crop':
                    continue
                box = image['source_bbox']
                sw, sh = box[2]-box[0], box[3]-box[1]
                content = image.get('content_box_pixels',
                                    [0, 0, image['width'], image['height']])
                cw, ch = content[2]-content[0], content[3]-content[1]
                if min(sw, sh, cw, ch) <= 0:
                    raise ValueError('Invalid source/content dimensions')
                ratio = (cw/ch)/(sw/sh)
                rows.append(dict(
                    sample_id=case['sample_id'], page=image['page'],
                    region_id=image['region_id'], role=image['role'],
                    source_bbox=box, source_size=[sw, sh], content_size=[cw, ch],
                    canvas_size=[image['width'], image['height']],
                    aspect_ratio_ratio=ratio, abs_log_aspect_ratio=abs(math.log(ratio)),
                    symmetric_distortion_factor=max(ratio, 1/ratio)))
        stats = summarize(rows)
        stats['by_role'] = {role: summarize([r for r in rows if r['role'] == role])
                            for role in sorted({r['role'] for r in rows})}
        stats['by_case'] = {case['sample_id']: summarize(
            [r for r in rows if r['sample_id'] == case['sample_id']]) for case in cases}
        stats['largest_distortions'] = sorted(
            rows, key=lambda r: (-r['symmetric_distortion_factor'],
                                 r['sample_id'], r['region_id']))[:10]
        stats['reported_mmlb_0027_figure_example'] = [
            r for r in rows if r['sample_id'] == 'mmlb-0027'
            and r['page'] == 7 and r['role'] == 'figure']
        report['arms'][arm] = stats
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan', type=Path, default=OUT/'plan.json')
    parser.add_argument('--output', type=Path,
                        help='Optional new output path; existing files are never overwritten')
    parser.add_argument('--compare-reference', type=Path)
    args = parser.parse_args()
    if args.output and args.output.exists():
        parser.error('--output must be a new nonexistent path')
    plan, plan_hash = load_plan(args.plan, verify_images=False)
    report = audit(plan, args.plan, plan_hash)
    if sha(args.plan) != plan_hash:
        raise ValueError('Frozen plan changed during inspection')
    if args.compare_reference:
        previous = json.loads(args.compare_reference.read_text())
        previous.pop('reference_check', None)
        if digest(report) != digest(previous):
            raise ValueError('Recomputed geometry audit differs from the reference')
        report['reference_check'] = dict(
            path=str(args.compare_reference.resolve()),
            sha256=sha(args.compare_reference), key_fields_match=True)
    rendered = json.dumps(report, ensure_ascii=False, indent=2)+'\n'
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open('x', encoding='utf8') as handle:
            handle.write(rendered)
        print(json.dumps(dict(output=str(args.output.resolve()), sha256=sha(args.output),
                              reference_check=report.get('reference_check')), indent=2))
    else:
        print(rendered, end='')


if __name__ == '__main__':
    main()
