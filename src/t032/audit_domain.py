"""Audit raw confirm allocation features against frozen readability bounds.

Reads only frozen input plans and the calibration descriptor. No predictions,
scores or API are used. Default output is stdout; --output creates a new path.
"""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import statistics

from .runner import OUT, digest, load_plan, sha


TOLERANCE = 1e-9


def feature_summary(rows, bounds):
    output = {}
    for name, (low, high) in bounds.items():
        values = [float(row['features'][name]) for row in rows]
        below = sum(value < float(low)-TOLERANCE for value in values)
        above = sum(value > float(high)+TOLERANCE for value in values)
        n = len(values)
        output[name] = dict(
            training_min=float(low), training_max=float(high), n=n,
            below_training_min=below, above_training_max=above,
            outside_count=below+above,
            outside_fraction=(below+above)/n if n else None,
            observed_min=min(values) if values else None,
            observed_max=max(values) if values else None,
            observed_mean=statistics.mean(values) if values else None,
            observed_median=statistics.median(values) if values else None)
    return output


def summarize_rows(rows, bounds):
    def outside(row):
        return any(float(row['features'][name]) < float(low)-TOLERANCE
                   or float(row['features'][name]) > float(high)+TOLERANCE
                   for name, (low, high) in bounds.items())
    outside_rows = sum(outside(row) for row in rows)
    return dict(
        complete_nontrivial_groups=len(rows),
        cases_with_complete_nontrivial_group=len({row['sample_id'] for row in rows}),
        groups_outside_at_least_one_feature=outside_rows,
        groups_outside_at_least_one_feature_fraction=outside_rows/len(rows) if rows else None,
        member_count_histogram=dict(sorted(Counter(
            str(int(row['features']['n_members'])) for row in rows).items(),
            key=lambda item: int(item[0]))),
        features=feature_summary(rows, bounds))


def audit(plan, plan_path, plan_hash):
    descriptor_path = Path(plan['config']['readability_model_path'])
    if sha(descriptor_path) != plan['config']['readability_model_sha256']:
        raise ValueError('Readability descriptor differs from the frozen plan')
    descriptor = json.loads(descriptor_path.read_text())
    if descriptor.get('kind') != 'bounded_calibrated_logistic':
        raise ValueError('This audit expects the frozen bounded calibration descriptor')
    bounds = descriptor['feature_bounds']
    by_arm = {}
    all_rows = []
    cases = [case for case in plan['cases'] if case['split'] == 'confirm']
    for arm in ('I', 'G', 'J'):
        rows = []
        for case in cases:
            visual = case['visuals'][arm]
            if digest(visual['readability_model']) != digest(descriptor):
                raise ValueError('Allocated and declared readability models differ')
            for group in visual['group_diagnostics']:
                if len(group['members']) <= 1 or group['features']['coverage'] != 1:
                    continue
                if not group['all_members_cropped']:
                    raise ValueError('Full feature coverage and crop membership differ')
                if float(group['features']['n_members']) != len(group['members']):
                    raise ValueError('Feature member count differs from dependency group')
                rows.append(dict(sample_id=case['sample_id'], arm=arm,
                                 group_id=group['id'], relation=group['relation'],
                                 features=group['features']))
        by_arm[arm] = summarize_rows(rows, bounds)
        all_rows.extend(rows)
    metadata = descriptor['base_model'].get('metadata', {})
    result = dict(
        experiment='T032', plan_path=str(plan_path.resolve()), plan_sha256=plan_hash,
        calibration_descriptor_path=str(descriptor_path.resolve()),
        calibration_descriptor_sha256=sha(descriptor_path),
        scope=('Raw confirm I/G/J group_diagnostics features for nontrivial '
               'groups with coverage exactly one; no QA predictions, '
               'responses or scores read; audit does not change parameters.'),
        row_unit='one allocated arm/case/group; the same dependency group may appear in multiple arms',
        confirm_cases=len(cases), comparison_tolerance=TOLERANCE,
        feature_bounds=bounds,
        calibration_n=metadata.get('n'),
        calibration_documents=metadata.get('documents'),
        calibration_constant_features=metadata.get('constant_features'),
        arms=by_arm,
        pooled_arm_group_rows=summarize_rows(all_rows, bounds),
        limitations=[
            'Clipping raw features to training bounds prevents numerical extrapolation; it does not establish calibration validity outside the observed domain.',
            'The calibration uses a few short native-PDF table transcription groups, while evaluated groups can contain larger headers, numeric regions, captions and prose.',
            'Training coverage and member count were constant; varying dependency counts were not empirically learned.',
            'Only complete nontrivial crop groups are included; incomplete groups, singletons and original-page A are outside this audit denominator.',
            'This input-domain audit is descriptive and was not used to tune the frozen method.'
        ], rows=all_rows)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan', type=Path, default=OUT/'plan.json')
    parser.add_argument('--output', type=Path,
                        help='Optional new output path; existing files are never overwritten')
    parser.add_argument('--compare-reference', type=Path,
                        help='Require all recomputed audit fields to equal this existing artifact')
    args = parser.parse_args()
    if args.output and args.output.exists():
        parser.error('--output must be a new nonexistent path')
    plan, plan_hash = load_plan(args.plan, verify_images=False)
    result = audit(plan, args.plan, plan_hash)
    if sha(args.plan) != plan_hash:
        raise ValueError('Frozen plan changed during the input audit')
    if args.compare_reference:
        reference = json.loads(args.compare_reference.read_text())
        reference.pop('reference_check', None)
        if digest(result) != digest(reference):
            raise ValueError('Recomputed audit differs from the reference artifact')
        result['reference_check'] = dict(path=str(args.compare_reference.resolve()),
                                         sha256=sha(args.compare_reference),
                                         key_fields_match=True)
    rendered = json.dumps(result, ensure_ascii=False, indent=2)+'\n'
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open('x', encoding='utf8') as handle:
            handle.write(rendered)
        print(json.dumps(dict(output=str(args.output.resolve()), sha256=sha(args.output),
                              reference_check=result.get('reference_check')),
                         ensure_ascii=False, indent=2))
    else:
        print(rendered, end='')


if __name__ == '__main__':
    main()
