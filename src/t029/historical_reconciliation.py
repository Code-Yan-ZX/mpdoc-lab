"""Post-completion, descriptive reconciliation of old and new T029 endpoints.

This CPU-only analysis was added DURING the full run. It is not a preregistered
hypothesis test, confidence interval, or allocation of causal credit. It reads
only completed official metrics/CSV exports after independent statistics pass.
Old-minus-new endpoint residuals may include execution, seed/scheduling, answer
extraction contracts, output changes, and judgment provenance. They are neither
pure random noise nor identified effects of individual method modules.

No generation, judging, label changes, new hypothesis tests, or proportional
attribution.
"""
from __future__ import annotations

import argparse
from collections import Counter
import csv
from datetime import datetime, timezone
from decimal import Decimal, InvalidOperation
import hashlib
import io
import json
from pathlib import Path
import sys
import uuid

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'research/results/T029_r2'
N = 1091
JOBS = 31831
METHODS = {'sd': 's0c0p0', 'sdp': 's1c1p1', 'docmemo': 'docmemo_native'}
OLD = {'sd': 628, 'sdp': 664, 'docmemo': 644}
WORK = 's1c1p0'
CAP = 'pair:cap_given_local'
SD_TERMS = ['SCP:anchor:S', 'SCP:anchor:C', 'SCP:anchor:SC']
P_TERMS = ['SCP:anchor:P', 'SCP:anchor:SP', 'SCP:anchor:CP', 'SCP:anchor:SCP']
DIRECTIONS = ('win', 'loss', 'tie')
INPUTS = ('metrics.json', 'independent_statistics.json',
          'old_new_endpoint_agreement.csv', 'per_case_contributions.csv')


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha_bytes(data):
    return hashlib.sha256(data).hexdigest()


def integer(value, label):
    require(not isinstance(value, bool), 'Boolean in numeric field: ' + label)
    try:
        number = Decimal(str(value))
    except (InvalidOperation, ValueError):
        raise ValueError('Invalid integer: ' + label) from None
    require(number.is_finite() and number == number.to_integral_value(),
            'Non-integer in field: ' + label)
    return int(number)


def binary(value, label):
    number = integer(value, label)
    require(number in (0, 1), 'Non-binary score: ' + label)
    return number


def csv_rows(data, label):
    require(bool(data) and data.endswith(b'\n'), 'Incomplete CSV export: ' + label)
    reader = csv.DictReader(io.StringIO(data.decode('utf-8'), newline=''))
    fields = reader.fieldnames or []
    require(len(fields) == len(set(fields)), 'Duplicate CSV header: ' + label)
    rows = list(reader)
    require(all(None not in row and None not in row.values() for row in rows),
            'Malformed CSV row: ' + label)
    return fields, rows


def direction(value):
    return 'win' if value > 0 else 'loss' if value < 0 else 'tie'


def completion_gate(metrics, stats, metrics_hash):
    require(metrics.get('cases') == N and len(metrics.get('arms', [])) == 29
            and len(set(metrics['arms'])) == 29,
            'Requires the complete frozen 1091-case, 29-arm experiment')
    require(all(metrics.get(k) == JOBS for k in
                ('expected_jobs', 'generated_jobs', 'scored_jobs', 'resolved_scores')),
            'Refusing incomplete or unresolved experiment metrics')
    require(metrics.get('expected_primary_jobs') == N * 29,
            'Unexpected primary job count')
    require(stats.get('passed') is True and not stats.get('errors')
            and stats.get('new_API_calls') == 0,
            'Independent final statistics must pass before reconciliation')
    require(stats.get('metrics_sha256') == metrics_hash
            and stats.get('plan_sha256') == metrics.get('plan_sha256')
            and stats.get('judgments_sha256') == metrics.get('bindings', {}).get('scores_sha256'),
            'Independent statistics are not bound to these final metrics/scores')
    view = metrics['views']['full1091']
    require(view['expected_n'] == N and len(view['case_ids']) == N
            and len(set(view['case_ids'])) == N, 'Invalid full1091 case identities')
    require(all(effect.get('complete') is True and effect.get('known_cases') == N
                for effect in view['effects'].values()), 'Incomplete full1091 contrast')
    require(metrics['historical_fixed'].get('fixed_results_preserved') is True
            and metrics['historical_fixed']['correct_counts'] == OLD,
            'Historical fixed 628/664/644 scores differ')
    for cost in metrics['costs'].values():
        require(not cost['unknown_request_ids'] and not cost['orphan_end_ids']
                and cost['physical_requests'] == cost['settled_requests'],
                'Unsettled physical ledger cannot be reconciled as complete')


def read_exports(blobs, metrics, stats):
    ids = metrics['views']['full1091']['case_ids']
    effects = metrics['views']['full1091']['effects']
    arms = metrics['arms']
    fields, rows = csv_rows(blobs['per_case_contributions.csv'], 'per_case_contributions')
    require([row['sample_id'] for row in rows] == ids,
            'Per-case export must contain all1091 identities in frozen order')
    terms = [name for name in effects if name.startswith('pair:') or ':anchor:' in name]
    require(set(['score:' + arm for arm in arms] + terms).issubset(fields),
            'Missing official per-case scores or contrast columns')
    values, contributions = {}, {}
    for row in rows:
        sid = row['sample_id']
        values[sid] = {arm: binary(row['score:' + arm], sid + '/' + arm) for arm in arms}
        contributions[sid] = {}
        for name in terms:
            observed = integer(row[name], sid + '/' + name)
            expected = sum(Decimal(str(weight)) * values[sid][arm]
                           for arm, weight in effects[name]['coefficients'].items())
            require(Decimal(observed) == expected, 'Per-case coefficient mismatch: ' + sid + '/' + name)
            contributions[sid][name] = observed
    for arm in arms:
        require(sum(values[sid][arm] for sid in ids)
                == integer(effects['accuracy:' + arm]['raw_net'], arm),
                'Per-case accuracy differs from official metrics: ' + arm)
    for name in terms:
        require(sum(contributions[sid][name] for sid in ids)
                == integer(effects[name]['raw_net'], name),
                'Per-case contrast differs from official metrics: ' + name)

    fields, rows = csv_rows(blobs['old_new_endpoint_agreement.csv'], 'old_new_endpoint_agreement')
    required = {'sample_id', 'historical_method', 'current_arm', 'old_score', 'new_score',
                'old_execution_status', 'new_execution_status', 'exact_final_text_equal',
                'old_text_sha256', 'new_text_sha256', 'new_judgment_source'}
    require(required.issubset(fields) and len(rows) == N * 3, 'Incomplete endpoint export')
    endpoints = {method: {} for method in METHODS}
    for raw in rows:
        row = dict(raw)
        method, sid = row['historical_method'], row['sample_id']
        require(method in METHODS and row['current_arm'] == METHODS[method], 'Endpoint method/arm mismatch')
        require(sid in values and sid not in endpoints[method], 'Unknown/duplicate endpoint identity')
        for key in ('old_score', 'new_score'):
            row[key] = binary(row[key], sid + '/' + method + '/' + key)
        require(row['new_score'] == values[sid][METHODS[method]], 'Endpoint score differs from per-case export')
        require(row['exact_final_text_equal'] in ('True', 'False'), 'Invalid exact-text flag')
        row['exact_final_text_equal'] = row['exact_final_text_equal'] == 'True'
        for key in ('old_text_sha256', 'new_text_sha256'):
            digest = row[key]
            require(len(digest) == 64 and all(c in '0123456789abcdef' for c in digest), 'Invalid text hash')
        require(row['exact_final_text_equal'] == (row['old_text_sha256'] == row['new_text_sha256']),
                'Exact-text flag/hash mismatch')
        for prefix in ('old', 'new'):
            require(row[prefix + '_execution_status'] in ('success', 'failed'), 'Unknown execution status')
            require(row[prefix + '_execution_status'] != 'failed' or row[prefix + '_score'] == 0,
                    'Failed execution has nonzero score')
        require(bool(row['new_judgment_source']), 'Missing new judgment source')
        endpoints[method][sid] = row
    for method, arm in METHODS.items():
        require(set(endpoints[method]) == set(ids), 'Incomplete endpoint case identities')
        agreement = metrics['old_new_agreement'][arm]
        changed = [sid for sid in ids if endpoints[method][sid]['old_score'] != values[sid][arm]]
        require(agreement['historical_method'] == method and agreement['known_n'] == N
                and agreement['correctness_changed_ids'] == changed
                and agreement['historical_correct'] == sum(endpoints[method][sid]['old_score'] for sid in ids)
                and agreement['new_correct'] == sum(values[sid][arm] for sid in ids),
                'Endpoint export differs from official old/new agreement: ' + method)
        text = stats['old_new_exact_text_agreement'][arm]
        expected = {
            'same_text_ids': [s for s in ids if endpoints[method][s]['exact_final_text_equal']],
            'changed_text_ids': [s for s in ids if not endpoints[method][s]['exact_final_text_equal']],
            'same_text_changed_score_ids': [s for s in changed if endpoints[method][s]['exact_final_text_equal']],
            'same_text_same_execution_changed_score_ids': [s for s in changed
                if endpoints[method][s]['exact_final_text_equal']
                and endpoints[method][s]['old_execution_status'] == endpoints[method][s]['new_execution_status']],
        }
        require(text['n'] == N and all(text[key] == value for key, value in expected.items()),
                'Endpoint text/status export differs from independent statistics: ' + method)
    return ids, values, contributions, endpoints


def reconcile(metrics, ids, values, terms, endpoints):
    effects = metrics['views']['full1091']['effects']
    old = {method: sum(endpoints[method][sid]['old_score'] for sid in ids) for method in METHODS}
    new = {method: sum(values[sid][arm] for sid in ids) for method, arm in METHODS.items()}
    new['work'] = sum(values[sid][WORK] for sid in ids)
    residual = {method: old[method] - new[method] for method in METHODS}
    require(old == OLD, 'Endpoint exports do not preserve old fixed 628/664/644 counts')
    summary_terms = {name: integer(effects[name]['raw_net'], name) for name in SD_TERMS + [CAP]}
    require(sum(summary_terms.values()) == new['sdp'] - new['sd'], 'Aggregate S+C+SC+cap identity failed')
    require(sum(integer(effects[name]['raw_net'], name) for name in P_TERMS) == summary_terms[CAP],
            'Aggregate P+SP+CP+SCP cap identity failed')
    dm_coefficients = metrics['decomposition_identities']['DocMemo_work']
    dm_expansion = {name: {'coefficient': integer(coef, name),
                          'raw_term': integer(effects[name]['raw_net'], name),
                          'signed_term': integer(coef, name) * integer(effects[name]['raw_net'], name)}
                    for name, coef in dm_coefficients.items()}
    require(sum(row['signed_term'] for row in dm_expansion.values()) == new['work'] - new['docmemo'],
            'Aggregate DocMemo working decomposition failed')
    pair_rows, comparisons = [], {}
    for baseline, label in (('sd', 'SD'), ('docmemo', 'DocMemo')):
        cells = {before: {after: [] for after in DIRECTIONS} for before in DIRECTIONS}
        categories = {key: [] for key in ('stable_wins', 'stable_losses', 'stable_ties',
                                         'reversed_old_wins', 'reversed_old_losses',
                                         'disappeared_old_wins', 'disappeared_old_losses',
                                         'new_wins_from_old_ties', 'new_losses_from_old_ties')}
        for sid in ids:
            before = endpoints['sdp'][sid]['old_score'] - endpoints[baseline][sid]['old_score']
            after = values[sid][METHODS['sdp']] - values[sid][METHODS[baseline]]
            work = values[sid][WORK] - values[sid][METHODS[baseline]]
            rsdp = endpoints['sdp'][sid]['old_score'] - values[sid][METHODS['sdp']]
            rbase = endpoints[baseline][sid]['old_score'] - values[sid][METHODS[baseline]]
            cap = terms[sid][CAP]
            require(before == after + rsdp - rbase and after == work + cap,
                    'Per-case old/new/cap identity failed: ' + sid + '/' + label)
            if baseline == 'sd':
                require(work == sum(terms[sid][name] for name in SD_TERMS)
                        and cap == sum(terms[sid][name] for name in P_TERMS),
                        'Per-case SD module identity failed: ' + sid)
            else:
                require(work == sum(terms[sid][name] * integer(coef, name)
                                    for name, coef in dm_coefficients.items()),
                        'Per-case DocMemo module identity failed: ' + sid)
            od, nd = direction(before), direction(after)
            cells[od][nd].append(sid)
            category = {
                ('win', 'win'): 'stable_wins', ('loss', 'loss'): 'stable_losses',
                ('tie', 'tie'): 'stable_ties', ('win', 'loss'): 'reversed_old_wins',
                ('loss', 'win'): 'reversed_old_losses', ('win', 'tie'): 'disappeared_old_wins',
                ('loss', 'tie'): 'disappeared_old_losses', ('tie', 'win'): 'new_wins_from_old_ties',
                ('tie', 'loss'): 'new_losses_from_old_ties',
            }[od, nd]
            categories[category].append(sid)
            pair_rows.append(dict(sample_id=sid,comparison='SDP_minus_' + label,
                old_difference=before,new_historical_like_difference=after,new_work_difference=work,
                residual_SDP_old_minus_new=rsdp,residual_baseline_old_minus_new=rbase,
                differential_residual=rsdp-rbase,cap_given_local=cap,
                SD_anchor_S=terms[sid][SD_TERMS[0]],SD_anchor_C=terms[sid][SD_TERMS[1]],
                SD_anchor_SC=terms[sid][SD_TERMS[2]],
                old_direction=od,new_direction=nd))
        old_effect = metrics['historical_fixed']['effects']['sdp_minus_' + baseline]
        old_net = old['sdp'] - old[baseline]
        historical_like_net = new['sdp'] - new[baseline]
        work_net = new['work'] - new[baseline]
        require(old_net == integer(old_effect['raw_net'], label)
                and sum(len(cells['win'][d]) for d in DIRECTIONS) == old_effect['positive_cases']
                and sum(len(cells['loss'][d]) for d in DIRECTIONS) == old_effect['negative_cases'],
                'Old pair transition table differs from fixed historical metrics: ' + label)
        require(historical_like_net == integer(effects['pair:historical_like_minus_' + label]['raw_net'], label)
                and work_net == integer(effects['pair:work_minus_' + label]['raw_net'], label)
                and old_net == historical_like_net + residual['sdp'] - residual[baseline],
                'Aggregate old/new endpoint identity failed: ' + label)
        comparisons[label] = dict(old_net=old_net,new_historical_like_net=historical_like_net,
            new_work_net=work_net,cap_given_local=summary_terms[CAP],
            residual_SDP_old_minus_new=residual['sdp'],residual_baseline_old_minus_new=residual[baseline],
            differential_residual=residual['sdp']-residual[baseline],
            bridge_formula='old_net = new_historical_like_net + residual_SDP_old_minus_new - residual_baseline_old_minus_new',
            work_bridge_formula='new_historical_like_net = new_work_net + cap_given_local',
            transition_basis='Historical SDP versus baseline -> new s1c1p1 versus the same contemporaneous baseline; work110 is reported separately.',
            direction_order=list(DIRECTIONS),
            transition_counts={od: {nd: len(cells[od][nd]) for nd in DIRECTIONS} for od in DIRECTIONS},
            transition_case_ids=cells,categories={key: dict(n=len(ss),case_ids=ss) for key,ss in categories.items()},
            per_case_identities_verified=N,aggregate_identities_verified=True)
        groups = {
            'stable_discordances': categories['stable_wins'] + categories['stable_losses'],
            'reversed_discordances': categories['reversed_old_wins'] + categories['reversed_old_losses'],
            'disappeared_discordances': categories['disappeared_old_wins'] + categories['disappeared_old_losses'],
            'new_discordances': categories['new_wins_from_old_ties'] + categories['new_losses_from_old_ties'],
            'stable_ties': categories['stable_ties'],
        }
        comparisons[label]['direction_change_groups'] = {}
        for key, ss in groups.items():
            selected = set(ss)
            comparisons[label]['direction_change_groups'][key] = dict(
                n=len(ss),case_ids=[sid for sid in ids if sid in selected])
        require(sum(len(ss) for ss in groups.values()) == N, 'Transition groups do not partition full1091')
    descriptions = {}
    for method in METHODS:
        entries = endpoints[method]
        descriptions[method] = dict(old_correct=old[method],new_correct=new[method],
            old_minus_new_residual=residual[method],
            execution_status_transition_counts=dict(Counter(entries[s]['old_execution_status'] + '->' + entries[s]['new_execution_status'] for s in ids)),
            score_transition_counts=dict(Counter(str(entries[s]['old_score']) + '->' + str(entries[s]['new_score']) for s in ids)),
            exact_final_text_equal_counts=dict(Counter(str(entries[s]['exact_final_text_equal']) for s in ids)),
            new_judgment_source_counts=dict(Counter(entries[s]['new_judgment_source'] for s in ids)),
            same_text_changed_score_ids=[s for s in ids if entries[s]['exact_final_text_equal'] and entries[s]['old_score'] != entries[s]['new_score']],
            same_text_same_execution_changed_score_ids=[s for s in ids if entries[s]['exact_final_text_equal'] and entries[s]['old_score'] != entries[s]['new_score'] and entries[s]['old_execution_status'] == entries[s]['new_execution_status']],
            interpretation='Descriptive only; preserve all original labels. Text equality, execution status, and score source do not identify a causal module effect.')
    return dict(identity_checks_passed=True,cases=N,primary_replica=1,old_correct=old,new_correct=new,
                endpoint_residuals_old_minus_new=residual,comparisons=comparisons,
                SD_module_expansion=dict(formula='new111-new000 = S + C + SC + cap_given_local',
                    terms=summary_terms,sum=sum(summary_terms.values()),
                    cap_formula='cap_given_local = P + SP + CP + SCP',
                    per_case_identities_verified=N),
                DocMemo_work_module_expansion=dm_expansion,
                endpoint_descriptions=descriptions), pair_rows


def atomic_write(path, data):
    temporary = path.with_name(path.name + '.' + uuid.uuid4().hex + '.tmp')
    try:
        temporary.write_bytes(data)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def run(output, check_only=False):
    blobs = {}
    # Read only the completion counters before opening any per-case export.
    require((output / 'metrics.json').is_file(), 'Final metrics.json does not exist')
    blobs['metrics.json'] = (output / 'metrics.json').read_bytes()
    metrics = json.loads(blobs['metrics.json'])
    require(all(metrics.get(k) == JOBS for k in ('expected_jobs', 'generated_jobs', 'scored_jobs', 'resolved_scores')),
            'Refusing incomplete or unresolved experiment metrics')
    require((output / 'independent_statistics.json').is_file(), 'Independent final statistics do not exist')
    blobs['independent_statistics.json'] = (output / 'independent_statistics.json').read_bytes()
    stats = json.loads(blobs['independent_statistics.json'])
    completion_gate(metrics, stats, sha_bytes(blobs['metrics.json']))
    for name, expected in (('plan.json', metrics['plan_sha256']),
                           ('grading_freeze.json', metrics['bindings']['grading_freeze_sha256'])):
        require((output / name).is_file(), 'Missing final input binding: ' + name)
        blobs[name] = (output / name).read_bytes()
        require(sha_bytes(blobs[name]) == expected, 'Final input binding differs: ' + name)
    for name in INPUTS[2:]:
        require((output / name).is_file(), 'Missing completed export: ' + name)
        blobs[name] = (output / name).read_bytes()
    ids, values, terms, endpoints = read_exports(blobs, metrics, stats)
    result, pairs = reconcile(metrics, ids, values, terms, endpoints)
    hashes = {name: sha_bytes(data) for name, data in blobs.items()}
    require(all(sha_bytes((output / name).read_bytes()) == digest for name, digest in hashes.items()),
            'An official input changed during reconciliation')
    if check_only:
        return dict(ready=True,cases=N,comparison_identities_verified=N*2,
                    output_written=False,new_API_calls=0)
    csv_buffer = io.StringIO(newline='')
    writer = csv.DictWriter(csv_buffer, fieldnames=list(pairs[0]), lineterminator='\n')
    writer.writeheader()
    writer.writerows(pairs)
    per_case_data = csv_buffer.getvalue().encode('utf-8')
    per_case_path = output / 'historical_reconciliation_per_case.csv'
    result.update(version='T029_post_completion_descriptive_historical_reconciliation_v1',
        created_utc=datetime.now(timezone.utc).isoformat(),
        analysis_status='Added during the run; descriptive identities and transition counts only, not preregistered inference.',
        residual_interpretation='Old-minus-new endpoint residuals may include execution, seed/scheduling, answer extraction contracts, output changes and judgment provenance; they are neither pure random noise nor identified causal module effects.',
        no_new_hypothesis_tests=True,no_new_confidence_intervals=True,no_proportional_attribution=True,
        new_API_calls=0,new_judge_calls=0,labels_modified=False,
        transition_scope='Complete fixed1091 cohort, replica1; no sampling, exclusions, direction quotas or selection by result.',
        source_path=str(Path(__file__).resolve()),source_sha256=sha_bytes(Path(__file__).read_bytes()),
        plan_sha256=metrics['plan_sha256'],grading_freeze_sha256=metrics['bindings']['grading_freeze_sha256'],
        judgments_sha256=stats['judgments_sha256'],
        input_bindings={name: dict(path=str((output/name).resolve()),sha256=digest) for name,digest in hashes.items()},
        per_case_output=dict(path=str(per_case_path.resolve()),sha256=sha_bytes(per_case_data),rows=len(pairs)))
    atomic_write(per_case_path, per_case_data)
    destination = output / 'historical_reconciliation.json'
    atomic_write(destination, (json.dumps(result,ensure_ascii=False,indent=2) + '\n').encode('utf-8'))
    return dict(output=str(destination.resolve()),per_case_csv=str(per_case_path.resolve()),
                cases=N,comparison_identities_verified=N*2,new_API_calls=0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir',type=Path,default=OUT,
                        help='Completed experiment directory (default: T029_r2)')
    parser.add_argument('--check-ready',action='store_true',
                        help='Validate completion, exports and identities without writing outputs')
    args = parser.parse_args()
    try:
        print(json.dumps(run(args.output_dir.resolve(),args.check_ready),ensure_ascii=False))
    except (ValueError,KeyError,TypeError,OSError,csv.Error,UnicodeError) as error:
        print('Historical reconciliation refused: ' + str(error),file=sys.stderr)
        raise SystemExit(1)


if __name__ == '__main__':
    main()
