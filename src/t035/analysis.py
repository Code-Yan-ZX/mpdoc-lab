"""Complete-plan T035 upper-bound diagnosis; no requests or new score labels.

Oracle B and C are separate diagnostic mechanisms. Passing one frozen gate
only permits considering a later training study; it is never a deployable
algorithm result or a post-hoc selected confirmatory winner.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import gzip
import io
import json
import math
from pathlib import Path

import numpy as np

from src.t035.runner import OUT, ROOT, collect_results, digest, load_plan, rows, sha
from src.t035.grade import fingerprint, journal_entries
from src.t024.grade import EVALUATOR, EVALUATOR_SHA256, valid_raw

ARMS = ('A', 'B', 'C', 'D')
SEED = 20261025
BOOTSTRAP_REPETITIONS = 10000
TOKEN_KEYS = ('prompt_tokens', 'completion_tokens', 'total_tokens')


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n')


def pdf_identity(case):
    value = case.get('pdf_sha256')
    if not isinstance(value, str) or len(value) != 64 or any(c not in '0123456789abcdef' for c in value):
        raise ValueError('T035 physical-PDF cluster requires a lowercase SHA256')
    return value


def historical_score(case):
    value = case.get('historical_score', case.get('evaluation_only', {}).get('historical_score'))
    if type(value) not in (int, float) or value not in (0, 1):
        raise ValueError('T035 requires the frozen historical binary stratum')
    return int(value)


def exact_mcnemar(wins, losses):
    n = wins + losses
    return min(1., 2 * sum(math.comb(n, k) for k in range(min(wins, losses) + 1)) / 2**n) if n else 1.


def usage_summary(usages):
    usages = list(usages)
    known = dict.fromkeys(TOKEN_KEYS, 0)
    unknown = 0
    for usage in usages:
        complete = isinstance(usage, dict) and all(type(usage.get(key)) in (int, float)
                    and math.isfinite(usage[key]) and usage[key] >= 0 for key in TOKEN_KEYS)
        unknown += not complete
        for key in TOKEN_KEYS:
            value = usage.get(key) if isinstance(usage, dict) else None
            if type(value) in (int, float) and math.isfinite(value) and value >= 0:
                known[key] += value
    return dict(requests=len(usages), usage_complete=unknown == 0, unknown_usage_requests=unknown,
                token_sums=known if unknown == 0 else None, known_token_sums_lower_bound=known)


def paired_contrast(cases, results, scores, one, zero='A', repetitions=BOOTSTRAP_REPETITIONS):
    ids = [case['sample_id'] for case in cases]
    if not ids:
        return dict(n=0, physical_pdf_clusters=0, first_arm=one, control_arm=zero,
                    wins=0, losses=0, ties=0, net_correct=0, accuracy_difference=None,
                    physical_pdf_cluster_ci95=None, win_ids=[], loss_ids=[])
    clusters = defaultdict(list)
    for case in cases:
        clusters[pdf_identity(case)].append(case['sample_id'])
    delta = {sid: scores[sid, one]['score'] - scores[sid, zero]['score'] for sid in ids}
    wins = [sid for sid in ids if delta[sid] == 1]
    losses = [sid for sid in ids if delta[sid] == -1]
    sums = np.array([(sum(delta[sid] for sid in group), len(group)) for group in clusters.values()], dtype=float)
    sampled = np.random.default_rng(SEED).integers(0, len(sums), size=(repetitions, len(sums)))
    draws = sums[sampled, 0].sum(axis=1) / sums[sampled, 1].sum(axis=1)
    both_success = [sid for sid in ids if all(results[sid, arm]['execution_status'] == 'success'
                                             for arm in (one, zero))]
    same_payload = [sid for sid in ids if results[sid, one].get('request_sha256') is not None
                    and results[sid, one].get('request_sha256') == results[sid, zero].get('request_sha256')]
    return dict(n=len(ids), physical_pdf_clusters=len(clusters), first_arm=one, control_arm=zero,
                wins=len(wins), losses=len(losses), ties=len(ids) - len(wins) - len(losses),
                win_ids=wins, loss_ids=losses, net_correct=len(wins) - len(losses),
                accuracy_difference=sum(delta.values()) / len(ids),
                physical_pdf_cluster_ci95=np.quantile(draws, [.025, .975]).tolist(),
                bootstrap_repetitions=repetitions, bootstrap_seed=SEED,
                question_level_exact_mcnemar_reference_p=exact_mcnemar(len(wins), len(losses)),
                both_execution_success_n=len(both_success),
                both_execution_success_net_correct=sum(delta[sid] for sid in both_success),
                wins_with_control_execution_failure=[sid for sid in wins
                    if results[sid, zero]['execution_status'] == 'failed'],
                losses_with_intervention_execution_failure=[sid for sid in losses
                    if results[sid, one]['execution_status'] == 'failed'],
                identical_final_payload_n=len(same_payload), identical_final_payload_ids=same_payload,
                identical_payload_answer_disagreements=[sid for sid in same_payload
                    if results[sid, one]['predicted_answer'] != results[sid, zero]['predicted_answer']],
                identical_payload_score_disagreements=[sid for sid in same_payload
                    if scores[sid, one]['score'] != scores[sid, zero]['score']])


def summarize(cases, results, scores, repetitions=BOOTSTRAP_REPETITIONS):
    ids = [case['sample_id'] for case in cases]
    arms = {}
    for arm in ARMS:
        arm_results = [results[sid, arm] for sid in ids]
        correct = sum(scores[sid, arm]['score'] for sid in ids)
        arms[arm] = dict(correct=correct, n=len(ids), accuracy=correct / len(ids) if ids else None,
                         execution_failures=sum(row['execution_status'] == 'failed' for row in arm_results),
                         execution_failure_ids=[sid for sid in ids if results[sid, arm]['execution_status'] == 'failed'],
                         final_length_ids=[sid for sid in ids if results[sid, arm].get('final_truncated')],
                         final_extraction_status_counts=dict(Counter((row.get('final_extraction') or {}).get('status', 'missing')
                                                                     for row in arm_results)),
                         logical_final_usage=usage_summary(row.get('usage') for row in arm_results),
                         visual_tokens_sum=sum(row.get('visual_tokens', 0) for row in arm_results),
                         auxiliary_text_chars_sum=sum(len(case.get('arm_inputs', {}).get(arm, {}).get('text', ''))
                                                      for case in cases))
    return dict(n=len(ids), physical_pdf_clusters=len({pdf_identity(case) for case in cases}), arms=arms,
                contrasts={arm + '-A': paired_contrast(cases, results, scores, arm, repetitions=repetitions)
                           for arm in ('B', 'C', 'D')})


def intervention_diagnosis(cases, scores, arm):
    """Only an old error still wrong in concurrent A can be an intervention rescue."""
    old_wrong = [case for case in cases if historical_score(case) == 0]
    old_correct = [case for case in cases if historical_score(case) == 1]
    rescues = [case for case in old_wrong if scores[case['sample_id'], 'A']['score'] == 0
               and scores[case['sample_id'], arm]['score'] == 1]
    loss_ids = [case['sample_id'] for case in old_correct if scores[case['sample_id'], arm]['score'] == 0]
    paired_loss_ids = [case['sample_id'] for case in old_correct if scores[case['sample_id'], 'A']['score'] == 1
                       and scores[case['sample_id'], arm]['score'] == 0]
    paired_gain_ids = [case['sample_id'] for case in old_correct if scores[case['sample_id'], 'A']['score'] == 0
                       and scores[case['sample_id'], arm]['score'] == 1]
    return dict(arm=arm, historical_wrong_n=len(old_wrong), historical_correct_n=len(old_correct),
                historical_wrong_current_A_wrong=sum(scores[case['sample_id'], 'A']['score'] == 0 for case in old_wrong),
                historical_wrong_correct=sum(scores[case['sample_id'], arm]['score'] for case in old_wrong),
                concurrent_A_intervention_rescues=len(rescues), rescue_ids=[case['sample_id'] for case in rescues],
                rescue_pdf_clusters=len({pdf_identity(case) for case in rescues}),
                rescue_pdf_sha256=sorted({pdf_identity(case) for case in rescues}),
                historical_correct_retained=len(old_correct) - len(loss_ids),
                historical_correct_losses=len(loss_ids), historical_correct_loss_ids=loss_ids,
                historical_correct_paired_A_losses=len(paired_loss_ids),
                historical_correct_paired_A_loss_ids=paired_loss_ids,
                historical_correct_paired_A_gains=len(paired_gain_ids),
                historical_correct_paired_A_gain_ids=paired_gain_ids)


def oracle_gate(diagnosis, contrast, gate):
    checks = dict(
        n=contrast['n'] == gate['n'],
        historical_wrong_n=diagnosis['historical_wrong_n'] == gate['historical_wrong_n'],
        historical_correct_n=diagnosis['historical_correct_n'] == gate['historical_correct_n'],
        min_intervention_rescues=diagnosis['concurrent_A_intervention_rescues'] >= gate['min_intervention_rescues'],
        min_rescue_pdf_clusters=diagnosis['rescue_pdf_clusters'] >= gate['min_rescue_pdf_clusters'],
        max_historical_correct_losses=diagnosis['historical_correct_losses'] <= gate['max_historical_correct_losses'],
        max_paired_control_losses=diagnosis['historical_correct_paired_A_losses'] <= gate['max_paired_control_losses'],
        min_paired_net_exclusive=contrast['net_correct'] > gate['min_paired_net_exclusive'])
    return dict(training_eligible=all(checks.values()), gate_checks=checks,
                interpretation='Diagnostic permission to consider a later training study; not a method or confirmatory score.')


def source_mechanism_gates(plan, ph, results, scores, review):
    """Validate source reviews without deriving, changing or replacing scores."""
    pending = dict(status='pending', plan_sha256=ph, reviews=[], oracle_arms={arm: dict(
        source_mechanism_gate_passed=None, verified_reading_repairs=0, verified_repair_ids=[],
        verified_repair_pdf_clusters=0) for arm in ('B', 'C')})
    if review is None:
        return pending
    if not isinstance(review, dict) or review.get('plan_sha256') != ph or not isinstance(review.get('reviews'), list):
        raise ValueError('T035 source mechanism review must bind the frozen plan')
    cases = {case['sample_id']: case for case in plan['cases']}
    seen, verified = set(), defaultdict(list)
    flags = ('source_images_reviewed', 'verified_reading_repair', 'solely_format_change',
             'answer_leakage', 'same_question_scope')
    for entry in review['reviews']:
        key = entry.get('sample_id'), entry.get('arm')
        if key in seen or key[0] not in cases or key[1] not in ('B', 'C', 'D'):
            raise ValueError('Duplicate or foreign T035 source mechanism review')
        seen.add(key)
        if any(type(entry.get(flag)) is not bool for flag in flags):
            raise ValueError('T035 mechanism review requires explicit Boolean judgments')
        if not isinstance(entry.get('evidence_note'), str) or not entry['evidence_note'].strip():
            raise ValueError('T035 source mechanism review needs a concrete evidence note')
        pages = entry.get('reviewed_pages')
        if (not isinstance(pages, list) or len(set(pages)) != len(pages)
                or any(type(page) is not int or page not in cases[key[0]]['pages_for_qa'] for page in pages)
                or (entry['source_images_reviewed'] and not pages)):
            raise ValueError('T035 mechanism review page is outside original QA evidence')
        if entry['verified_reading_repair']:
            if (historical_score(cases[key[0]]) != 0 or scores[key[0], 'A']['score'] != 0
                    or scores[key]['score'] != 1 or not entry['source_images_reviewed']
                    or entry['solely_format_change'] or entry['answer_leakage']
                    or not entry['same_question_scope']):
                raise ValueError('A source-verified T035 repair must be a clean concurrent intervention rescue')
            if any(results[key[0], arm]['execution_status'] != 'success' for arm in ('A', key[1])):
                raise ValueError('T035 source reading repair cannot be a terminal-execution recovery')
            verified[key[1]].append(cases[key[0]])
    oracle = {}
    gate = plan['registered_gates']
    for arm in ('B', 'C'):
        repairs = verified[arm]
        pdfs = {pdf_identity(case) for case in repairs}
        checks = dict(min_verified_reading_repairs=len(repairs) >= gate['min_intervention_rescues'],
                      min_verified_repair_pdf_clusters=len(pdfs) >= gate['min_rescue_pdf_clusters'])
        oracle[arm] = dict(source_mechanism_gate_passed=all(checks.values()), source_gate_checks=checks,
                           verified_reading_repairs=len(repairs),
                           verified_repair_ids=[case['sample_id'] for case in repairs],
                           verified_repair_pdf_clusters=len(pdfs), verified_repair_pdf_sha256=sorted(pdfs))
    return dict(status='review_supplied', plan_sha256=ph, reviews=review['reviews'], oracle_arms=oracle)


def validate_scores(plan, ph, results, path):
    cases = {case['sample_id']: case for case in plan['cases']}
    expected = {(sid, arm) for sid in cases for arm in ARMS}
    if len(cases) != 32 or tuple(plan.get('arms', ())) != ARMS or set(results) != expected:
        raise RuntimeError('T035 analysis requires all 128 frozen logical generations for 32 cases')
    scores = {}
    for row in rows(path):
        key = row.get('sample_id'), row.get('arm')
        if (key in scores or key not in expected or row.get('plan_sha256') != ph
                or row.get('generation_fingerprint') != fingerprint(results[key], cases[key[0]])):
            raise ValueError('T035 judgment generation/plan binding differs')
        if row.get('evaluator_sha256') != EVALUATOR_SHA256 or row.get('unresolved_judge') is not False:
            raise RuntimeError('T035 analysis forbids unresolved or non-standing judgments')
        if type(row.get('score')) not in (int, float) or row['score'] not in (0, 1):
            raise ValueError('T035 standing judgment must be binary')
        if row.get('predicted_answer') != results[key]['predicted_answer']:
            raise ValueError('T035 judgment prediction differs from generation')
        if row.get('execution_failure'):
            if (results[key]['execution_status'] != 'failed' or row['score'] != 0
                    or row.get('raw_result') is not None):
                raise ValueError('Invalid T035 execution-failure zero overlay')
        elif not valid_raw(row, dict(sample_id=key[0], input=cases[key[0]]['analysis_input']), results[key]['predicted_answer']):
            raise ValueError('Raw standing evaluator evidence differs')
        scores[key] = row
    if set(scores) != expected:
        raise RuntimeError('T035 analysis requires all 128 valid scores; no interim accuracy is allowed')
    return scores


def _wire_json(spec):
    path = Path(spec['path'])
    if sha(path) != spec['stored_sha256']:
        raise ValueError('T035 archived wire changed')
    body = gzip.decompress(path.read_bytes())
    import hashlib
    if hashlib.sha256(body).hexdigest() != spec['sha256']:
        raise ValueError('T035 uncompressed wire changed')
    return json.loads(body)


def generation_cost(output):
    starts, ends = {}, {}
    for event in rows(output / 'requests.jsonl'):
        kind = event.get('event')
        target = starts if kind in ('start', 'request_start') else ends if kind in ('end', 'request_end') else None
        identity = event.get('job_id', event.get('request_id'))
        if target is None or identity is None or identity in target:
            raise ValueError('Invalid T035 generation journal event')
        target[identity] = event
    if starts.keys() != ends.keys():
        raise RuntimeError('T035 generation journal contains unsettled requests')
    usages, by_stage = [], defaultdict(list)
    for identity, end in ends.items():
        start = starts[identity]
        for key in ('sample_id', 'stage', 'request_id', 'request_sha256'):
            if key in start and start.get(key) != end.get(key):
                raise ValueError('T035 generation completion identity differs')
        if (end.get('outcome') != 'response_received' or end.get('status_code') != 200
                or end.get('automatic_retries') != 0):
            raise RuntimeError('T035 generation has a failed, unknown or retried HTTP outcome')
        response = _wire_json(end['response_wire']) if end.get('response_wire') else end.get('response', {})
        usage = response.get('usage', end.get('usage')) if isinstance(response, dict) else end.get('usage')
        usages.append(usage)
        by_stage[end.get('stage', start.get('stage', 'unknown'))].append(usage)
    return dict(physical_generation_requests=len(starts), physical_usage=usage_summary(usages),
                stages={stage: usage_summary(values) for stage, values in by_stage.items()},
                generation_journal_sha256=sha(output / 'requests.jsonl'))


def prior_generation_cost(output):
    """Preserve any explicitly archived attempt in the cumulative study cost."""
    path = output / 'prior_attempts.json'
    if not path.exists():
        return dict(attempts=[], physical_generation_requests=0, physical_usage=usage_summary([]))
    manifest = json.loads(path.read_text())
    if not isinstance(manifest.get('attempts'), list):
        raise ValueError('Invalid T035 archived-attempt manifest')
    attempts, seen = [], set()
    # Recombine known/unknown request-level usage rather than treating an
    # unknown subtotal as an exact zero; raw journals remain the audit source.
    usages = []
    for entry in manifest['attempts']:
        directory = Path(entry['directory'])
        if not directory.is_absolute() or directory.resolve() in seen or directory.resolve() == output.resolve():
            raise ValueError('T035 archived attempt must be a unique separate absolute directory')
        seen.add(directory.resolve())
        if sha(directory / 'plan.json') != entry['plan_sha256']:
            raise ValueError('Archived T035 attempt plan differs from its manifest')
        archived_plan = json.loads((directory / 'plan.json').read_text())
        if archived_plan.get('experiment') != 'T035':
            raise ValueError('Archived attempt is not part of T035')
        cost = generation_cost(directory)
        if cost['physical_generation_requests'] != entry['physical_generation_requests']:
            raise ValueError('Archived T035 request count differs from its manifest')
        if rows(directory / 'judge_requests.jsonl'):
            raise ValueError('T035 archived generation repair must precede every formal judgment')
        for event in rows(directory / 'requests.jsonl'):
            if event.get('event') in ('end', 'request_end'):
                response = _wire_json(event['response_wire']) if event.get('response_wire') else event.get('response', {})
                usages.append(response.get('usage', event.get('usage')))
        attempts.append(dict(directory=str(directory), plan_sha256=entry['plan_sha256'],
                             reason=entry.get('reason'), included_in_formal_denominator=False, **cost))
    return dict(attempts=attempts, physical_generation_requests=sum(a['physical_generation_requests'] for a in attempts),
                physical_usage=usage_summary(usages), manifest_sha256=sha(path))


def session_cost(output):
    path = output / 'service_sessions.jsonl'
    starts, ends = {}, {}
    for event in rows(path):
        target = starts if event.get('event') == 'start' else ends if event.get('event') == 'end' else None
        identity = event.get('session_id')
        if target is None or not isinstance(identity, str) or identity in target:
            raise ValueError('Invalid T035 owned-GPU session journal')
        target[identity] = event
    if ends.keys() - starts.keys():
        raise ValueError('T035 GPU session completion has no start')
    for identity, end in ends.items():
        seconds = end.get('occupied_seconds')
        if type(seconds) not in (int, float) or not math.isfinite(seconds) or seconds < 0:
            raise ValueError('Invalid T035 occupied GPU seconds')
        if end.get('plan_sha256') != starts[identity].get('plan_sha256'):
            raise ValueError('T035 GPU settlement plan differs')
    return dict(settled_gpu_occupied_seconds=sum(event['occupied_seconds'] for event in ends.values()),
                settled_sessions=len(ends), unsettled_session_ids=sorted(starts.keys() - ends.keys()),
                gpu_occupancy_complete=starts.keys() == ends.keys(),
                service_sessions_sha256=sha(path) if path.exists() else None)


def costs(plan, output):
    generation = generation_cost(output)
    prior = prior_generation_cost(output)
    starts, ends = journal_entries(output / 'judge_requests.jsonl')
    judge_usages = [end.get('response', {}).get('usage') for end in ends.values()]
    judge = dict(physical_judge_requests=len(starts), physical_usage=usage_summary(judge_usages),
                 judge_journal_sha256=sha(output / 'judge_requests.jsonl'))
    gpu = session_cost(output)
    config = plan['config']
    study_generation_count = generation['physical_generation_requests'] + prior['physical_generation_requests']
    checks = dict(generation_hard_cap=generation['physical_generation_requests'] <= config['generation_hard_cap'],
                  study_generation_hard_cap=study_generation_count <= config['study_generation_hard_cap'],
                  judge_hard_cap=len(starts) <= config.get('judge_hard_cap', 160),
                  gpu_limit=gpu['settled_gpu_occupied_seconds'] <= config['gpu_limit_seconds'],
                  all_gpu_sessions_settled=gpu['gpu_occupancy_complete'])
    return dict(generation=generation, prior_generation=prior, study_physical_generation_requests=study_generation_count,
                judging=judge, gpu=gpu, budget_checks=checks,
                all_budgets_respected=all(checks.values()),
                cost_note='Logical sharing does not reduce denominators. Missing API usage stays unknown, never zero.')


def _case_tags(case):
    return dict(scope=str(case.get('diagnostic_scope', case.get('scope', 'unclassified'))),
                representation=str(case.get('representation', case.get('evidence_representation', 'unclassified'))))


def build_analysis(plan, ph, results, scores, cost_summary, mechanism_review=None):
    cases = plan['cases']
    aggregate = summarize(cases, results, scores)
    gate = plan['registered_gates']
    required = dict(n=32, historical_wrong_n=16, historical_correct_n=16, min_intervention_rescues=4,
                    min_rescue_pdf_clusters=3, max_historical_correct_losses=1,
                    max_paired_control_losses=1, min_paired_net_exclusive=0)
    if any(gate.get(key) != value for key, value in required.items()):
        raise ValueError('T035 registered gate differs from the authorized 32-case decision rule')
    diagnoses = {arm: intervention_diagnosis(cases, scores, arm) for arm in ARMS}
    oracle = {arm: oracle_gate(diagnoses[arm], aggregate['contrasts'][arm + '-A'], gate) for arm in ('B', 'C')}
    for result in oracle.values():
        result['gate_checks']['complete_plan_and_budgets'] = cost_summary['all_budgets_respected']
        result['numerical_gate_passed'] = all(result['gate_checks'].values())
    mechanism = source_mechanism_gates(plan, ph, results, scores, mechanism_review)
    for arm, result in oracle.items():
        source = mechanism['oracle_arms'][arm]['source_mechanism_gate_passed']
        result['source_mechanism_gate_passed'] = source
        result['training_eligible'] = (False if not result['numerical_gate_passed'] else
                                       None if source is None else source)
    auto_rescues = set(diagnoses['D']['rescue_ids'])
    realization = {}
    for arm in ('B', 'C'):
        ideal = set(diagnoses[arm]['rescue_ids'])
        realized = sorted(ideal & auto_rescues)
        realization[arm] = dict(oracle_rescues=len(ideal), automatic_realized_rescues=len(realized),
                               realized_rescue_ids=realized,
                               realization_fraction=len(realized) / len(ideal) if ideal else None)
    strata = {}
    for tag in ('scope', 'representation'):
        groups = defaultdict(list)
        for case in cases:
            groups[_case_tags(case)[tag]].append(case)
        strata[tag] = {name: summarize(group, results, scores) for name, group in groups.items()}
    strata['historical_score'] = {str(value): summarize([case for case in cases if historical_score(case) == value], results, scores)
                                  for value in (0, 1)}
    eligible = [result['training_eligible'] for result in oracle.values()]
    any_eligible = True if any(value is True for value in eligible) else None if any(value is None for value in eligible) else False
    decision = ('eligible_to_consider_independent_training_study' if any_eligible is True else
                'source_review_required_before_training' if any_eligible is None else
                'stop_this_direction_change_direction')
    return dict(experiment='T035', plan_sha256=ph, complete_logical_generations=128, complete_valid_scores=128,
                aggregate=aggregate, primary_contrast='B-A', secondary_contrasts=['C-A', 'D-A'],
                intervention_diagnosis=diagnoses, registered_gates=gate, oracle_gate_results=oracle,
                any_oracle_training_eligible=any_eligible,
                any_oracle_numerical_gate_passed=any(result['numerical_gate_passed'] for result in oracle.values()),
                source_mechanism_review=mechanism, decision=decision,
                source_mechanism_review_required_before_training=True,
                automatic_D_oracle_realization=realization, strata=strata,
                generation_and_judging_cost=cost_summary,
                inference_notes=[
                    'This is an internally selected 16-error/16-correct diagnostic sample, not an estimate of full-benchmark accuracy.',
                    'B and C have privileged source evidence. Their scores are diagnostic upper bounds, not deployable method performance.',
                    'B-A is the frozen primary contrast. C-A and D-A are secondary; no post-hoc best-oracle confirmatory claim is permitted.',
                    'An intervention rescue requires a historical error, concurrent A still wrong, and the intervention correct.',
                    'PDF-cluster bootstrap intervals and exact question-level McNemar p-values are descriptive references on this small selected sample.',
                    'A passed gate only permits considering training, with a later independent cohort and strong deployable baselines.',
                    'Scope and representation strata distinguish changes in information availability from changes in reading or reasoning.'])


def paired_csv(plan, results, scores):
    buffer = io.StringIO()
    columns = ['sample_id', 'doc_id', 'pdf_sha256', 'historical_score', 'scope', 'representation']
    columns += [arm + '_score' for arm in ARMS] + [arm + '_answer' for arm in ARMS]
    columns += [arm + '_execution_status' for arm in ARMS]
    writer = csv.DictWriter(buffer, fieldnames=columns)
    writer.writeheader()
    for case in plan['cases']:
        sid = case['sample_id']
        row = dict(sample_id=sid, doc_id=case['input']['doc_id'], pdf_sha256=pdf_identity(case),
                   historical_score=historical_score(case), **_case_tags(case))
        for arm in ARMS:
            row[arm + '_score'] = scores[sid, arm]['score']
            row[arm + '_answer'] = results[sid, arm]['predicted_answer']
            row[arm + '_execution_status'] = results[sid, arm]['execution_status']
        writer.writerow(row)
    return buffer.getvalue()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan', type=Path, default=OUT / 'plan.json')
    parser.add_argument('--overwrite', action='store_true')
    parser.add_argument('--mechanism-review', type=Path)
    args = parser.parse_args()
    plan, ph = load_plan(args.plan, verify_images=False)
    if sha(EVALUATOR) != EVALUATOR_SHA256:
        raise ValueError('Standing evaluator source changed')
    output = args.plan.parent
    results = collect_results(output, plan, ph)
    scores = validate_scores(plan, ph, results, output / 'judgments.jsonl')
    cost_summary = costs(plan, output)
    mechanism_review = json.loads(args.mechanism_review.read_text()) if args.mechanism_review else None
    report = build_analysis(plan, ph, results, scores, cost_summary, mechanism_review=mechanism_review)
    report['input_sha256'] = {str(path): sha(path) for path in
        (args.plan, output / 'judgments.jsonl', output / 'judge_requests.jsonl', output / 'requests.jsonl')}
    if args.mechanism_review:
        report['input_sha256'][str(args.mechanism_review)] = sha(args.mechanism_review)
    review_queue = dict(plan_sha256=ph, case_ids=sorted({sid for contrast in report['aggregate']['contrasts'].values()
                                                    for sid in contrast['win_ids'] + contrast['loss_ids']}),
                        review_targets=[dict(sample_id=sid, arm=arm, paired_direction=direction)
                            for arm in ('B', 'C', 'D') for direction in ('win', 'loss')
                            for sid in report['aggregate']['contrasts'][arm + '-A'][direction + '_ids']],
                        required_review='Inspect original images and privileged/automatic evidence; do not revise standing scores.')
    destinations = (output / 'analysis.json', output / 'paired.csv', output / 'mechanism_review_queue.json')
    if not args.overwrite and any(path.exists() for path in destinations):
        raise FileExistsError('T035 analysis already exists; explicit --overwrite required')
    save(destinations[0], report)
    destinations[1].write_text(paired_csv(plan, results, scores))
    save(destinations[2], review_queue)
    print(json.dumps(dict(analysis=str(destinations[0]), decision=report['decision'],
                         aggregate=report['aggregate'], oracle_gate_results=report['oracle_gate_results']),
                     ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
