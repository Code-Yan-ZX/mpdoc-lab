"""Paired, full-denominator T042_repair pilot analysis; creates no accuracy labels.

The primary exploratory contrast is C minus B. C minus A and B minus A are
reported alongside it. Interface cases never enter the 16-case main result.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import gzip
import hashlib
import io
import json
import math
from pathlib import Path

import numpy as np

from src.t042_repair.grade import (ARMS, OUT, collect_results, journal_entries, load_plan, rows, sha,
                           validate_scores, verify_generation_complete)

TOKEN_KEYS = ('prompt_tokens', 'completion_tokens', 'total_tokens')
BOOTSTRAP_REPETITIONS = 10000
BOOTSTRAP_SEED = 42001


def exact_mcnemar(wins, losses):
    discordant = wins + losses
    if not discordant:
        return 1.
    return min(1., 2 * sum(math.comb(discordant, k) for k in range(min(wins, losses) + 1)) / 2**discordant)


def usage_summary(usages):
    usages = list(usages)
    totals = dict.fromkeys(TOKEN_KEYS, 0)
    unknown = 0
    for usage in usages:
        complete = isinstance(usage, dict) and all(type(usage.get(k)) in (int, float)
            and math.isfinite(usage[k]) and usage[k] >= 0 for k in TOKEN_KEYS)
        unknown += not complete
        for key in TOKEN_KEYS:
            value = usage.get(key) if isinstance(usage, dict) else None
            if type(value) in (int, float) and math.isfinite(value) and value >= 0:
                totals[key] += value
    return dict(requests=len(usages), usage_complete=unknown == 0, unknown_usage_requests=unknown,
                token_sums=totals if not unknown else None, known_token_sums_lower_bound=totals)


def contrast(cases, results, scores, intervention, control):
    ids = [case['sample_id'] for case in cases]
    clusters = defaultdict(list)
    for case in cases:
        clusters[case['pdf_sha256']].append(case['sample_id'])
    delta = {sid: scores[sid, intervention]['score'] - scores[sid, control]['score'] for sid in ids}
    wins = [sid for sid in ids if delta[sid] == 1]
    losses = [sid for sid in ids if delta[sid] == -1]
    ci = None
    if ids:
        cluster_sums = np.array([(sum(delta[sid] for sid in group), len(group))
                                for _, group in sorted(clusters.items())], dtype=float)
        sampled = np.random.default_rng(BOOTSTRAP_SEED).integers(0, len(cluster_sums),
            size=(BOOTSTRAP_REPETITIONS, len(cluster_sums)))
        draws = cluster_sums[sampled, 0].sum(axis=1) / cluster_sums[sampled, 1].sum(axis=1)
        ci = np.quantile(draws, [.025, .975]).tolist()
    both_success = [sid for sid in ids if all(results[sid, arm]['execution_status'] == 'success'
                                            for arm in (intervention, control))]
    return dict(intervention_arm=intervention, control_arm=control, n=len(ids),
                physical_pdf_clusters=len(clusters), wins=len(wins), losses=len(losses),
                ties=len(ids) - len(wins) - len(losses), net_correct=len(wins) - len(losses),
                accuracy_difference=sum(delta.values()) / len(ids) if ids else None,
                physical_pdf_cluster_ci95=ci, bootstrap_repetitions=BOOTSTRAP_REPETITIONS,
                bootstrap_seed=BOOTSTRAP_SEED,
                question_level_exact_mcnemar_reference_p=exact_mcnemar(len(wins), len(losses)),
                win_ids=wins, loss_ids=losses, both_execution_success_n=len(both_success),
                both_execution_success_net_correct=sum(delta[sid] for sid in both_success),
                wins_with_control_execution_failure=[sid for sid in wins
                    if results[sid, control]['execution_status'] == 'failed'],
                losses_with_intervention_execution_failure=[sid for sid in losses
                    if results[sid, intervention]['execution_status'] == 'failed'])


def summarize(cases, results, scores):
    ids = [case['sample_id'] for case in cases]
    answerable_ids = [case['sample_id'] for case in cases if answerability(case) == 'answerable']
    arms = {}
    for arm in ARMS:
        correct = sum(scores[sid, arm]['score'] for sid in ids)
        arm_results = [results[sid, arm] for sid in ids]
        explicit_una_ids = [sid for sid in answerable_ids
                            if (results[sid, arm].get('final_extraction') or {}).get('response_type') == 'not_answerable']
        arms[arm] = dict(n=len(ids), correct=correct, accuracy=correct / len(ids) if ids else None,
            execution_failures=sum(row['execution_status'] == 'failed' for row in arm_results),
            execution_failure_ids=[sid for sid in ids if results[sid, arm]['execution_status'] == 'failed'],
            answerable_n=len(answerable_ids),
            answerable_explicit_not_answerable_count=len(explicit_una_ids),
            answerable_explicit_not_answerable_rate=len(explicit_una_ids) / len(answerable_ids) if answerable_ids else None,
            answerable_explicit_not_answerable_ids=explicit_una_ids,
            final_length_ids=[sid for sid in ids if results[sid, arm].get('finish_reason') == 'length'
                              or results[sid, arm].get('final_finish_reason') == 'length'],
            finish_reason_counts=dict(Counter(str(row.get('finish_reason', row.get('final_finish_reason')))
                                             for row in arm_results)))
    return dict(n=len(ids), physical_pdf_clusters=len({case['pdf_sha256'] for case in cases}), arms=arms,
                explicit_not_answerable_note='Counts only final_extraction.response_type == not_answerable '
                    'on answerable ground truth; the denominator includes every answerable case. '
                    'This is an explicit terminal-tag diagnostic, not complete semantic false-refusal detection '
                    'or a replacement for the standing accuracy judgment.',
                contrasts={f'{one}-{zero}': contrast(cases, results, scores, one, zero)
                           for one, zero in (('C', 'B'), ('C', 'A'), ('B', 'A'))})


def answerability(case):
    # This is exactly the unchanged evaluator's UNA ground-truth criterion.
    return 'UNA' if case['analysis_input']['answer'] == 'Not answerable' else 'answerable'


def evidence_group(case):
    if answerability(case) == 'UNA':
        return 'UNA'
    pages = case['analysis_input']['evidence_pages']
    return 'single' if len(set(pages)) == 1 else 'multi' if len(set(pages)) > 1 else 'no_annotated_page'


def _response(event):
    if isinstance(event.get('response'), dict):
        return event['response']
    if event.get('response_path'):
        path = Path(event['response_path'])
        if sha(path) != event.get('response_sha256'):
            raise ValueError('T042_repair archived response SHA256 differs')
        try:
            return json.loads(path.read_bytes())
        except (ValueError, UnicodeError):
            return {}  # A known invalid response remains a physical request.
    spec = event.get('response_wire')
    if not isinstance(spec, dict) or not spec.get('path'):
        return {}
    path = Path(spec['path'])
    stored = path.read_bytes()
    if spec.get('stored_sha256') and hashlib.sha256(stored).hexdigest() != spec['stored_sha256']:
        raise ValueError('T042_repair archived response stored SHA256 differs')
    body = gzip.decompress(stored) if stored.startswith(b'\x1f\x8b') else stored
    if spec.get('sha256') and hashlib.sha256(body).hexdigest() != spec['sha256']:
        raise ValueError('T042_repair archived response SHA256 differs')
    return json.loads(body)


def generation_cost(output):
    path = output / 'generation_requests.jsonl'
    if not path.exists():
        return dict(available=False, note='Physical generation journal is unavailable; cost is unknown.')
    starts, ends = {}, {}
    for event in rows(path):
        kind = event.get('event')
        target = starts if kind in ('start', 'request_start') else ends if kind in ('end', 'request_end') else None
        identity = event.get('request_id', event.get('job_id'))
        if target is None or identity is None or identity in target:
            raise ValueError('Invalid T042_repair generation journal event')
        target[identity] = event
    if starts.keys() != ends.keys():
        raise RuntimeError('T042_repair generation journal has unsettled requests')
    usages, by_arm, by_stage = [], defaultdict(list), defaultdict(list)
    seconds, unknown_seconds, outcomes = 0., 0, Counter()
    for identity, end in ends.items():
        start = starts[identity]
        for key in ('sample_id', 'arm', 'stage', 'request_id', 'plan_sha256'):
            if key in start and key in end and start[key] != end[key]:
                raise ValueError('T042_repair generation start/end identity differs')
        response = _response(end)
        usage = end.get('usage', response.get('usage'))
        usages.append(usage)
        by_arm[end.get('arm', start.get('arm', 'unknown'))].append(usage)
        by_stage[end.get('stage', start.get('stage', 'unknown'))].append(usage)
        duration = end.get('seconds', end.get('elapsed_seconds'))
        if type(duration) in (int, float) and math.isfinite(duration) and duration >= 0:
            seconds += duration
        else:
            unknown_seconds += 1
        outcomes[str(end.get('outcome', end.get('response_valid', end.get('success', 'unknown'))))] += 1
    return dict(available=True, physical_generation_requests=len(starts), physical_usage=usage_summary(usages),
                by_arm={arm: usage_summary(values) for arm, values in sorted(by_arm.items())},
                by_stage={stage: usage_summary(values) for stage, values in sorted(by_stage.items())},
                summed_request_seconds=seconds if not unknown_seconds else None,
                known_summed_request_seconds_lower_bound=seconds, unknown_duration_requests=unknown_seconds,
                outcomes=dict(outcomes), journal_sha256=sha(path))


def mechanism_summary(plan, results):
    output = Path(plan['output_dir'])
    formal_ids = {case['sample_id'] for case in plan['cases'] if case['split'] == 'formal'}
    summaries = {}
    for split, ids in (('formal', formal_ids), ('interface', {case['sample_id'] for case in plan['cases']} - formal_ids)):
        arms = {}
        for arm in ('B', 'C'):
            notes = []
            for sid in sorted(ids):
                path = output / 'notes' / f'{sid}_{arm}.json'
                if not path.exists():
                    raise ValueError(f'Missing T042_repair page notes: {sid}/{arm}')
                values = json.loads(path.read_text())
                if not isinstance(values, list) or [n.get('page') for n in values] != results[sid, arm]['selected_pages']:
                    raise ValueError('T042_repair notes do not match the complete selected-page sequence')
                if any(type(n.get('keep_image')) is not bool or not isinstance(n.get('notes'), str) for n in values):
                    raise ValueError('T042_repair invalid retained image/note fields')
                if [n['page'] for n in values if n['keep_image']] != results[sid, arm]['retained_image_pages']:
                    raise ValueError('T042_repair notes and retained image result differ')
                notes.extend(values)
            arms[arm] = dict(page_requests=len(notes), retained_images=sum(n['keep_image'] for n in notes),
                omitted_images=sum(not n['keep_image'] for n in notes),
                parse_status_counts=dict(Counter(n.get('parse_status', 'missing') for n in notes)),
                relevance_counts=dict(Counter(str(n.get('relevance')) for n in notes)),
                invalid_response_pages=sum(n.get('response_valid') is not True for n in notes),
                note_characters=sum(len(n['notes']) for n in notes))
        summaries[split] = arms
    return summaries


def session_cost(output):
    path = output / 'gpu_sessions.jsonl'
    if not path.exists():
        return dict(available=False, note='GPU occupancy journal is unavailable; occupancy is unknown.')
    starts, ends = {}, {}
    for row in rows(path):
        target = starts if row.get('event') == 'start' else ends if row.get('event') == 'end' else None
        identity = row.get('session_id')
        if target is None or type(identity) not in (str, int) or identity in target:
            raise ValueError('Invalid T042_repair service session journal')
        target[identity] = row
    if ends.keys() - starts.keys():
        raise ValueError('T042_repair service completion lacks a start')
    durations = []
    for identity, row in ends.items():
        value = row.get('seconds')
        if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
            raise ValueError('T042_repair occupied seconds is invalid')
        if row.get('plan_sha256') != starts[identity].get('plan_sha256'):
            raise ValueError('T042_repair GPU session plan binding differs')
        if row.get('process_released') is not True or row.get('port_still_listening') is not False:
            raise RuntimeError('T042_repair owned service release has not been verified')
        durations.append(value)
    return dict(available=True, occupied_seconds=sum(durations), occupancy_complete=starts.keys() == ends.keys(),
                unsettled_session_ids=sorted(starts.keys() - ends.keys()), journal_sha256=sha(path))


def build_analysis(plan, ph, results, scores):
    output = Path(plan['output_dir'])
    formal = [case for case in plan['cases'] if case['split'] == 'formal']
    interface = [case for case in plan['cases'] if case['split'] == 'interface']
    starts, ends = journal_entries(output / 'judge_requests.jsonl')
    return dict(experiment='T042_repair', plan_sha256=ph, primary_contrast='C-B',
        interpretation='This is a fresh 16-formal-case internal development pilot after the original 48-case T042 '
                       'attempt was technically interrupted by the vLLM cache failure. The two interface cases '
                       'remain separate. Every arm was regenerated with the repaired runtime; original T042 '
                       'predictions and labels are not combined with this run. The subset is the original fixed '
                       'ordering prefix, not an independent confirmation or a completed 48-case experiment. '
                       'Prior technical-failure costs remain part of the overall research cost, while the '
                       'per-run costs below describe only this isolated repair run. '
                       'C-B tests the joint clue-organization and image-screening adaptation, not either component alone. '
                       'A is a fresh reader-stage replay with frozen navigation, not a new full-benchmark result. '
                       'Question-level McNemar values are descriptive references; PDF-cluster bootstrap intervals '
                       'remain unstable in small strata and do not remove development-set selection uncertainty.',
        formal=summarize(formal, results, scores), interface=summarize(interface, results, scores),
        formal_by_answerability={label: summarize([c for c in formal if answerability(c) == label], results, scores)
                                 for label in ('answerable', 'UNA')},
        formal_by_evidence_group={label: summarize([c for c in formal if evidence_group(c) == label], results, scores)
                                 for label in ('single', 'multi', 'UNA', 'no_annotated_page')},
        mechanism=mechanism_summary(plan, results),
        cost=dict(generation=generation_cost(output), gpu=session_cost(output),
                  judging=dict(physical_judge_requests=len(starts), logical_judgments=len(scores),
                               usage=usage_summary(end.get('response', {}).get('usage') for end in ends.values()),
                               journal_sha256=sha(output / 'judge_requests.jsonl') if starts else None)),
        source_sha256=dict(results=sha(output / 'results.jsonl'), judgments=sha(output / 'judgments.jsonl')))


def case_table(plan, results, scores):
    values = []
    for case in plan['cases']:
        sid, sample = case['sample_id'], case['analysis_input']
        row = dict(sample_id=sid, split=case['split'], pdf_sha256=case['pdf_sha256'], doc_id=sample['doc_id'],
                   question=sample['question'], ground_truth=sample['answer'], answerability=answerability(case),
                   evidence_group=evidence_group(case), evidence_pages=json.dumps(sample['evidence_pages']))
        for arm in ARMS:
            result, score = results[sid, arm], scores[sid, arm]
            row.update({f'{arm}_predicted_answer': result['predicted_answer'], f'{arm}_score': score['score'],
                        f'{arm}_execution_status': result['execution_status'],
                        f'{arm}_answerable_explicit_not_answerable': answerability(case) == 'answerable'
                            and (result.get('final_extraction') or {}).get('response_type') == 'not_answerable',
                        f'{arm}_finish_reason': result.get('finish_reason', result.get('final_finish_reason'))})
        for one, zero in (('C', 'B'), ('C', 'A'), ('B', 'A')):
            row[f'{one}_minus_{zero}'] = scores[sid, one]['score'] - scores[sid, zero]['score']
        values.append(row)
    return values


def render_report(summary):
    formal = summary['formal']
    lines = ['# T042_repair SLEUTH-style fusion pilot', '', summary['interpretation'], '',
             'All rates use the complete frozen denominator; failed executions count as zero.', '',
             '| Arm | Correct / formal cases | Accuracy | Execution failures |',
             '| --- | ---: | ---: | ---: |']
    for arm, row in formal['arms'].items():
        lines.append(f"| {arm} | {row['correct']}/{row['n']} | {row['accuracy']:.2%} | {row['execution_failures']} |")
    lines += ['', '| Paired contrast | Wins | Losses | Net correct | Difference | PDF bootstrap 95% CI |',
              '| --- | ---: | ---: | ---: | ---: | --- |']
    for name, row in formal['contrasts'].items():
        low, high = row['physical_pdf_cluster_ci95']
        lines.append(f"| {name} | {row['wins']} | {row['losses']} | {row['net_correct']:+d} | "
                     f"{100 * row['accuracy_difference']:+.2f} pp | [{100 * low:+.2f}, {100 * high:+.2f}] pp |")
    lines += ['', '| Formal stratum | A | B | C |', '| --- | ---: | ---: | ---: |']
    for name, row in summary['formal_by_answerability'].items():
        parts = [f"{row['arms'][arm]['correct']}/{row['n']}" for arm in ARMS]
        lines.append(f"| {name} | {' | '.join(parts)} |")
    lines += ['', 'The 2 interface cases are reported separately in `analysis.json` and never enter the main result.',
              'All predictions, labels, statuses and paired differences are retained in `per_case_contributions.csv`.',
              'Physical requests, actual reported token usage and GPU occupancy are in `analysis.json`; missing usage remains unknown.', '']
    return '\n'.join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan', type=Path, default=OUT / 'plan.json')
    args = parser.parse_args()
    plan, ph = load_plan(args.plan)
    results = collect_results(plan, ph)
    verify_generation_complete(plan, ph)
    scores = validate_scores(plan, ph, results, require_complete=True)
    summary = build_analysis(plan, ph, results, scores)
    output = Path(plan['output_dir'])
    (output / 'analysis.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
    contributions = case_table(plan, results, scores)
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=list(contributions[0]))
    writer.writeheader()
    writer.writerows(contributions)
    (output / 'per_case_contributions.csv').write_text(buffer.getvalue())
    (output / 'analysis_report.md').write_text(render_report(summary))
    print(json.dumps(dict(analysis_path=str(output / 'analysis.json'), formal=summary['formal']), ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
