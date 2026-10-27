"""Read-only independent T043/T044 wire, grading and paired-statistics audit.

No model, GPU or API calls. No artifact mutation. Run after all receipts exist:
  /home/yzx/doct/artifacts/envs/mpdoc/bin/python /tmp/audit_t043_results.py --plan PATH
Before completion, --pending-ok emits only completeness counts, never accuracy.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from contextlib import redirect_stdout
from copy import deepcopy
import importlib
import io
import json
import math
from pathlib import Path
import sys

ROOT = Path('/home/yzx/doct/mpdoc-lab')
sys.path.insert(0, str(ROOT))

from src.t043 import runner, grade
from src.t024.grade import EVALUATOR, EVALUATOR_SHA256, JUDGE, ReplayWrapper


def require(condition, message):
    if not condition:
        raise AssertionError(message)


def index_events(records, first, last, key):
    starts, ends = {}, {}
    for row in records:
        target = starts if row.get('event') == first else ends if row.get('event') == last else None
        require(target is not None and row.get(key) not in target, 'Duplicate or unknown journal event')
        target[row[key]] = row
    require(set(starts) == set(ends), 'Unsettled physical request; no accuracy')
    return starts, ends


def replay_generation(plan, ph, cases, results):
    records = runner.rows(Path(plan['output_dir']) / 'generation_requests.jsonl')
    starts, ends = index_events(records, 'pending', 'end', 'job_id')
    require(len(starts) <= plan['max_generation_requests'], 'Generation request cap exceeded')
    require({s['request_id'] for s in starts.values()} == set(range(1, len(starts) + 1)), 'Generation IDs are not sequential')
    method = importlib.import_module(plan['method_module'])
    used, by_case = set(), {c['sample_id']: c for c in cases}
    checks = Counter()
    for (sid, arm), result in results.items():
        case = by_case[sid]
        safe = runner.public_case(case, arm)
        initial_job = f'{sid}/{arm}/initial'
        require(initial_job in starts, 'Result lacks its initial physical request')
        initial_start, initial_end = starts[initial_job], ends[initial_job]
        initial_text = runner.response_text(Path(initial_end['response_path']).read_bytes(), initial_end['status_code'])
        messages = method.build_initial(deepcopy(safe), arm, deepcopy(plan['stage_config']))
        expected = runner.payload(plan, safe, arm, 'initial', messages)
        require(runner.digest(expected) == initial_start['request_sha256'], 'Actual initial wire differs from frozen method')
        jobs = [initial_job]
        if initial_text[3] and initial_text[1] == 'stop':
            final_messages = method.build_final(deepcopy(safe), arm, initial_text[0], deepcopy(plan['stage_config']))
            if final_messages is not None:
                final_job = f'{sid}/{arm}/final'
                require(final_job in starts, 'Result lacks its required final physical request')
                expected = runner.payload(plan, safe, arm, 'final', final_messages)
                require(runner.digest(expected) == starts[final_job]['request_sha256'], 'Actual final wire differs from frozen method')
                jobs.append(final_job)
        require(result['job_ids'] == jobs, 'Result job path differs')
        require(result['request_ids'] == [starts[j]['request_id'] for j in jobs], 'Result request IDs differ')
        used.update(jobs)
        for job in jobs:
            start, end = starts[job], ends[job]
            require(start['plan_sha256'] == end['plan_sha256'] == ph, 'Foreign generation journal')
            require(not end.get('unknown_transport'), 'Unknown generation transport')
            require(end.get('status_code', 500) < 500, 'Infrastructure failure in complete run')
            require(start.get('sdk_max_retries') == 0, 'Generation retry setting differs')
            require(runner.sha(start['request_path']) == start['request_sha256'], 'Actual request bytes changed')
            require(runner.sha(end['response_path']) == end['response_sha256'], 'Actual response bytes changed')
            require(start['request_sha256'] == end['request_sha256'], 'Wire request/response hash differs')
            require((start['sample_id'], start['arm']) == (sid, arm) == (end['sample_id'], end['arm']), 'Wire case/arm differs')
            text, finish, usage, valid = runner.response_text(Path(end['response_path']).read_bytes(), end['status_code'])
            require((end['finish_reason'], end['usage'], end['response_valid']) == (finish, usage, valid), 'Response usage/status parsing differs')
            checks['physical_generation_wires'] += 1
        last = ends[jobs[-1]]
        text, finish, _, valid = runner.response_text(Path(last['response_path']).read_bytes(), last['status_code'])
        if plan.get('answer_parser', 'extract_final') == 'text':
            extraction = dict(answer=text.strip(), status='success' if text.strip() and finish == 'stop' else 'failed')
        else:
            extraction = runner.extract_final(text, finish_reason=finish)
        success = valid and finish == 'stop' and extraction['status'] == 'success'
        require(result['execution_status'] == ('success' if success else 'failed'), 'Execution status differs from raw final wire')
        require(result['predicted_answer'] == (extraction['answer'] if success else ''), 'Answer differs from raw final wire')
        require(result['final_extraction'] == extraction, 'Final extraction receipt differs')
        require(result['final_response_path'] == last['response_path'] and result['final_response_sha256'] == last['response_sha256'], 'Final wire association differs')
        require(result['physical_calls'] == len(jobs), 'Physical call cost differs')
        for field in ('prompt_tokens', 'completion_tokens'):
            require(result[field] == sum(ends[j]['usage'].get(field, 0) for j in jobs), 'Generation token cost differs')
        require(result['unknown_usage_calls'] == sum(not ends[j]['usage'] for j in jobs), 'Unknown usage count differs')
        require(math.isclose(result['elapsed_seconds'], sum(ends[j]['seconds'] for j in jobs)), 'Elapsed request cost differs')
    require(used == set(starts), 'Unused or foreign physical generation requests')
    return dict(checks)


def replay_judgments(plan, ph, cases, results, scores):
    from evaluation.evaluate_responses import normalize_pages, process_item
    journal = grade.BudgetJournal(plan, ph)
    starts, ends = journal.starts, journal.ends
    by_case = {c['sample_id']: c for c in cases}
    exact, by_question = {}, defaultdict(list)
    for case in cases:
        sample = grade.judge_sample(case)
        key = sample['doc_id'], sample['question'], normalize_pages(sample['evidence_pages'])
        require(key not in exact or exact[key] == sample, 'Ambiguous GT identity')
        exact[key] = sample
        by_question[sample['doc_id'], sample['question']].append(sample)
    allowed_labels = {f"{plan['experiment']}:{ph}:{sid}:{runner.digest(r['predicted_answer'])}"
                      for (sid, _), r in results.items() if r['execution_status'] == 'success'}
    successful, failed, retries = {}, 0, 0
    for rid, start in starts.items():
        end = ends[rid]
        base, marker, attempt = start['label'].rpartition(':attempt')
        require(marker and base in allowed_labels and attempt in ('0', '1'), 'Foreign judge logical label or attempt')
        require(start['payload']['model'] == JUDGE['model'] and start['payload']['temperature'] == 0
                and start['payload']['max_tokens'] == 512, 'Standing judge wire settings differ')
        if attempt == '1':
            retries += 1
            previous = start.get('retry_of_request_id')
            require(plan.get('judge_retry_policy', {}).get('max_explicit_retries') == 1, 'Unregistered explicit retry')
            require(previous in starts and previous < rid and starts[previous]['label'] == base + ':attempt0', 'Retry predecessor differs')
            require(not ends[previous]['success'] and ends[previous]['error_type'] in {'APIConnectionError', 'APITimeoutError'}, 'Invalid retry failure class')
            authorization = Path(plan['artifact_dir']) / 'judge_retries' / f'{previous}.json'
            require(authorization.exists(), 'Explicit retry authorization receipt missing')
            auth = json.loads(authorization.read_bytes())
            require(auth['plan_sha256'] == ph and auth['retry_of_request_id'] == previous and auth['attempt'] == 1, 'Retry authorization binding differs')
        else:
            require(start.get('retry_of_request_id') is None, 'Attempt zero has a retry predecessor')
        if end.get('response_path'):
            require(runner.sha(end['response_path']) == end['response_sha256'], 'Judge response wire changed')
        if end['success']:
            require(base not in successful, 'Multiple successful physical judgments for one exact answer')
            require(json.loads(Path(end['response_path']).read_bytes()) == end['response'], 'Judge recorded body differs from wire')
            successful[base] = start, end
        else:
            failed += 1
            require(end.get('unknown_usage') is True and end.get('usage') == {}, 'Failed judge usage must remain unknown')
    replayed = set()
    for (sid, arm), score in scores.items():
        result, case = results[sid, arm], by_case[sid]
        if result['execution_status'] == 'failed':
            require(score['execution_failure'] is True and score['score'] == 0 and score['raw_result'] is None, 'Generation failure overlay differs')
            continue
        label = f"{plan['experiment']}:{ph}:{sid}:{runner.digest(result['predicted_answer'])}"
        require(label in successful, 'Settled success score lacks physical judge response')
        start, end = successful[label]
        wrapper = ReplayWrapper(start, end)
        sample = grade.judge_sample(case)
        with redirect_stdout(io.StringIO()):
            raw = process_item(dict(input=sample, final_answer=result['predicted_answer'], processed_response=result['predicted_answer']),
                               wrapper, JUDGE['model'], exact, by_question, 512, 0., True)
        require(not wrapper.truncated and raw == score['raw_result'], 'Saved judgment differs from raw standing evaluator replay')
        require(score['score'] == raw['score'] and score['raw_judge_score'] == raw['score'], 'Binary score differs from raw judge')
        require(score['ground_truth_native'] == case['input']['answer'] and score['judge_target'] == sample['answer'], 'Native GT/serializer provenance differs')
        replayed.add(label)
    require(set(successful) == replayed, 'Unused successful physical judgments')
    return dict(physical_judge_requests=len(starts), failed_physical_requests=failed,
                explicit_retry_requests=retries, unique_successful_judge_replays=len(replayed), sdk_retries=0)


def contrast(cases, scores, treatment, control):
    import numpy as np
    table = Counter((scores[c['sample_id'], treatment]['score'], scores[c['sample_id'], control]['score']) for c in cases)
    wins, losses = table[1, 0], table[0, 1]
    clusters = defaultdict(list)
    for c in cases:
        clusters[c['pdf_sha256']].append(scores[c['sample_id'], treatment]['score'] - scores[c['sample_id'], control]['score'])
    values = np.array([[sum(ds), len(ds)] for _, ds in sorted(clusters.items())], dtype=float)
    rng = np.random.default_rng(430044)
    index = rng.integers(0, len(values), size=(10000, len(values)))
    samples = np.sum(values[index, 0], axis=1) / np.sum(values[index, 1], axis=1)
    ci = [float(x) for x in np.quantile(samples, [.025, .975])]
    n = wins + losses
    p = (sum(math.comb(n, j) for j in range(wins, n + 1)) / 2 ** n) if n else 1.
    return dict(n=len(cases), wins=wins, losses=losses, ties=len(cases) - n, net_correct=wins-losses,
                difference=(wins-losses)/len(cases), cluster_ci95=ci, one_sided_exact_mcnemar=p,
                pdf_clusters=len(values))


def audit(plan_path, pending_ok=False):
    plan, ph, cases = runner.load_plan(plan_path, verify_images=False)
    output = Path(plan['output_dir'])
    expected = len(cases) * len(plan['arms'])
    missing = [name for name in ('generation_complete.json', 'grading_complete.json') if not (output/name).exists()]
    if missing:
        require(pending_ok, 'Complete receipts missing; no partial accuracy')
        return dict(status='AWAITING_COMPLETE_RECEIPTS_NO_EFFECT_ESTIMATE', plan_sha256=ph,
                    cases=len(cases), expected_logical_results=expected, missing=missing)
    # Fail before any helper that could recover a durable response into a journal.
    index_events(runner.rows(output/'generation_requests.jsonl'), 'pending', 'end', 'job_id')
    grade.verify_generation_complete(plan, ph, cases)
    results = runner.collect_results(plan, ph, cases)
    scores = grade.validate_scores(plan, ph, results, cases, require_complete=True)
    grading = json.loads((output/'grading_complete.json').read_bytes())
    require(grading.get('plan_sha256') == ph and grading.get('judgments') == expected and grading.get('unresolved') == 0,
            'Grading receipt plan/count/completeness differs')
    require(grading.get('judgments_sha256') == runner.sha(output/'judgments.jsonl'), 'Grading receipt file SHA differs')
    require(grading.get('evaluator_sha256') == EVALUATOR_SHA256 == runner.sha(EVALUATOR), 'Evaluator source differs')
    generation_checks = replay_generation(plan, ph, cases, results)
    judging_checks = replay_judgments(plan, ph, cases, results, scores)
    require(grading.get('physical_judge_requests') == judging_checks['physical_judge_requests'], 'Grading physical request count differs')
    formal = [c for c in cases if c['split'] == 'formal']
    require(formal, 'No formal denominator')
    contrasts = {f'{a}-{b}': contrast(formal, scores, a, b) for a, b in
                 [('C', 'B'), ('C', 'A'), ('B', 'A')] + ([('O', 'A')] if 'O' in plan['arms'] else [])}
    arms = {arm: dict(n=len(formal), correct=sum(scores[c['sample_id'],arm]['score'] for c in formal),
                     execution_failures=sum(results[c['sample_id'],arm]['execution_status'] != 'success' for c in formal))
            for arm in plan['arms']}
    source_summary = Path(plan['public_output_dir'])/'summary.json'
    if source_summary.exists():
        summary = json.loads(source_summary.read_bytes())
        require(summary.get('plan_sha256') == ph and summary.get('n') == len(formal), 'Analysis summary identity differs')
        for name, recomputed in contrasts.items():
            for key in ('n', 'wins', 'losses', 'ties', 'net_correct', 'difference', 'cluster_ci95', 'one_sided_exact_mcnemar'):
                require(summary['contrasts'][name][key] == recomputed[key], 'Analysis paired statistic differs')
        numerical = contrasts['C-B']['net_correct'] >= 3
        numerical &= contrasts['C-A']['net_correct'] >= (3 if plan['experiment'] == 'T043' and plan['phase'] == 'conditional' else 0)
        cb_winners = [c for c in formal if scores[c['sample_id'],'C']['score'] - scores[c['sample_id'],'B']['score'] == 1]
        normal_winners = [c['sample_id'] for c in cb_winners if all(results[c['sample_id'],a]['execution_status']=='success' for a in ('C','B'))]
        numerical &= len(normal_winners) >= 3
        if plan['phase'] == 'confirmation':
            numerical &= contrasts['C-B']['one_sided_exact_mcnemar'] <= .025
        require(summary['numerical_gate'] == bool(numerical), 'Numerical promotion gate differs')
        require(summary['oracle_results_never_authorize_expansion'] is True, 'Oracle promotion prohibition missing')
        verified = set()
        review_path = output/'mechanism_review.json'
        if review_path.exists():
            review = json.loads(review_path.read_bytes())
            require(review.get('plan_sha256') == ph, 'Mechanism review belongs to another plan')
            for item in review.get('cases', []):
                if (item.get('sample_id') in normal_winners and item.get('verified_real_repair') is True
                        and len(set(item.get('independent_reviewers', []))) >= 2):
                    verified.add(item['sample_id'])
        require(summary['mechanism_pass'] == (len(verified) >= 3), 'Mechanism gate differs from actual review receipt')
        require(set(summary.get('verified_repairs') or []) == verified, 'Mechanism repair identities differ')
        require(summary['promotion_allowed'] == bool(numerical and len(verified) >= 3), 'Combined promotion gate differs')
        if summary['promotion_allowed']:
            require(numerical and summary['mechanism_pass'] and len(set(summary['verified_repairs'])) >= 3,
                    'Promotion bypasses ordinary-control or mechanism gate')
    return dict(status='PASS_ALL_WIRE_GROUND_TRUTH_SCORE_AND_RECEIPT_CHECKS', plan_sha256=ph,
                formal_cases=len(formal), physical_pdfs=len({c['pdf_sha256'] for c in formal}),
                arms=arms, contrasts=contrasts, generation_checks=generation_checks, judging_checks=judging_checks,
                source_summary_checked=source_summary.exists(), oracle_can_promote=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan', type=Path, required=True)
    parser.add_argument('--pending-ok', action='store_true')
    args = parser.parse_args()
    print(json.dumps(audit(args.plan, args.pending_ok), ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
