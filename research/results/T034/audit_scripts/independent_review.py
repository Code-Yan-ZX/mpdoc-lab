"""Read-only terminal audit; refuses to inspect scores before final analysis exists."""
from __future__ import annotations

import base64
from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path
import sys

import numpy as np

ROOT = Path('/home/yzx/doct/mpdoc-lab')
sys.path.insert(0, str(ROOT))
from src.t034.runner import build_request, digest, read_wire, sha

OUT = ROOT / 'research/results/T034'
ARMS = ('U', 'I', 'J')


def read_json(path):
    return json.loads(Path(path).read_text())


def read_rows(path):
    path = Path(path)
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()] if path.exists() else []


def journal(directory):
    starts, ends = {}, {}
    for row in read_rows(directory / 'requests.jsonl'):
        table = starts if row['event'] == 'start' else ends if row['event'] == 'end' else None
        assert table is not None and row['job_id'] not in table
        table[row['job_id']] = row
    assert starts.keys() == ends.keys()
    assert len({row['request_id'] for row in starts.values()}) == len(starts)
    for job, row in starts.items():
        end = ends[job]
        for field in ('request_id', 'request_sha256', 'sample_id', 'stage', 'plan_sha256'):
            assert row[field] == end[field]
        assert end['outcome'] == 'response_received' and end['status_code'] == 200
        assert end['automatic_retries'] == 0
    return starts, ends


def statistics(cases, scores):
    ids = [case['sample_id'] for case in cases]
    pdfs = defaultdict(list)
    for case in cases:
        pdfs[case['pdf_sha256']].append(case['sample_id'])
    result = dict(n=len(ids), physical_pdf_clusters=len(pdfs), correct={
        arm: sum(scores[sid, arm]['score'] for sid in ids) for arm in ARMS}, contrasts={})
    for control in ('I', 'U'):
        delta = {sid: scores[sid, 'J']['score'] - scores[sid, control]['score'] for sid in ids}
        win = [sid for sid in ids if delta[sid] == 1]
        loss = [sid for sid in ids if delta[sid] == -1]
        cluster_sums = np.asarray([sum(delta[sid] for sid in group) for group in pdfs.values()])
        cluster_n = np.asarray([len(group) for group in pdfs.values()])
        generator = np.random.default_rng(20261025)
        draws = generator.choice(len(pdfs), size=(10000, len(pdfs)), replace=True)
        bootstrap = cluster_sums[draws].sum(1) / cluster_n[draws].sum(1)
        discordant = len(win) + len(loss)
        mcnemar = min(1., 2 * sum(math.comb(discordant, k) for k in range(min(len(win), len(loss)) + 1)) / 2 ** discordant) if discordant else 1.
        result['contrasts']['J-' + control] = dict(wins=len(win), losses=len(loss), ties=len(ids)-len(win)-len(loss),
            win_ids=win, loss_ids=loss, net_correct=len(win)-len(loss), accuracy_difference=sum(delta.values())/len(ids),
            physical_pdf_cluster_ci95=np.percentile(bootstrap, [2.5, 97.5]).tolist(),
            bootstrap_repetitions=10000, bootstrap_seed=20261025,
            question_level_exact_mcnemar_reference_p=mcnemar)
    return result


def main():
    analysis_path = OUT / 'analysis_confirm.json'
    if not analysis_path.exists():
        print('PENDING: analysis_confirm.json absent; no score file opened')
        return
    official = read_json(analysis_path)
    plan = read_json(OUT / 'plan.json')
    ph = sha(OUT / 'plan.json')
    frozen = read_json(OUT/'freeze.json')
    assert frozen['plan_sha256']==ph
    for category in ('sources','resources'):
        for name, expected_sha in frozen[category].items():
            assert sha(name)==expected_sha, name
    grading_frozen = read_json(OUT/'grading_freeze.json')
    assert grading_frozen['plan_sha256']==ph
    for name, expected_sha in grading_frozen['sources'].items():
        source_path = Path(name)
        if not source_path.is_absolute():
            source_path = ROOT/source_path
        assert sha(source_path)==expected_sha, name
    cases = {case['sample_id']: case for case in plan['cases']}
    assert len(cases) == 56 and official['plan_sha256'] == ph
    results = {}
    for arm in ARMS:
        for row in read_rows(OUT / 'arms' / arm / 'results.jsonl'):
            key = row['sample_id'], arm
            assert key not in results and row['arm'] == arm and row['plan_sha256'] == ph
            assert sha(row['trace_path']) == row['trace_sha256']
            results[key] = row
    expected = {(sid, arm) for sid in cases for arm in ARMS}
    assert set(results) == expected
    # The score file is first opened only after the final analysis receipt exists.
    scores = {}
    for row in read_rows(OUT / 'judgments.jsonl'):
        key = row['sample_id'], row['arm']
        assert key not in scores and key in results and row['plan_sha256'] == ph
        assert row['unresolved_judge'] is False and row['score'] in (0, 1)
        assert row['predicted_answer'] == results[key]['predicted_answer']
        assert row['generation_fingerprint'] == digest(dict(result=results[key], analysis_input=cases[key[0]]['analysis_input']))
        if row['execution_failure']:
            assert row['score'] == 0 and results[key]['execution_status'] == 'failed' and row['raw_result'] is None
        else:
            assert row['raw_result']['score'] == row['score']
        scores[key] = row
    assert set(scores) == expected
    confirm = [case for case in plan['cases'] if case['split'] == 'confirm']
    assert len(confirm) == 48 and len({c['pdf_sha256'] for c in confirm}) == 35
    recomputed = statistics(confirm, scores)
    assert recomputed['correct'] == {arm: official['aggregate']['arms'][arm]['correct'] for arm in ARMS}
    for contrast, item in recomputed['contrasts'].items():
        published = official['aggregate']['contrasts'][contrast]
        for key in ('wins', 'losses', 'ties', 'net_correct', 'accuracy_difference'):
            assert abs(item[key] - published[key]) < 1e-12, (contrast, key)
        assert np.allclose(item['physical_pdf_cluster_ci95'], published['physical_pdf_cluster_ci95'], rtol=0, atol=1e-12)
    old_correct = [c for c in confirm if c['historical_score'] == 1]
    assert len(old_correct) == 24
    protection = {arm: dict(n=24, retained=sum(scores[c['sample_id'], arm]['score'] for c in old_correct),
        lost_ids=[c['sample_id'] for c in old_correct if scores[c['sample_id'], arm]['score'] == 0]) for arm in ARMS}
    for arm in ARMS:
        protection[arm]['lost'] = 24 - protection[arm]['retained']
        assert protection[arm] == official['historical_correct_retention'][arm]
    starts, ends = journal(OUT)
    request_by_id = {r['request_id']: r for r in ends.values()}
    assert len([e for e in ends.values() if e['stage'] == 'reader']) == 56
    readers = {sid: read_json(OUT / 'readers' / (sid + '.json')) for sid in cases}
    by_stage = Counter()
    physical_usage = Counter()
    image_count = 0
    for job, start in starts.items():
        end = ends[job]
        sid = start['sample_id']; case = cases[sid]
        body_bytes = read_wire(start['request_wire'])
        assert hashlib.sha256(body_bytes).hexdigest() == start['request_sha256']
        body = json.loads(body_bytes)
        assert body['max_tokens'] == 8192 and body['model'] == 'docmemo-model'
        assert body['temperature'] == .1 and body['top_p'] == .001 and body['seed'] == case['seed']
        assert body['chat_template_kwargs'] == {'enable_thinking': False}
        images = [part for part in body['messages'][0]['content'] if part['type'] == 'image_url']
        assert len(images) == len(case['images'])
        for part, image in zip(images, case['images']):
            blob = base64.b64decode(part['image_url']['url'].split(';base64,', 1)[1])
            assert hashlib.sha256(blob).hexdigest() == image['sha256'] == sha(image['path'])
        raw = json.loads(read_wire(end['response_wire']))
        for key in ('prompt_tokens', 'completion_tokens', 'total_tokens'):
            assert isinstance(raw['usage'][key], int)
            physical_usage[key] += raw['usage'][key]
        if start['stage'] == 'reader':
            assert body == build_request(case, 'reader', plan['config'])
            assert readers[sid]['request_id'] == start['request_id']
            assert readers[sid]['usage'] == raw['usage']
            image_count += len(images)
        by_stage[start['stage']] += 1
    aliases = {}
    for row in read_rows(OUT / 'logical_aliases.jsonl'):
        if row['job_id'] in aliases:
            assert aliases[row['job_id']] == row
        aliases[row['job_id']] = row
    same_payload = defaultdict(list)
    candidate_pools = defaultdict(set)
    for (sid, arm), row in results.items():
        trace = read_json(row['trace_path'])
        case = cases[sid]; reader = readers[sid]
        assert trace['reader'] == reader and trace['images'] == case['images'] and trace['pages_for_qa'] == case['pages_for_qa']
        assert row['reader_request_id'] == reader['request_id'] and row['reader_sha256'] == digest(reader)
        assert trace['selection'] and row['selection_sha256'] == digest(trace['selection'])
        candidate_pools[sid].add(trace['selection']['candidate_pool_sha256'])
        body = json.loads(read_wire(row['request_wire']))
        assert body == build_request(case, 'final', plan['config'], reader['extraction'], trace['selection'])
        private_free = {k:v for k,v in case.items() if k not in ('analysis_input','historical_score','prior_exposure')}
        assert body == build_request(private_free, 'final', plan['config'], reader['extraction'], trace['selection'])
        source = request_by_id[row['request_id']]
        assert source['sample_id'] == sid and source['request_sha256'] == row['request_sha256'] and source['job_id'] == row['source_job_id']
        if row['physical_request']:
            assert source['job_id'] == f'{arm}:{sid}'
        else:
            alias = aliases[f'{arm}:{sid}']
            assert alias['source_job_id'] == source['job_id'] and alias['request_id'] == source['request_id']
        same_payload[sid, row['request_sha256']].append(row)
    assert all(len(s) == 1 for s in candidate_pools.values())
    assert len(starts) + sum(not r['physical_request'] for r in results.values()) == 224
    for equivalent in same_payload.values():
        assert len({r['request_id'] for r in equivalent}) == 1
        assert len({r['predicted_answer'] for r in equivalent}) == 1
        assert len({scores[r['sample_id'], r['arm']]['score'] for r in equivalent}) == 1
    i_j_identical = [sid for sid in cases if results[sid,'I']['request_sha256'] == results[sid,'J']['request_sha256']]
    assert all(results[sid,'I']['request_id'] == results[sid,'J']['request_id'] for sid in i_j_identical)
    old_dir = OUT / 'aborted_v1'
    old_starts, old_ends = journal(old_dir)
    assert len(old_starts) == 21 and len({r['request_id'] for r in old_ends.values()} & set(request_by_id)) == 0
    prior_usage = Counter()
    for end in old_ends.values():
        assert end['split'] == 'dev'
        response = json.loads(read_wire(end['response_wire']))
        for key in ('prompt_tokens', 'completion_tokens', 'total_tokens'):
            prior_usage[key] += response['usage'][key]
    assert prior_usage == Counter(prompt_tokens=153720,completion_tokens=17656,total_tokens=171376)
    study_usage = dict(physical_usage + prior_usage)
    cost = official['generation_and_judging_cost']
    assert cost['prior_physical_generation_requests'] == 21
    assert cost['formal_physical_generation_requests'] == len(starts)
    assert cost['study_physical_generation_requests'] == len(starts) + 21 <= 256
    assert cost['physical_generation_usage']['token_sums'] == dict(physical_usage)
    assert cost['study_physical_generation_usage']['token_sums'] == study_usage
    services = read_rows(OUT / 'service_sessions.jsonl')
    session_starts = {r['session_id']:r for r in services if r['event']=='start'}
    session_ends = {r['session_id']:r for r in services if r['event']=='end'}
    assert len(session_starts) + len(session_ends) == len(services)
    assert session_starts.keys() == session_ends.keys()
    elapsed = sum(r['occupied_seconds'] for r in session_ends.values())
    assert elapsed <= 14400 and abs(elapsed-cost['gpu']['occupied_seconds']) < 1e-9
    assert len([r for r in session_ends.values() if r['plan_sha256'] == sha(old_dir/'plan.json')]) == 1
    assert cost['gpu']['settled_session_count'] == len(session_ends)
    snapshot = read_json(OUT / 'pre_experiment_snapshot.json')
    core_names = ('evaluation/evaluate_responses.py','research/baselines/sd_docmemo_summary_v1.json',
                  'research/results/T029_r2/arms/r1/s1c0p0/results.jsonl')
    protected = {str(ROOT/name): sha(ROOT/name) == snapshot[str(ROOT/name)] for name in core_names}
    assert all(protected.values())
    assert sha(ROOT/'research/results/T029/cohort.jsonl') == '038475d46c48e21b1c4ee0d985f009a3915bc45b4268d578defaa3dd4f66970a'
    judge_rows = read_rows(OUT/'judge_requests.jsonl')
    judge_starts = {r['request_id']:r for r in judge_rows if r['event']=='request_start'}
    judge_ends = {r['request_id']:r for r in judge_rows if r['event']=='request_end'}
    assert judge_starts.keys() == judge_ends.keys() and all(r['success'] for r in judge_ends.values())
    incidents_path = OUT/'judging_incidents.json'
    incidents = read_json(incidents_path)['incidents'] if incidents_path.exists() else []
    extra_failed = 0
    for incident in incidents:
        directory = Path(incident['directory'])
        old_journal = directory/'judge_requests_original.jsonl'
        old_scores = directory/'judgments_pending.jsonl'
        assert sha(old_journal) == incident['original_requests_sha256']
        assert sha(old_scores) == incident['original_scores_sha256']
        rows = read_rows(old_journal)
        failed_starts = {r['request_id']:r for r in rows if r['event']=='request_start'}
        failed_ends = {r['request_id']:r for r in rows if r['event']=='request_end'}
        assert failed_starts.keys() == failed_ends.keys()
        failed_id = incident['failed_request_id']
        assert failed_ends[failed_id]['success'] is False and failed_ends[failed_id]['error_type']=='APIConnectionError'
        assert (OUT/'judge_requests.jsonl').read_bytes().startswith((directory/'judge_requests_active_prepared.jsonl').read_bytes())
        assert (OUT/'judgments.jsonl').read_bytes().startswith((directory/'judgments_active_prepared.jsonl').read_bytes())
        assert len(incident['successful_copied_ids']) == 20
        recovered = judge_starts[incident['recovery_active_request_id']]
        assert recovered['payload'] == failed_starts[failed_id]['payload']
        assert recovered['payload_sha256'] == '76328962ed23f403a381532be97082848800ecba01f7512d23054c3b95a9a725'
        receipt = read_json(directory/'recovery_attempt.json')
        assert receipt['status']=='recovered_valid' and receipt['new_physical_requests']==1
        extra_failed += 1
    assert len(judge_starts) + extra_failed == cost['study_physical_judge_requests'] <= 200
    assert cost.get('archived_failed_physical_judge_requests',0) == extra_failed
    if extra_failed:
        assert cost['study_judge_usage']['usage_complete'] is False
        assert cost['study_judge_usage']['unknown_usage_requests']==extra_failed
        assert cost['study_judge_usage']['token_sums'] is None
    assert all(r['sdk_max_retries']==0 and r['payload']['model']=='gpt-6-luna' and r['payload']['max_tokens']==512
               and r['payload']['temperature']==0 for r in judge_starts.values())
    numerical_gate = dict(J_I_net_at_least_3=recomputed['contrasts']['J-I']['net_correct'] >= 3,
        J_I_cluster_ci95_lower_above_0=recomputed['contrasts']['J-I']['physical_pdf_cluster_ci95'][0] > 0,
        J_U_net_at_least_2=recomputed['contrasts']['J-U']['net_correct'] >= 2,
        historical_correct_J_losses_at_most_1=protection['J']['lost'] <= 1,
        historical_correct_J_losses_not_above_I=protection['J']['lost'] <= protection['I']['lost'],
        historical_correct_J_losses_not_above_U=protection['J']['lost'] <= protection['U']['lost'])
    failures = {arm:[c['sample_id'] for c in confirm if results[c['sample_id'],arm]['execution_status']=='failed'] for arm in ARMS}
    decomposition = {}
    for control in ('I','U'):
        pair=recomputed['contrasts']['J-'+control]
        decomposition['J-'+control] = {direction:dict(Counter(
            f"J:{results[sid,'J']['execution_status']},{control}:{results[sid,control]['execution_status']}" for sid in pair[direction+'_ids']))
            for direction in ('win','loss')}
    review = dict(experiment='T034',status='PASS_EXECUTION_AND_STATISTICS_AUDIT',blocking_findings=[],
        independent_recomputation=True,script_path=str(Path(__file__).resolve()),script_sha256=sha(__file__),
        plan_sha256=ph,analysis_sha256_at_review=sha(analysis_path),scores_sha256=sha(OUT/'judgments.jsonl'),
        score_access_gate='Opened judgments.jsonl only after analysis_confirm.json existed; no interim accuracy inspected.',
        formal_cases=56,formal_logical_scores=168,confirm=recomputed,historical_correct_protection=protection,
        confirm_execution_failure_ids=failures,score_difference_execution_decomposition=decomposition,
        numerical_continue_checks=numerical_gate,numerical_continue_gate_passed=all(numerical_gate.values()),
        source_mechanism_decision='Requires separately reviewed original images; this audit does not certify binding repair.',
        wire_audit=dict(shared_reader_cases=56,logical_finals_checked=168,original_images_per_reader_stage=image_count,
            every_physical_request_max_output_tokens=8192,logical_per_arm_reader_plus_final_output_ceiling=16384,
            same_original_images_order_and_seed=True,actual_payloads_match_allowlisted_builders=True,
            candidate_pool_same_across_arms=True,identical_I_J_payloads=len(i_j_identical),
            identical_I_J_payload_ids=i_j_identical,identical_payloads_share_one_physical_response=True),
        cost=dict(formal_physical_requests=len(starts),formal_physical_by_stage=dict(by_stage),prior_physical_requests=21,
            study_physical_requests=len(starts)+21,formal_token_usage=dict(physical_usage),prior_token_usage=dict(prior_usage),
            study_token_usage=study_usage,prior_requests_counted_once=True,gpu_seconds=elapsed,
            settled_gpu_sessions=len(session_ends),gpu_prior_session_counted_once=True,
            active_successful_judge_physical_requests=len(judge_starts),extra_failed_judge_requests=extra_failed,
            study_judge_physical_requests=len(judge_starts)+extra_failed,
            failed_judge_usage_remains_unknown=bool(extra_failed),copied_successful_20_not_double_counted=True),
        protected_baseline_scientific_files_unchanged=protected,
        official_analysis_comparison='All requested independent counts, protection counts, and cluster confidence intervals match.',
        limitations=['Historical-score-enriched internal mechanism sample; not population generalization.',
                     '35 PDF clusters for 48 confirmation questions; exact McNemar is question-level reference only.',
                     'Shared reader and final source override remain part of the tested method.',
                     'No separate model/API/GPU requests were made by this reviewer.'])
    destination = OUT/'independent_review.json'
    destination.write_text(json.dumps(review,ensure_ascii=False,sort_keys=True,indent=2)+'\n')
    print(json.dumps({k:review[k] for k in ('status','confirm','historical_correct_protection','cost','numerical_continue_gate_passed')},ensure_ascii=False,indent=2))


if __name__ == '__main__':
    main()
