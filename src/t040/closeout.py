"""Reproduce the actual T040 interface stop; never generate or judge answers."""
from collections import Counter
from pathlib import Path
import argparse
import hashlib
import json

from src.t040 import runner, runtime


def summarize(plan_path):
    plan, ph, manifest = runner.load_plan(plan_path)
    output = Path(plan['reader']['output_dir'])
    repo = Path(plan['config']['runtime_dir'])
    starts, ends = runner.checked_journal(output, ph, manifest)
    jobs = {j['physical_request_id']: j for j in manifest['jobs']}
    rows = []
    usage = Counter()
    for rid, start in starts.items():
        end = ends[rid]
        job = jobs[start['physical_request_id']]
        raw = Path(end['response_path']).read_bytes()
        parsed = runner.normal_response(raw, end['status_code'], job)
        runner._need(parsed['usage'] is not None, 'Actual usage is unavailable')
        for key in ('prompt_tokens', 'completion_tokens', 'total_tokens'):
            usage[key] += parsed['usage'][key]
        rows.append(dict(
            sample_id=job['sample_id'], arm=job['arm'], split=job['split'],
            pdf_sha256=job['pdf_sha256'], question_sha256=job['question_sha256'],
            request_id=rid, request_sha256=job['request_sha256'],
            response_path=end['response_path'], response_sha256=end['response_sha256'],
            attempt=start['attempt'], http_status=end['status_code'],
            finish_reason=parsed['final_finish_reason'],
            technical_valid=parsed['technical_valid'],
            execution_status=parsed['execution_status'], error_code=parsed['reason'],
            usage=parsed['usage'], elapsed_seconds=end['elapsed_seconds'],
            prepared_input_tokens=job['budget']['input_tokens'],
            observed_minus_prepared_prompt_tokens=(
                parsed['usage']['prompt_tokens']-job['budget']['input_tokens']),
            qa_correctness=None))
    counts = Counter(row['split'] for row in rows)
    runner._need(counts == Counter(interface=4), 'This closeout describes only the observed interface stop')
    runner._need(sum(r['attempt'] > 1 for r in rows) == 2 and
                 sum(r['technical_valid'] for r in rows) == 1,
                 'Actual interface/retry outcome differs')
    runner._need(all(r['error_code'] == 'ast_schema' for r in rows if not r['technical_valid']),
                 'Unexpected technical failure mechanism')
    workflow = json.loads((repo/'workflow_end.json').read_bytes())
    runner._need(workflow['all_generation_and_grading_stages_complete'] is False and
                 workflow['plan_sha256'] == ph, 'Workflow stop differs')
    grading = Path(plan['config']['artifact_dir'])/'grading'
    journal = grading/'judge_requests.jsonl'
    judge_rows = runner._rows(journal)
    runner._need(not judge_rows, 'Unexpected actual judge calls')
    for split in ('smoke', 'dev', 'formal'):
        runner._need(not (output/(split+'_complete.json')).exists(),
                     'Unexpected completed generation stage')
    status = runtime.status(plan_path)
    runner._need(not status['live_child'] and not status['live_wrapper'] and
                 not status['unresolved_sessions'] and status['record']['state'] == 'released',
                 'T040 owned service must be fully released')
    protected_path = repo/'protected_before.json'
    protected = json.loads(protected_path.read_bytes())
    changed = [r['path'] for r in protected['assets'] if
               not Path(r['path']).is_file() or runtime.sha(r['path']) != r['sha256']]
    runner._need(not changed and len(protected['assets']) == 148, 'Protected asset changed')
    start = json.loads((repo/'study_start.json').read_bytes())
    released = status['record']['stopped_unix']
    failure_contents = []
    for row in rows:
        if row['technical_valid']:
            continue
        wire = json.loads(Path(row['response_path']).read_bytes())
        content = wire['choices'][0]['message']['content']
        failure_contents.append(hashlib.sha256(content.encode()).hexdigest())
    result = dict(
        experiment='T040', status='INTERFACE_GATE_FAIL_STOPPED',
        efficacy_status='NOT_EVALUATED', scientific_hypothesis_rejected=False,
        reader_plan_sha256=ph, prepared_manifest_sha256=runner._manifest_hash(manifest),
        generated_physical_calls=len(rows), generation_counts_by_split=dict(counts),
        attempted_distinct_logical_jobs=len({(r['sample_id'], r['arm']) for r in rows}),
        interface_required_logical_jobs=6, technical_valid_logical_jobs=1,
        extra_technical_retries=2, technical_failure_calls=3,
        technical_error_counts=dict(Counter(r['error_code'] for r in rows if r['error_code'])),
        failed_completion_contents_identical=len(set(failure_contents)) == 1,
        formal_generated_calls=0, formal_expected_logical_jobs=96,
        actual_judge_calls=0, training_calls=0, accuracy_by_arm=None,
        c_minus_b=None, c_minus_a=None, numeric_gate='not_assessed',
        true_repairs=None, repair_review='not_assessed',
        generation_usage=dict(usage),
        all_request_states_settled=True,
        gpu_occupied_seconds=status['settled_occupied_seconds'],
        owned_service_released=True, gpu_sessions_path=str(repo/'gpu_sessions.jsonl'),
        elapsed_recorded_stage_to_gpu_release_seconds=released-start['started_unix'],
        pre_registration_cost=start['pre_registration_research_cost'],
        host_agent_tokens_and_price=None, dollar_cost=None,
        protected_assets_unchanged=len(protected['assets']),
        bindings={str(p):runtime.sha(p) for p in (
            Path(plan_path).resolve(), runtime.freeze_path(Path(plan_path).resolve()),
            output/'prepared_manifest.json', output/'requests.jsonl',
            output/'logical_results.jsonl', repo/'gpu_sessions.jsonl',
            repo/'workflow_end.json', protected_path, Path(__file__).resolve())},
        reproduction_command=(runtime.PYTHON+' -m src.t040.closeout --plan '+
                              str(Path(plan_path).resolve())))
    return result, rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan', required=True)
    args = parser.parse_args()
    result, rows = summarize(args.plan)
    destination = Path(runtime.RUNTIME_DIR)
    body = b''.join(runtime.encoded(row)+b'\n' for row in rows)
    runner._save_bytes_once(destination/'generation_outcomes.jsonl', body)
    runner._save_once(destination/'result_summary.json', result)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
