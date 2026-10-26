"""Offline audit of the frozen analysis refusal gate; no judging or label changes."""
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path('/home/yzx/doct/mpdoc-lab')
OUT = ROOT / 'research/results/T042_repair'
PYTHON = '/home/yzx/doct/artifacts/envs/mpdoc/bin/python'
EXPECTED_GATE = 'T042_repair analysis requires all 54 settled, valid scores; no interim accuracy'


def digest(body):
    return hashlib.sha256(body).hexdigest()


def file_hash(path):
    return digest(Path(path).read_bytes())


def canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(',', ':')).encode()


def save_once(path, body):
    if path.exists():
        raise RuntimeError(f'Refusing to overwrite existing audit artifact: {path}')
    with path.open('xb') as handle:
        handle.write(body)


def main():
    receipt_path = OUT / 'analysis_gate_review.json'
    if receipt_path.exists():
        raise RuntimeError('Existing gate receipt is immutable')
    plan = json.loads((OUT/'plan.json').read_bytes())
    source_before = {p: file_hash(p) for p in plan['source_sha256']}
    assert source_before == plan['source_sha256'], 'Frozen source hash differs before audit'
    inputs = ['plan.json', 'freeze.json', 'cases.jsonl', 'analysis_cases.jsonl',
              'results.jsonl', 'generation_complete.json', 'generation_requests.jsonl',
              'judge_requests.jsonl', 'judgments.jsonl', 'final_wire_review.json']
    before = {name: file_hash(OUT/name) for name in inputs}
    # Project metadata is counted without displaying prompts, scores or labels.
    journal = [json.loads(line) for line in (OUT/'judge_requests.jsonl').read_bytes().splitlines()]
    judgments = [json.loads(line) for line in (OUT/'judgments.jsonl').read_bytes().splitlines()]
    starts = [r for r in journal if r['event']=='request_start']
    ends = [r for r in journal if r['event']=='request_end']
    failed = [r for r in ends if r.get('success') is not True]
    assert len(starts)==len(ends)==6
    assert {r['request_id'] for r in starts}=={r['request_id'] for r in ends}==set(range(1,7))
    assert len(failed)==1 and failed[0]['request_id']==6
    assert failed[0]['error_type']=='APIConnectionError' and 'response' not in failed[0]
    assert len(judgments)==8 and sum(bool(r.get('unresolved_judge')) for r in judgments)==1
    assert all(r.get('score') is None for r in judgments if r.get('unresolved_judge'))
    analysis_outputs = ['analysis.json', 'per_case_contributions.csv', 'analysis_report.md']
    output_before = {name: (OUT/name).exists() for name in analysis_outputs}
    assert not any(output_before.values()), 'Analysis output already exists before test'
    # Execute the actual frozen module through runpy. The audit hook rejects
    # socket DNS/connect/send actions before they can reach a network service.
    child = '''import runpy, sys
blocked = []
def audit(event, args):
    if event in ("socket.connect", "socket.getaddrinfo", "socket.gethostbyname", "socket.sendto", "socket.sendmsg"):
        blocked.append(event)
        raise RuntimeError("NETWORK_DISABLED_FOR_ANALYSIS_GATE_AUDIT")
sys.addaudithook(audit)
sys.argv = ["src.t042_repair.analysis", *sys.argv[1:]]
try:
    runpy.run_module("src.t042_repair.analysis", run_name="__main__")
finally:
    print("ANALYSIS_GATE_NETWORK_ATTEMPTS=" + str(len(blocked)), file=sys.stderr)
'''
    command = [PYTHON, '-c', child, '--plan', str(OUT/'plan.json')]
    result = subprocess.run(command, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                            timeout=60, check=False)
    stdout_path, stderr_path = OUT/'analysis_gate_stdout.log', OUT/'analysis_gate_stderr.log'
    save_once(stdout_path, result.stdout)
    save_once(stderr_path, result.stderr)
    stderr = result.stderr.decode(errors='replace')
    after = {name: file_hash(OUT/name) for name in inputs}
    source_after = {p: file_hash(p) for p in plan['source_sha256']}
    output_after = {name: (OUT/name).exists() for name in analysis_outputs}
    checks = {
        'six_physical_judge_requests_durably_ended': len(starts)==len(ends)==6,
        'sixth_connection_error_has_no_response': failed[0]['error_type']=='APIConnectionError' and 'response' not in failed[0],
        'eight_logical_judgments_one_unresolved_null_score': len(judgments)==8 and sum(bool(r.get('unresolved_judge')) for r in judgments)==1,
        'analysis_rejected_with_expected_complete_denominator_gate': result.returncode!=0 and EXPECTED_GATE in stderr,
        'no_network_attempts': 'ANALYSIS_GATE_NETWORK_ATTEMPTS=0' in stderr and 'NETWORK_DISABLED_FOR_ANALYSIS_GATE_AUDIT' not in stderr,
        'no_partial_accuracy_stdout': result.stdout==b'',
        'no_analysis_outputs_created': not any(output_before.values()) and not any(output_after.values()),
        'inputs_labels_journals_original_wire_receipt_unchanged': before==after,
        'all_frozen_sources_unchanged': source_before==source_after==plan['source_sha256'],
        'archived_wire_audit_exact_original_bytes': file_hash(OUT/'audits/final_wire_audit.py')=='c41a9277ed768215b59a281858d75b35b0d2fe3d6088d3c3ac255083d965e2b2',
    }
    receipt = {
        'schema':'T042_repair_analysis_gate_review_v1',
        'status':'PASS_EXPECTED_REFUSAL' if all(checks.values()) else 'FAIL',
        'snapshot_utc':datetime.now(timezone.utc).isoformat(),
        'scope':'Read-only validation of frozen analysis rejecting incomplete/unresolved judging; no accuracy calculations or new judge requests.',
        'plan_sha256':before['plan.json'],
        'physical_judge_requests':len(starts), 'received_response_count':sum('response' in r for r in ends),
        'failed_physical_requests':[{'request_id':r['request_id'],'error_type':r.get('error_type'),'has_response':'response' in r} for r in failed],
        'logical_judgments':len(judgments), 'unresolved_judgments':sum(bool(r.get('unresolved_judge')) for r in judgments),
        'partial_accuracy_computed_or_reported':False,
        'module_invocation':[PYTHON,'-m','src.t042_repair.analysis','--plan',str(OUT/'plan.json')],
        'actual_guarded_command':command, 'command_sha256':digest(canonical(command)),
        'network_guard_source_sha256':digest(child.encode()),
        'command_returncode':result.returncode, 'expected_gate_error':EXPECTED_GATE,
        'stdout_log':{'path':str(stdout_path),'sha256':file_hash(stdout_path),'bytes':len(result.stdout)},
        'stderr_log':{'path':str(stderr_path),'sha256':file_hash(stderr_path),'bytes':len(result.stderr)},
        'analysis_output_existence_before':output_before, 'analysis_output_existence_after':output_after,
        'input_hashes_before':before, 'input_hashes_after':after,
        'frozen_source_count':len(source_before), 'checks':checks, 'checks_passed':sum(checks.values()),
        'diagnostic_script_path':str(Path(__file__).resolve()), 'diagnostic_script_sha256':file_hash(__file__),
        'archived_wire_script':{'path':str(OUT/'audits/final_wire_audit.py'),'sha256':file_hash(OUT/'audits/final_wire_audit.py')},
        'permissions_observed':{'new_model_calls':0,'new_judge_calls':0,'grade_run_or_resume':False,'label_modifications':0,'frozen_file_modifications':0},
    }
    save_once(receipt_path,canonical(receipt)+b'\n')
    print(json.dumps({'status':receipt['status'],'checks':receipt['checks_passed'],'receipt':str(receipt_path),'sha256':file_hash(receipt_path),'returncode':result.returncode},indent=2))
    if not all(checks.values()):
        raise SystemExit(1)


if __name__=='__main__':
    main()
